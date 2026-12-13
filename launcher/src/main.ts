import { runtimePlan, vendor } from './runtimePlan'
import { updateFrameMetrics } from './frameMetrics'
import { renderMods, type ModChange, type ModList } from './mods'
import { ShaderStats } from './shaderStats'
import './mods.css'
import { invoke } from '@tauri-apps/api/core'
import { listen } from '@tauri-apps/api/event'
import { getCurrentWebview } from '@tauri-apps/api/webview'
import { getCurrentWindow } from '@tauri-apps/api/window'
import { open } from '@tauri-apps/plugin-dialog'
import {
  advancedEngineFields,
  allowsNative,
  renderDimensions,
  advancedGroup,
  advancedGroups,
  advancedOverrideFields,
  autoCenterOptions,
  autoPadLayoutControl,
  automaticSwitchOptions,
  titleSwitchOff,
  friendlyDescriptions,
  gameTabLaunchFields,
  dualsenseFields,
  gameTabPathKeys,
  graphicsTabFields,
  fovSlider, fovSetting,
  icons,
  isBinarySwitchDef,
  keybindGroups,
  launchFields,
  pathFields,
  pathsReady,
  postfxFields,
  worldFields,
  promptStyleOptions,
  runtimeHighlights,
  segmentedTitleControls,
  settingsTabs,
  sprintModeOptions,
  upscalingTabFields,
  type LaunchFieldMeta,
  type SegmentedOption,
} from './controls'
import { getLanguage, LAUNCHER_LANGUAGES, setLanguage, t } from './i18n'
import {
  applyThemeToDocument,
  buildThemeForPreset,
  contrastInkForHex,
  CORE_TOKEN_KEYS,
  detectActivePreset,
  formatCssTokensSnippet,
  getPreset,
  hasCustomTokenOverrides,
  isValidHex,
  normalizeHex,
  PALETTE_PRESETS,
  resolveEffectiveTokens,
  THEME_TOKENS,
} from './palette'
import type {
  AutoCenterMode,
  Bindings,
  BindingsPayload,
  Bootstrap,
  Config,
  Definition,
  Hardware,
  LaunchOptions,
  LiveTelemetry,
  LogFilter,
  LogLine,
  Package,
  PathCheckState,
  Paths,
  PresetId,
  ProcessKind,
  ProcessStatus,
  PromptStyle,
  RuntimeProgress,
  SaveSource,
  SetupCheck,
  SettingsTab,
  SprintMode,
  StoredLogLine,
  Tab,
  UpdateInfo,
  UpdateProgress,
  Values,
} from './types'
import { backendText } from './backend-text'
import { esc, navigationIndex, renderChoices, renderSwitch } from './ui'
import './theme.css'
import './style.css'
import './shell.css'

const TABS: { id: Tab; label: string; icon: string }[] = [
  { id: 'Play', label: 'Play', icon: icons.play },
  { id: 'Setup', label: 'PC Setup', icon: icons.setup },
  { id: 'Settings', label: 'Settings', icon: icons.settings },
  { id: 'Mods', label: 'Mods', icon: icons.mods },
  { id: 'Runtimes', label: 'Runtimes', icon: icons.runtimes },
  { id: 'Console', label: 'Console', icon: icons.console },
]

const TITLE_CASE: Values = {
  default: 'Auto',
  borderless: 'Borderless',
  windowed: 'Windowed',
  'no tearing': 'No tearing',
  vrr: 'VRR (FreeSync / G-SYNC)',
  vsync: 'VSync',
  tearing: 'Allow tearing',
  dlss: 'DLSS',
  fsr: 'FSR',
  xess: 'XeSS',
  rcas: 'RCAS',
  cas: 'CAS',
  off: 'Off',
  on: 'On',
  boost: 'Boost',
  hardware: 'Hardware',
  native: 'Native / DLAA',
  quality: 'Quality',
  balanced: 'Balanced',
  performance: 'Performance',
  'ultra quality': 'Ultra Quality',
  'ultra performance': 'Ultra Performance',
  '2x': '2×',
  '3x': '3×',
  '4x': '4×',
  low: 'Low',
  medium: 'Medium',
  high: 'High',
  ultra: 'Ultra',
  full: 'Full',
}

const MAX_LOG_LINES = 8000
const app = document.querySelector<HTMLDivElement>('#app')!

/* Application State */
let boot: Bootstrap
let config: Config
let tab: Tab = 'Play'
let hardware: Hardware | undefined
let hardwarePending = true
let values: Values = {}
let definitions = new Map<string, Definition>()
let process: ProcessStatus | undefined
let starting = false
let stopping = false
let runtimeBusy = false
let runtimeLoading = false
let runtimeProgress: RuntimeProgress | undefined
let updateInfo: UpdateInfo | undefined
let updateChecking = false
let updateInstalling = false
let updateRevision = 0
let updateProgress: UpdateProgress | undefined
let updateDismissed = false
let packages: Package[] = []
let runtimesChecked = false
let runtimeRequest = 0
let settingsRequest = 0
type CacheEdit = { value: string; saved?: Promise<boolean> }
let cacheEdit: CacheEdit | undefined
let cacheWrite: { value: string; done: Promise<void> } | undefined
let configQueue: Promise<void> = Promise.resolve()
let settingsQueue: Promise<void> = Promise.resolve()
let pendingSettingWrites: Values = {}
let settingFlushTimer: number | undefined
let savingCount = 0
let saveFlashText = ''
let saveFlashTimer: number | undefined
let ready = false
let pathStates: Record<keyof Paths, PathCheckState> = {
  gameDir: { state: 'missing', detail: 'Checking…' },
  larpExe: { state: 'missing', detail: 'Checking…' },
  dataDir: { state: 'missing', detail: 'Checking…' },
  cacheDir: { state: 'missing', detail: 'Checking…' },
  bindings: { state: 'optional', detail: 'Optional' },
  shaderReplace: { state: 'optional', detail: 'Auto' },
  modsDir: { state: 'optional', detail: 'Optional' },
}
type NoticeAction = { label: string; action: string; primary?: boolean }
let notice: { text: string; error: boolean; actions?: NoticeAction[] } | undefined
let logLines: StoredLogLine[] = []
let logFilter: LogFilter = 'all'
let autoScroll = true
let search = ''
let settingsTab: SettingsTab = 'graphics'
let untestedOpen = false
let paletteOpen = false
let tokensOpen = false
let colorSaveTimer: number | undefined
const copyFeedback = new WeakMap<HTMLButtonElement, { html: string; timer: number }>()
let bindingsState: Bindings | undefined
let bindingsSource: BindingsPayload['source'] | undefined
let bindingsLoading = false
let bindingsError: string | undefined
let bindingsSaveTimer: number | undefined
let bindingsRevision = 0
let bindingsQueue: Promise<void> = Promise.resolve()
let lastSaveFailure: { error: unknown } | undefined
let capturedButton: number | null = null
let capturingBind: { action: string; index: number | null } | null = null
let lookKeysOpen = false

let telemetry: LiveTelemetry = { startedAt: null, fps: null, frameMs: null }
let shaderStats = new ShaderStats()
let shaderResult: { interrupted: boolean } | undefined

/* ============================================================================
 * Utilities
 * ============================================================================ */

function el<T extends HTMLElement = HTMLElement>(id: string): T | null {
  return document.getElementById(id) as T | null
}

function tx(source: string, ...args: (string | number)[]): string {
  return esc(t(source, ...args))
}

function baseName(path: string): string {
  const clean = path.replace(/[\\/]+$/, '')
  return clean.split(/[\\/]/).pop() || clean
}

function formatBytes(bytes: number): string {
  if (bytes >= 1024 ** 3) return t('{0} GiB', (bytes / 1024 ** 3).toFixed(1).replace(/\.0$/, ''))
  if (bytes >= 1024 ** 2) return t('{0} MiB', (bytes / 1024 ** 2).toFixed(1).replace(/\.0$/, ''))
  if (bytes >= 1024) return t('{0} KiB', Math.round(bytes / 1024))
  return t('{0} B', bytes)
}

function formatDuration(ms: number): string {
  const totalSec = Math.max(0, Math.floor(ms / 1000))
  const hours = Math.floor(totalSec / 3600)
  const mins = Math.floor((totalSec % 3600) / 60)
  const secs = totalSec % 60
  const pad = (n: number) => String(n).padStart(2, '0')
  return hours > 0 ? `${pad(hours)}:${pad(mins)}:${pad(secs)}` : `${pad(mins)}:${pad(secs)}`
}

function formatTimestamp(): string {
  const d = new Date()
  const pad = (n: number) => String(n).padStart(2, '0')
  return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`
}

function compactGpuName(gpu: string | null | undefined): string {
  if (!gpu) return hardwarePending ? t('Detecting…') : t('No GPU reported')
  return gpu
    .replace(/\bNVIDIA\s+GeForce\s+/i, '')
    .replace(/\bAMD\s+Radeon\s+/i, 'Radeon ')
    .replace(/\bIntel\(R\)\s+/i, 'Intel ')
    .replace(/\(TM\)|\(R\)/g, '')
    .replace(/\s+/g, ' ')
    .trim()
}

function isNvidiaGpu(): boolean {
  return vendor(hardware) === 'nvidia'
}

function isIntelGpu(): boolean {
  return vendor(hardware) === 'intel'
}

function selectedRuntimes() {
  return runtimePlan(packages, hardware, {
    upscaler: settingValue('upscaler'), generator: settingValue('frame_generator'),
    generation: settingValue('frame_generation'), rr: settingValue('ray_reconstruction'),
    int8: config.launch.dlssInt8 !== 'off', unlocker: config.launch.useMfgUnlocker,
  })
}

function frameGenerationOptions(): SegmentedOption[] {
  const gen = settingValue('frame_generator')
  const xessNonIntel = gen === 'xess' && !isIntelGpu()
  const fsrOnly2x = gen === 'fsr' || (!isNvidiaGpu() && gen === 'default')
  if (!xessNonIntel && !fsrOnly2x) return segmentedTitleControls.frame_generation
  const reason = fsrOnly2x
    ? 'FSR Frame Generation supports 2× only.'
    : 'Intel XeSS Frame Generation runs at 2× on NVIDIA/AMD GPUs (3×/4× require Intel Arc).'
  return segmentedTitleControls.frame_generation.map(opt =>
    opt.value === '3x' || opt.value === '4x' ? { ...opt, disabled: true, title: reason } : opt,
  )
}

function larpRootDir(): string {
  return config.paths.larpExe.replace(/[\\/][^\\/]+$/, '')
}

let mods: ModList | undefined
let modsBusy = false
let modsRequest = 0

function modsLocked(): boolean {
  return modsBusy || isBusyProcess() || stopping || runtimeBusy || updateInstalling
}

async function refreshMods(): Promise<void> {
  const id = ++modsRequest
  const root = config.paths.larpExe
  const extra = config.paths.modsDir
  try {
    const next = await invoke<ModList>('list_mods', { config })
    if (id !== modsRequest || root !== config.paths.larpExe || extra !== config.paths.modsDir) return
    mods = next
    if (tab === 'Mods') renderPane()
  } catch (error) {
    if (id === modsRequest && tab === 'Mods') setNotice(error, true)
  }
}

async function changeMods(action: () => Promise<unknown>): Promise<void> {
  if (modsLocked()) { renderPane(); return }
  modsBusy = true
  ++modsRequest
  const focusId = document.activeElement?.id
  if (tab === 'Mods') renderPane()
  try {
    await action()
  } catch (error) {
    setNotice(error, true)
  } finally {
    modsBusy = false
    await refreshMods()
    if (tab === 'Mods' && focusId && document.activeElement === document.body) el(focusId)?.focus({ preventScroll: true })
  }
}

async function setMod(change: ModChange, enabled: boolean): Promise<void> {
  switch (change.kind) {
    case 'native': {
      const previous = config.launch.disableNativeMods
      config.launch.disableNativeMods = !enabled
      try { await saveConfig('Native mods') }
      catch (error) { config.launch.disableNativeMods = previous; throw error }
      break
    }
    case 'file':
      await invoke('toggle_mod', { config, path: change.path, enabled })
      break
    case 'vise':
      await invoke('toggle_vise', { config, enabled })
      break
    case 'plugin':
    case 'script':
      await invoke('toggle_vise_item', { config, kind: change.kind, name: change.name, enabled })
  }
}

async function chooseModFolder(clear: boolean): Promise<void> {
  const old = config.paths.modsDir
  const selected = clear ? '' : await open({ directory: true, multiple: false, defaultPath: old || undefined })
  if (typeof selected !== 'string') return
  config.paths.modsDir = selected ? await invoke<string>('check_mods_dir', { config, path: selected }) : ''
  try { await saveConfig('Extra mods folder') }
  catch (error) { config.paths.modsDir = old; throw error }
}

function isBusyProcess(): boolean {
  return starting || !!process?.active
}

function settingValue(key: string): string {
  return pendingSettingWrites[key] ?? values[key] ?? 'default'
}

function isTitleModified(key: string): boolean {
  return settingValue(key) !== 'default'
}

function isLaunchModified(key: keyof LaunchOptions): boolean {
  return config.launch[key] !== boot.defaultLaunch[key]
}

function isFieldModified(key: string): boolean {
  if (key === 'resolution') return config.launch.resolution !== boot.defaultLaunch.resolution
  const def = definitions.get(key)
  if (def && !def.launchOnly) return isTitleModified(key)
  return isLaunchModified(key as keyof LaunchOptions)
}

function dlssFgStackState(): {
  checked: boolean
  dlssReady: boolean
  streamlineReady: boolean
  mfgReady: boolean
  missingIds: string[]
} {
  if (!runtimesChecked || packages.length === 0) {
    return { checked: false, dlssReady: false, streamlineReady: false, mfgReady: false, missingIds: [] }
  }
  const ok = (id: string) => {
    const p = packages.find(pkg => pkg.id === id)
    return p?.status === 'Verified'
  }
  const dlssReady = ok('dlss')
  const streamlineReady = ok('streamline')
  const mfgReady = ok('mfg')
  const missingIds: string[] = []
  if (!dlssReady) missingIds.push('dlss')
  if (!streamlineReady) missingIds.push('streamline')
  if (!mfgReady) missingIds.push('mfg')
  return { checked: true, dlssReady, streamlineReady, mfgReady, missingIds }
}

/** Contextual dimming rules inspired by Downhill Revived (`when` + `offHint`). */
function getFieldDimState(key: string): { disabled: boolean; offHint?: string } {
  if (config.launch.dsInput === 'sdl' && ['dsTriggers', 'dsTriggerStrength', 'dsLightbar'].includes(key)) {
    return { disabled: true }
  }
  const up = settingValue('upscaler')
  const fg = settingValue('frame_generation')
  const fgOff = fg === 'default' || fg === 'off'
  const gen = settingValue('frame_generator')

  if (!isNvidiaGpu() && ['dlssPreset', 'dlssInt8', 'ray_reconstruction', 'reflex', 'mfgUnlocker', 'useMfgUnlocker'].includes(key)) {
    return { disabled: true, offHint: t('DLSS needs an RTX card. FSR works on most GPUs.') }
  }
  if (key === 'upscaler_mode' || key === 'upscaler_sharpening') {
    if (up === 'off') return { disabled: true, offHint: t('Choose DLSS, FSR or XeSS to adjust this.') }
  }
  if (key === 'dlssPreset' || key === 'ray_reconstruction' || key === 'dlssInt8') {
    if (up === 'off' || up === 'fsr' || up === 'xess') {
      return { disabled: true, offHint: t('Only when Upscaler is set to DLSS or Auto.') }
    }
  }
  if (key === 'upscaler_sharpener') {
    if (up === 'off' || up === 'fsr' || up === 'xess') {
      return { disabled: true, offHint: t('Only when Upscaler is set to DLSS or Auto (FSR/XeSS handle sharpening).') }
    }
    const sharp = settingValue('upscaler_sharpening')
    if (sharp === 'off') {
      return { disabled: true, offHint: t('Only when Upscaler Sharpening is on.') }
    }
  }
  if (key === 'frame_generator') {
    if (fgOff) return { disabled: true, offHint: t('Turn on Frame Generation above to choose DLSS, FSR, or XeSS.') }
    // Resolve Auto at click time so the generator and multiplier share one save.
    if (hardwarePending) return { disabled: true, offHint: t('Detecting…') }
  }
  if (key === 'useMfgUnlocker') {
    if (fgOff) return { disabled: true, offHint: t('Turn on Frame Generation above to use MFG-Unlocker.') }
    if (gen === 'fsr' || gen === 'xess') return { disabled: true, offHint: t('Only used with DLSS Frame Generation.') }
  }
  return { disabled: false }
}

/* ============================================================================
 * Notices & Instant Auto-Save Persistence
 * ============================================================================ */

function setNotice(text?: unknown, error = false, actions?: NoticeAction[]): void {
  const primary = actions?.[0]?.action
  const recovery = primary === 'notice-open-runtimes' || primary === 'notice-pick-game' ||
    (primary === 'open-logs' && actions?.[0]?.primary)
  // Keep a repeated status from replacing a focused button or scrolling again.
  if (recovery && notice?.actions?.[0]?.action === primary && notice.text === text) return
  notice = text === undefined || text === '' ? undefined : { text: String(text), error, actions }
  renderNotice()
  if (recovery) el('notice')?.scrollIntoView({ block: 'nearest' })
}

function refineFailureNotice({ kind, message: raw, startupError, total }: ProcessStatus): { text: string; actions: NoticeAction[] } {
  // Keep native crash details in the console. Only the current child's diagnosis
  // can offer a startup action, never an HRESULT quoted in another message.
  const logs = { label: 'Open Logs Folder', action: 'open-logs' }
  if (startupError === 'agility') {
    return {
      text: 'Direct3D 12 failed to start (0x887E0003). Check the Agility SDK and install or repair it if needed.',
      actions: [{ label: 'Open Runtimes', action: 'notice-open-runtimes', primary: true }, logs],
    }
  }
  if (startupError === 'enhancedBarriers') {
    return {
      text: 'VODKA requires Direct3D 12 enhanced barriers, which are unavailable on the selected GPU (0x887A0004).',
      actions: [{ ...logs, primary: true }],
    }
  }
  if (startupError && typeof startupError === 'object' && 'd3d12' in startupError) {
    const code = '0x' + startupError.d3d12.toString(16).toUpperCase().padStart(8, '0')
    return {
      text: t('VODKA could not initialize Direct3D 12 ({0}). See launcher.log for details.', code),
      actions: [{ ...logs, primary: true }],
    }
  }
  if (startupError === 'gameBuild') {
    return {
      text: 'Unsupported game build. Choose a folder with an unmodified game_scarlett_master.exe from a supported build.',
      actions: [{ label: 'Choose Folder', action: 'notice-pick-game', primary: true }, logs],
    }
  }
  if (kind === 'shaders' && raw === 'Shader preparation incomplete') {
    // An empty scan can be retried with another game folder. Skipped shaders
    // or rejected pipelines alone do not implicate the folder.
    return {
      text: raw,
      actions: total === 0 ? [{ label: 'Choose Folder', action: 'notice-pick-game', primary: true }, logs] : [logs],
    }
  }
  // Refine the backend's diagnosis, never a code embedded in a panic or quoted game output.
  // In particular, 0xC0000409 alone says nothing about VRAM (#216).
  const isPagefileOom = /^Windows ran out of virtual memory \/ pagefile/i.test(raw)
  const gpuCode = /^GPU (?:failure|Driver Reset \/ Device Removed) \(0x(887a000[567])\)/i.exec(raw)?.[1]
  const isVramOom = /^Out of VRAM\b/i.test(raw)
  if (/internal VODKA error|0xc0000409/i.test(raw) && !isVramOom) {
    return { text: raw, actions: [logs] }
  }
  if (gpuCode) {
    // Only the canonical Play diagnosis carries a separate removal reason.
    // Neither a hang nor a reset establishes memory pressure.
    const reason = kind === 'play'
      ? /^GPU failure \(0x887A0005\)\. (DXGI_ERROR_DEVICE_HUNG \(0x887A0006\)|DXGI_ERROR_DEVICE_RESET \(0x887A0007\))\.$/.exec(raw)?.[1]
      : undefined
    const details = kind === 'play' && !config.launch.gpuCrashDiagnostics
      ? launchFields.find(field => field.key === 'gpuCrashDiagnostics') : undefined
    let text = t('GPU failure (0x{0})', gpuCode.toUpperCase())
    if (reason) text += ' · ' + reason
    if (details) text += '. ' + [t('Settings'), t('Advanced'), t(details.label)].join(' → ') + '. ' + t(details.description)
    return { text, actions: [{ ...logs, primary: true }] }
  }
  const missingFixes = setupChecks.filter(isBulkSetupFix)
  const warnings = setupChecks.filter(c => (c.status === 'bad' || c.status === 'warn') && !c.fix)

  const actions: NoticeAction[] = []
  if (missingFixes.length > 0) {
    actions.push({ label: t('Apply missing fixes ({0})', missingFixes.length), action: 'setup-apply-all', primary: true })
    actions.push({ label: t('Open PC Setup'), action: 'notice-open-setup' })
  }

  if (isPagefileOom) {
    const pf = setupChecks.find(c => c.id === 'pagefile')
    if (pf?.fix) {
      return {
        text: t('Windows ran out of virtual memory (os error 1455). {0} Click below to set your pagefile to System Managed, then restart Windows.', backendText(pf.detail)),
        actions: [
          { label: 'Set Pagefile to System Managed', action: 'setup-pagefile', primary: true },
          { label: 'Open PC Setup', action: 'notice-open-setup' },
          { label: 'Open Logs Folder', action: 'open-logs' },
        ],
      }
    }
    const detail = pf?.status === 'warn'
      ? backendText(pf.detail)
      : t('Free up 20+ GB on your Windows drive (or add a pagefile on another SSD) and close browsers/heavy apps.')
    return {
      text: t('Windows ran out of virtual memory (os error 1455). Commit limit was exhausted. {0}', detail),
      actions: [
        { label: 'Open PC Setup', action: 'notice-open-setup' },
        { label: 'Open Logs Folder', action: 'open-logs' },
      ],
    }
  }

  if (isVramOom) {
    const prefix = t('Out of video memory')

    if (missingFixes.length > 0) {
      const names = missingFixes.map(c => t(c.title)).join(', ')
      return {
        text: t('{0}. Review these items in PC Setup and try again: {1}.', prefix, names),
        actions: [...actions, { label: t('Open Logs Folder'), action: 'open-logs' }],
      }
    }

    // All PC Setup fixes are already applied — only suggest settings not yet lowered.
    const tips: string[] = []
    const tex = String(settingValue('texture_detail') ?? 'default').toLowerCase()
    if (tex === 'default' || tex === 'full' || tex === '0') tips.push(t('lower Texture Detail (-1 or -2)'))
    const fg = String(settingValue('frame_generation') ?? 'off').toLowerCase()
    if (fg !== 'off' && fg !== 'default' && fg !== '0') tips.push(t('try Frame Generation Off'))
    const mode = String(settingValue('upscaler_mode') ?? '').toLowerCase()
    if (mode === 'native' || mode === 'ultra quality' || mode === 'quality') {
      tips.push(t('lower Upscaler Mode to Balanced or Performance'))
    }
    if (config.launch.console === 'series-x') {
      tips.push(t('try Series S profile to cut VRAM usage'))
    }
    if (warnings.length > 0) {
      tips.push(t('check {0} in PC Setup', warnings.map(w => t(w.title)).join(', ')))
    }
    tips.push(t('close browsers and overlays (Discord, GeForce Experience, RivaTuner)'))

    const nextStep = tips.length > 0 ? t('To reduce GPU memory pressure: {0}.', tips.join('; ')) : ''
    return {
      text: t('{0}. {1} If this continues, share your logs.', prefix, nextStep),
      actions: [
        { label: t('Open Graphics Settings'), action: 'notice-open-graphics', primary: true },
        { label: t('Open Logs Folder'), action: 'open-logs' },
      ],
    }
  }

  actions.push({ label: t('Open Logs Folder'), action: 'open-logs' })
  return { text: raw, actions }
}

function renderNotice(): void {
  const host = el('notice')
  if (!host) return
  if (!notice) {
    host.hidden = true
    return
  }
  host.hidden = false
  host.classList.toggle('error', notice.error)
  const actionsHtml = notice.actions?.length
    ? `<div class="notice-actions">${notice.actions
        .map(a => `<button type="button" class="btn sm${a.primary ? ' primary' : ''}" data-action="${esc(a.action)}"><span>${tx(a.label)}</span></button>`)
        .join('')}</div>`
    : ''
  host.innerHTML = `<div class="notice-body"><span>${esc(backendText(notice.text))}</span>${actionsHtml}</div>
    <button type="button" class="notice-close" data-action="dismiss-notice" aria-label="${tx('Dismiss notice')}">${icons.close}</button>`
}

function flashSaved(label: string): void {
  saveFlashText = label
  window.clearTimeout(saveFlashTimer)
  updateSyncPill()
  saveFlashTimer = window.setTimeout(() => {
    saveFlashText = ''
    updateSyncPill()
  }, 2400)
}

function updateSyncPill(): void {
  const pill = el('settings-sync-pill')
  if (!pill) return
  if (savingCount > 0) {
    pill.classList.add('is-busy')
    pill.innerHTML = `<span class="dot live"></span><span>${tx('Saving…')}</span>`
  } else if (saveFlashText) {
    pill.classList.remove('is-busy')
    pill.innerHTML = `<span class="dot ok"></span><span>${esc(saveFlashText)}</span>`
  } else {
    pill.classList.remove('is-busy')
    pill.innerHTML = `<span class="dot ok"></span><span>${tx('Auto-saved')}</span>`
  }
  pill.classList.toggle('is-flash', savingCount === 0 && !!saveFlashText)
  pill.title = t('Changes save automatically')
}

function reportSaveFailure(error: unknown): void {
  lastSaveFailure = { error }
  setNotice(error, true)
}

function saveConfig(flashLabel?: string, path?: { key: 'cacheDir' | 'larpExe', value: string }): Promise<void> {
  const snapshot = structuredClone(config)
  savingCount++
  updateSyncPill()
  const write = configQueue.then(async () => {
    // Resolve these paths when the queued write starts. A failed edit must
    // never redirect an update or leak into a later, unrelated save.
    snapshot.paths.cacheDir = config.paths.cacheDir
    snapshot.paths.larpExe = config.paths.larpExe
    if (path) snapshot.paths[path.key] = path.value
    await invoke<void>('save_config', { config: snapshot })
    if (path) config.paths[path.key] = path.value
  })
  configQueue = write
    .then(() => {
      if (flashLabel) flashSaved(t('Saved · {0}', t(flashLabel)))
    })
    .catch(reportSaveFailure)
    .finally(() => {
      savingCount = Math.max(0, savingCount - 1)
      updateSyncPill()
    })
  return write
}

function flushSettingWrites(flashLabel?: string): Promise<void> {
  window.clearTimeout(settingFlushTimer)
  settingFlushTimer = undefined
  const batch = { ...pendingSettingWrites }
  const keys = Object.keys(batch)
  if (!keys.length) return settingsQueue
  pendingSettingWrites = {}

  if (!config.paths.dataDir) {
    reportSaveFailure(t('Configure Data Directory in Settings → Game & Paths to save settings.ini.'))
    return Promise.resolve()
  }

  savingCount++
  const request = ++settingsRequest
  updateSyncPill()
  const dataDir = config.paths.dataDir
  const write = settingsQueue.then(() => invoke<Values>('save_settings', { dataDir, changes: batch }))
  let failed = false
  settingsQueue = write
    .then(result => {
      if (request !== settingsRequest) return
      values = result
      if (flashLabel) flashSaved(t('Saved · {0}', t(flashLabel)))
    })
    .catch(error => {
      failed = true
      reportSaveFailure(error)
    })
    .finally(() => {
      savingCount = Math.max(0, savingCount - 1)
      updateSyncPill()
      if (failed) void refreshSettings()
    })
  return settingsQueue
}

function saveTitleSetting(key: string, nextValue: string, label?: string, debounceMs = 0): void {
  settingsRequest++ // Invalidate older reads and writes even while this edit is debounced.
  if (nextValue === 'default') delete values[key]
  else values[key] = nextValue
  pendingSettingWrites[key] = nextValue

  // An unidentified GPU may still support DLSS. Preserve its multiplier on Auto.
  if (key === 'frame_generator' && (nextValue !== 'default' || vendor(hardware) !== 'unknown')) {
    const fg = settingValue('frame_generation')
    if (frameGenerationOptions().some(opt => opt.value === fg && opt.disabled)) {
      values.frame_generation = '2x'
      pendingSettingWrites.frame_generation = '2x'
    }
  }

  const readable = label ?? definitions.get(key)?.label ?? key
  // A default write can mean Off, Borderless or Full depending on the control.
  const option = segmentedTitleControls[key]?.find(opt => opt.matches?.includes(nextValue) ?? opt.value === nextValue)
  const valLabel = option ? t(option.label)
    : titleSwitchOff[key] === nextValue ? t('Off') : formatChoiceLabel(nextValue)
  const flashMsg = `${t(readable)}: ${valLabel}`

  if (debounceMs > 0) {
    window.clearTimeout(settingFlushTimer)
    settingFlushTimer = window.setTimeout(() => {
      void flushSettingWrites(flashMsg)
    }, debounceMs)
  } else {
    void flushSettingWrites(flashMsg)
  }
}

function scheduleColorSave(): void {
  window.clearTimeout(colorSaveTimer)
  colorSaveTimer = window.setTimeout(() => {
    colorSaveTimer = undefined
    void saveConfig().catch(() => undefined)
  }, 220)
}

/* ============================================================================
 * Live Process Log Parsing (FPS & Shader Prep Counters)
 * ============================================================================ */

function resetLiveMetrics(kind: ProcessKind): void {
  telemetry = { startedAt: Date.now(), fps: null, frameMs: null }
  if (kind === 'shaders') {
    shaderStats = new ShaderStats()
    shaderResult = undefined
  }
}

function ingestLogMetrics(line: LogLine): void {
  const text = line.text
  if (process?.active && process.kind === 'play' && updateFrameMetrics(telemetry, text)) {
    updateHeroLiveReadout()
    updateTopbarLiveChip()
  }
  if (process?.active && process.kind === 'shaders' && shaderStats.ingest(text)) updateShaderDrawer()

}

/* ============================================================================
 * Chrome, Navigation & Live Indicator Updates
 * ============================================================================ */

function getPageTitleHtml(): string {
  if (tab === 'Setup') return esc(t('PC Setup'))
  if (tab !== 'Play') return esc(t(tab))
  if (process?.active && process.kind === 'play') return tx('Playing')
  if (process?.active && process.kind === 'shaders') return esc(t('Prepare Shaders'))
  if (!ready) return tx('Set up VODKA')
  return esc(t('Ready to play'))
}

function getTopbarSubtitle(): string {
  switch (tab) {
    case 'Play':
      return ready
        ? t('Changes save automatically')
        : t('Select the game folder and vodka.exe.')
    case 'Setup':
      return t('Check your PC for common problems.')
    case 'Settings':
      return t('Saves automatically. Restart the game to apply changes.')
    case 'Mods':
      return t('Changes apply the next time you play.')
    case 'Runtimes': {
      const { verified, recommended } = selectedRuntimes()
      return runtimesChecked
        ? t('{0} / {1} verified · SHA-256', verified, recommended.length)
        : t('Signed runtimes & MFG-Unlocker')
    }
    case 'Console':
      return t('{0} lines captured', logLines.length.toLocaleString(getLanguage()))
  }
}

function updateTopbarLiveChip(): void {
  const chip = el('topbar-live-chip')
  if (!chip) return
  if (process?.active) {
    chip.hidden = false
    const label = el('topbar-live-label')
    if (label) {
      if (process.kind === 'play') {
        const elapsed = telemetry.startedAt ? formatDuration(Date.now() - telemetry.startedAt) : '00:00'
        const fpsPart = telemetry.fps != null ? ` · ${telemetry.fps.toFixed(0)} FPS` : ''
        label.textContent = t('Running {0}{1}', elapsed, fpsPart)
      } else if (process.kind === 'shaders') {
        const pct =
          process.done != null && process.total != null && process.total > 0
            ? ` ${Math.round((Math.min(process.done, process.total) / process.total) * 100)}%`
            : ''
        label.textContent = t('Shaders{0}', pct)
      } else {
        label.textContent = t('NV Profile…')
      }
    }
  } else if (runtimeBusy) {
    chip.hidden = false
    const label = el('topbar-live-label')
    if (label) label.textContent = runtimeProgress?.message ? t('Installing · {0}', backendText(runtimeProgress.message)) : t('Installing runtimes…')
  } else {
    chip.hidden = true
  }
}

function updatePaletteTrigger(): void {
  const active = detectActivePreset(config.theme)
  const custom = hasCustomTokenOverrides(config.theme)
  const preset = getPreset(active)
  const resolved = resolveEffectiveTokens(config.theme)
  const nameEl = el('palette-trigger-name')
  const swatchesEl = el('palette-trigger-swatches')
  if (nameEl) nameEl.textContent = custom ? t('{0} (Custom)', t(preset.name)) : t(preset.name)
  if (swatchesEl) {
    swatchesEl.innerHTML = [resolved.bg, resolved.surface, resolved.accent]
      .map(c => `<span class="swatch-dot" style="background:${c}"></span>`)
      .join('')
  }
  for (const btn of document.querySelectorAll<HTMLButtonElement>('.theme-chip[data-preset]')) {
    btn.setAttribute('aria-pressed', String(btn.dataset.preset === active && !custom))
  }
}

function updateChrome(): void {
  for (const btn of document.querySelectorAll<HTMLButtonElement>('.rail-nav [role="tab"][data-tab]')) {
    const selected = btn.dataset.tab === tab
    btn.setAttribute('aria-selected', String(selected))
    btn.tabIndex = selected ? 0 : -1
  }

  const runtimesBadge = el('nav-badge-runtimes')
  if (runtimesBadge) {
    const missing = selectedRuntimes().pending.length
    if (!runtimesChecked || packages.length === 0 || missing === 0) {
      runtimesBadge.hidden = true
    } else {
      runtimesBadge.hidden = false
      runtimesBadge.textContent = String(missing)
    }
  }

  const consoleDot = el('nav-dot-console')
  if (consoleDot) consoleDot.hidden = !process?.active

  const statusDot = el('rail-status-dot')
  const statusText = el('rail-status-text')
  if (statusDot && statusText) {
    statusDot.className = 'dot'
    if (stopping) {
      statusDot.classList.add('warn')
      statusText.textContent = t('Stopping…')
    } else if (process?.active) {
      statusDot.classList.add('live')
      if (process.kind === 'play') {
        const elapsed = telemetry.startedAt ? formatDuration(Date.now() - telemetry.startedAt) : '00:00'
        statusText.textContent = t('Running · {0}', elapsed)
      } else if (process.kind === 'shaders') {
        const pct =
          process.done != null && process.total != null && process.total > 0
            ? ` · ${Math.round((Math.min(process.done, process.total) / process.total) * 100)}%`
            : ''
        statusText.textContent = t('Shaders{0}', pct)
      } else {
        statusText.textContent = t('NV Profile…')
      }
    } else if (starting) {
      statusDot.classList.add('live')
      statusText.textContent = t('Starting…')
    } else if (updateInstalling) {
      statusDot.classList.add('live')
      statusText.textContent = t('Updating…')
    } else if (runtimeBusy) {
      statusDot.classList.add('live')
      statusText.textContent = t('Installing…')
    } else if (process?.failed) {
      statusDot.classList.add('danger')
      statusText.textContent = t('Last run failed')
    } else if (ready) {
      statusDot.classList.add('ok')
      statusText.textContent = t('Ready to play')
    } else {
      statusDot.classList.add('warn')
      statusText.textContent = t('Setup required')
    }
  }

  const titleEl = el('topbar-title')
  const metaEl = el('topbar-meta')
  if (titleEl) titleEl.innerHTML = getPageTitleHtml()
  if (metaEl) metaEl.textContent = getTopbarSubtitle()
  updateTopbarLiveChip()
  updatePaletteTrigger()

  const quickLaunch = el<HTMLButtonElement>('topbar-launch')
  if (quickLaunch) {
    const isRunning = !!process?.active
    const label = isRunning
      ? stopping
        ? process?.kind === 'play' ? t('Stopping…') : t('Canceling…')
        : process?.kind === 'play' ? t('Stop') : t('Cancel')
      : starting
        ? t('Starting…')
        : t('Play')
    quickLaunch.innerHTML = `${isRunning ? icons.stop : icons.play}<span>${esc(label)}</span>`
    quickLaunch.classList.toggle('is-running', isRunning)
    quickLaunch.disabled = stopping || starting || runtimeBusy || updateInstalling || (!isRunning && !ready)
    quickLaunch.title = !isRunning && !ready ? t('Finish setup on the Play page first') : ''
  }

  updateHeroButtons()
  updateShaderDrawer()
  updateSyncPill()
  drawUpdateUi()

  for (const btn of document.querySelectorAll<HTMLButtonElement>('[data-process]')) {
    const kind = btn.dataset.process as ProcessKind
    const valid = pathsReady(kind, pathStates)
    btn.disabled = isBusyProcess() || runtimeBusy || updateInstalling || !valid
    if (kind === 'shaders') {
      btn.title = valid ? t("Translate and cache the game's shaders ahead of play") : t('Finish setup on the Play page first')
    }
  }
  for (const btn of document.querySelectorAll<HTMLButtonElement>('[data-runtime]')) {
    btn.disabled = isBusyProcess() || runtimeBusy || updateInstalling || btn.dataset.unavailable === 'true'
  }
  for (const btn of document.querySelectorAll<HTMLButtonElement>('[data-action="install-dlss-fg"]')) {
    btn.disabled = isBusyProcess() || runtimeBusy || updateInstalling || !config.paths.larpExe
  }
}

/* ============================================================================
 * Shared Control Renderers (Clean Flat Hairline Rows)
 * ============================================================================ */

function formatChoiceLabel(value: string): string {
  if (TITLE_CASE[value]) return t(TITLE_CASE[value])
  if (/^\d+x\d+$/.test(value)) return value.replace('x', '×')
  return t(value.charAt(0).toUpperCase() + value.slice(1))
}

function renderSegmentedHtml(
  kind: 'setting' | 'option',
  key: string,
  current: string,
  options: SegmentedOption[],
  disabled = false,
): string {
  const label = kind === 'setting' ? definitions.get(key)?.label : launchFields.find(f => f.key === key)?.label
  if (!isNvidiaGpu() && (key === 'upscaler' || key === 'frame_generator')) {
    options = options.filter(option => option.value !== 'dlss')
    if (current === 'dlss') current = 'default'
  }
  return renderChoices(kind, key, label ?? key, current, options, disabled)
}

function formatSliderReadout(
  key: string,
  val: string,
): { text: string; isDefault: boolean; index: number; min: number; max: number; pct: number } {
  if (key === 'first_person_fov') {
    return fovSlider(definitions.get(key)?.choices ?? [], val, t('Default'))
  }
  if (key === 'upscaler_sharpening') {
    const steps = ['off', '0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9', '1']
    if (val === 'default') return { text: t('Auto (0.2)'), isDefault: true, index: 2, min: 0, max: 10, pct: 20 }
    if (val === 'off') return { text: t('Off'), isDefault: false, index: 0, min: 0, max: 10, pct: 0 }
    const idx = Math.max(0, steps.indexOf(val))
    const numeric = Number.parseFloat(val)
    return {
      text: Number.isFinite(numeric) ? numeric.toFixed(1) : val,
      isDefault: false,
      index: idx,
      min: 0,
      max: 10,
      pct: (idx / 10) * 100,
    }
  }
  if (val === 'default') {
    return { text: t('Auto (2.40)'), isDefault: true, index: 15, min: 0, max: 30, pct: 50 }
  }
  const num = Number.parseInt(val, 10)
  const clamped = Number.isFinite(num) ? Math.min(30, Math.max(0, num)) : 15
  const gammaVal = (clamped * 0.0533 + 1.6).toFixed(2)
  return {
    text: `${clamped} · ${gammaVal}γ`,
    isDefault: false,
    index: clamped,
    min: 0,
    max: 30,
    pct: (clamped / 30) * 100,
  }
}

function defaultResolutionLabel(): string {
  return isSeriesS()
    ? t('Default ({0} · {1})', '1920×1080', 'Series S')
    : t('Default ({0} · {1})', '3840×2160', 'Series X')
}

function renderResolutionSelectHtml(id: string): string {
  const resDef = definitions.get('resolution')
  const choices = resDef?.choices ?? ['1280x720', '1600x900', '1920x1080', '2560x1440', '3840x2160']
  const current = config.launch.resolution
  const opts: [string, string][] = [
    ['default', defaultResolutionLabel()],
    ...choices.map(c => [c, formatChoiceLabel(c)] as [string, string]),
  ]
  return `
    <div class="select-wrap">
      <select id="${id}" class="select-native" aria-label="${tx('Resolution')}" data-option="resolution">
        ${opts.map(([v, l]) => `<option value="${esc(v)}"${current === v ? ' selected' : ''}>${tx(l)}</option>`).join('')}
      </select>
      <span class="select-chevron">${icons.chevron}</span>
    </div>`
}

function isSeriesS(): boolean {
  return config.launch.console === 'series-s'
}

function nativeAvailable(): boolean {
  return allowsNative(config.launch.console, config.launch.resolution, settingValue('upscaler'), isNvidiaGpu())
}

// Keep a saved Native preference when changing profile or resolution. Display
// the effective fallback without silently overwriting the player's INI.
function displayChoice(key: string): string {
  const value = settingValue(key)
  return key === 'upscaler_mode' && value === 'native' && !nativeAvailable() ? 'quality' : value
}

function choicesFor(key: string, choices: string[]): string[] {
  return key === 'upscaler_mode' && !nativeAvailable() ? choices.filter(c => c !== 'native') : choices
}

function renderUpscalerModeSelectHtml(id: string, disabled = false): string {
  const def = definitions.get('upscaler_mode')
  const choices = choicesFor('upscaler_mode', def?.choices ?? ['native', 'ultra quality', 'quality', 'balanced', 'performance', 'ultra performance'])
  const current = displayChoice('upscaler_mode')
  const { console: profile, resolution } = config.launch
  const backend = settingValue('upscaler')
  const opts = ['default', ...choices].map(mode => {
    const label = mode === 'default' ? t('Auto') : formatChoiceLabel(mode)
    const size = renderDimensions(profile, resolution, mode, backend, isNvidiaGpu())
    return [mode, size ? `${label} · \u2066${size}\u2069` : label]
  })
  return `
    <div class="select-wrap">
      <select id="${id}" class="select-native" aria-label="${tx(def?.label ?? 'Upscaler mode')}" data-setting="upscaler_mode"${disabled ? ' disabled' : ''}>
        ${opts.map(([v, l]) => `<option value="${esc(v)}"${current === v ? ' selected' : ''}>${esc(l)}</option>`).join('')}
      </select>
      <span class="select-chevron">${icons.chevron}</span>
    </div>`
}

/* ============================================================================
 * PLAY VIEW (First-Run 2-Step Setup OR Ready Quick-Launch + Quick Graphics)
 * ============================================================================ */

// The Play/Stop button lives in the footer (updateChrome); the Play page only shows live stats.
function updateHeroButtons(): void {
  updateHeroLiveReadout()
}

function updateHeroLiveReadout(): void {
  const box = el('hero-telemetry')
  if (!box) return
  const show = !!process?.active && process.kind === 'play'
  box.hidden = !show
  if (!show) return

  const elapsedEl = el('telemetry-elapsed')
  const fpsEl = el('telemetry-fps')
  const msEl = el('telemetry-ms')
  if (elapsedEl) {
    elapsedEl.textContent = telemetry.startedAt ? formatDuration(Date.now() - telemetry.startedAt) : '00:00'
  }
  if (fpsEl) {
    fpsEl.innerHTML = telemetry.fps != null ? `${telemetry.fps.toFixed(1)}<small>FPS</small>` : '—'
  }
  if (msEl) {
    msEl.innerHTML = telemetry.frameMs != null ? `${telemetry.frameMs.toFixed(1)}<small>${tx('ms')}</small>` : '—'
  }
}

function updateShaderDrawer(): void {
  const result = el('shader-result')
  const summary = el('shader-result-text')
  if (result && summary) {
    result.hidden = !shaderResult || !!process?.active
    if (shaderResult) summary.textContent = shaderStats.summary(shaderResult.interrupted, t, getLanguage())
  }
  const drawer = el('shader-drawer')
  if (!drawer) return
  const show = !!process?.active && process.kind === 'shaders'
  drawer.hidden = !show
  const limitEl = el('shader-compile-limit')
  if (limitEl) {
    const limit = show ? shaderStats.compileLimit : null
    const notice = !limit ? '' : limit.reason === 'commit'
      ? t('Windows is near its commit limit. Worker limit reduced to {0}.', limit.workers)
      : t('Available RAM is low. Worker limit reduced to {0}.', limit.workers)
    limitEl.hidden = !notice
    if (limitEl.textContent !== notice) limitEl.textContent = notice
  }
  if (!show || !process) return

  const msgEl = el('shader-msg')
  const pctEl = el('shader-pct')
  const track = el('shader-track')
  const fill = el('shader-fill')
  const cTrans = el('shader-c-translated')
  const cCached = el('shader-c-cached')
  const cPipes = el('shader-c-pipelines')
  const cElapsed = el('shader-c-elapsed')
  const cancelBtn = el<HTMLButtonElement>('shader-cancel')

  const label = el('shader-counter-label')
  if (label) label.textContent = t(shaderStats.label)
  const done = process.done ?? shaderStats.done
  const total = process.total ?? shaderStats.total
  const hasDeterminate = done != null && total != null && total > 0
  const pct = hasDeterminate ? Math.min(100, Math.round((Math.min(done, total) / total) * 100)) : null

  if (msgEl) {
    if (hasDeterminate) {
      msgEl.textContent = t('Translating shaders · {0} / {1}', done.toLocaleString(getLanguage()), total.toLocaleString(getLanguage()))
    } else if (!process.message || /^preparing shaders$/i.test(process.message.trim()) || /^starting/i.test(process.message.trim())) {
      msgEl.textContent = t('Scanning game shader archives (~1–2 min on first pass)…')
    } else {
      msgEl.textContent = backendText(process.message)
    }
  }
  if (cancelBtn) cancelBtn.disabled = stopping

  if (pctEl) pctEl.textContent = pct != null ? `${pct}%` : '…'
  if (track && fill) {
    track.classList.toggle('indeterminate', !hasDeterminate)
    fill.style.width = pct != null ? `${pct}%` : '34%'
  }

  if (cTrans) {
    cTrans.textContent =
      done != null && total != null ? `${done.toLocaleString(getLanguage())} / ${total.toLocaleString(getLanguage())}` : done != null ? done.toLocaleString(getLanguage()) : '—'
  }
  if (cCached) cCached.textContent = shaderStats.cached != null ? shaderStats.cached.toLocaleString(getLanguage()) : '—'
  if (cPipes) cPipes.textContent = shaderStats.pipelines != null ? shaderStats.pipelines.toLocaleString(getLanguage()) : '—'
  if (cElapsed) {
    cElapsed.textContent = telemetry.startedAt ? formatDuration(Date.now() - telemetry.startedAt) : '00:00'
  }
}

function renderFirstRunSetup(): string {
  const step1Done = pathStates.gameDir.state === 'ok'
  const step2Done = pathStates.larpExe.state === 'ok'
  const extraIssue =
    pathStates.dataDir.detail === 'Checking…' ? ''
    : pathStates.dataDir.state !== 'ok'
      ? t('Data directory: {0}', backendText(pathStates.dataDir.detail))
      : pathStates.cacheDir.state !== 'ok'
        ? t('Cache directory: {0}', backendText(pathStates.cacheDir.detail))
        : ''

  return `
    <section class="onboarding-card" aria-label="${tx('First-time setup')}">
      <ol class="setup-steps">
        <li class="setup-step ${step1Done ? 'done' : 'now'}">
          <span class="step-num">${step1Done ? icons.check : '1'}</span>
          <div class="step-copy">
            <strong>${tx('Choose your game folder')}</strong>
            <small class="${pathStates.gameDir.state === 'error' ? 'bad' : ''}">${esc(
              step1Done ? config.paths.gameDir : pathStates.gameDir.state === 'error' ? backendText(pathStates.gameDir.detail) : t('Folder containing game_scarlett_master.exe'),
            )}</small>
          </div>
          <button type="button" id="choose-game" class="btn ${step1Done ? 'sm' : 'primary sm'}" data-pick="gameDir">
            ${icons.folder}<span>${step1Done ? t('Change') : t('Choose Folder')}</span>
          </button>
        </li>
        <li class="setup-step ${step2Done ? 'done' : step1Done ? 'now' : ''}">
          <span class="step-num">${step2Done ? icons.check : '2'}</span>
          <div class="step-copy">
            <strong>${tx('Locate vodka.exe')}</strong>
            <small class="${pathStates.larpExe.state === 'error' ? 'bad' : ''}">${esc(
              step2Done ? config.paths.larpExe : pathStates.larpExe.state === 'error' ? backendText(pathStates.larpExe.detail) : t('Found automatically when placed beside the launcher'),
            )}</small>
          </div>
          <button type="button" id="choose-core" class="btn ${step2Done ? 'sm' : step1Done ? 'primary sm' : 'sm'}" data-pick="larpExe">
            ${icons.folder}<span>${step2Done ? t('Change') : t('Browse')}</span>
          </button>
        </li>
      </ol>
      ${
        extraIssue
          ? `<div class="setup-extra-issue">
              <span class="dot warn"></span>
              <span>${esc(extraIssue)}</span>
              <button type="button" class="link-btn" data-jump-settings="game"
                data-focus-path="${pathStates.dataDir.state !== 'ok' ? 'dataDir' : 'cacheDir'}">${tx('Fix in Game & Paths')}</button>
            </div>`
          : ''
      }
      <button type="button" class="link-btn review-pc" id="review-pc" data-tab="Setup">
        ${icons.setup}<span>${tx('Review PC recommendations')}</span>
      </button>
    </section>`
}

function renderMfgBannerOnPlay(): string {
  if (!isNvidiaGpu()) return ''
  const stack = dlssFgStackState()
  const fgVal = settingValue('frame_generation')
  const fgActive = fgVal !== 'default' && fgVal !== 'off'
  const genVal = settingValue('frame_generator')
  const usingDlssFg = fgActive && genVal !== 'fsr' && genVal !== 'xess'

  if (!stack.checked) return ''

  if (stack.streamlineReady && stack.mfgReady) {
    const enabled = config.launch.useMfgUnlocker
    return `
      <div class="mfg-inline-bar">
        <div class="mfg-inline-info">
          <span class="dot ${enabled ? 'ok' : 'hollow'}"></span>
          <span>
            <strong>MFG-Unlocker v1.7.3</strong>
            <span class="mfg-inline-sub">${
              enabled
                ? usingDlssFg
                  ? t('Active · DLSS Frame Gen unlocked for RTX 20/30/40')
                  : t('Ready · unlocks DLSS Frame Gen (2×–4×) on RTX 20/30/40')
                : t('Installed but turned off')
            }</span>
          </span>
        </div>
        <div class="mfg-inline-actions">
          ${
            !usingDlssFg
              ? `<button type="button" class="btn sm" data-action="apply-best-preset">${tx('Enable DLSS FG 2×')}</button>`
              : ''
          }
          ${renderSwitch('option', 'useMfgUnlocker', 'Toggle built-in MFG-Unlocker', enabled)}
        </div>
      </div>`
  }

  return `
    <div class="mfg-inline-bar is-missing">
      <div class="mfg-inline-info">
        <span class="dot warn"></span>
        <span>
          <strong>${tx('Unlock Native DLSS Frame Generation')}</strong>
          <span class="mfg-inline-sub">${tx('Install Streamline + built-in MFG-Unlocker (RTX 20/30/40) — much cleaner than FSR FG.')}</span>
        </span>
      </div>
      <div class="mfg-inline-actions">
        <button type="button" class="btn sm primary" data-action="install-dlss-fg">
          ${icons.download}<span>${tx('Install & Unlock')}</span>
        </button>
      </div>
    </div>`
}

function renderXessBannerOnPlay(): string {
  if (!runtimesChecked) return ''
  const up = settingValue('upscaler')
  const fg = settingValue('frame_generation')
  const fgActive = fg !== 'default' && fg !== 'off'
  const gen = settingValue('frame_generator')
  const wantsXess = up === 'xess' || (fgActive && gen === 'xess')
  if (!wantsXess) return ''
  const missing = packages.some(pkg => pkg.id === 'xess' && pkg.status === 'Missing')
  if (!missing) return ''
  const unavailable = !config.paths.larpExe
  const disabled = unavailable || runtimeBusy || isBusyProcess() || updateInstalling
  return `
    <div class="mfg-inline-bar is-missing">
      <div class="mfg-inline-info">
        <span class="dot warn"></span>
        <span>
          <strong>${tx('Intel XeSS 3.0.2 Runtime Required')}</strong>
          <span class="mfg-inline-sub">${tx('Download verified Intel XeSS SR + Frame Gen + XeLL DLLs in one click.')}</span>
        </span>
      </div>
      <div class="mfg-inline-actions">
        <button type="button" class="btn sm primary" data-runtime="xess" data-unavailable="${unavailable}"${disabled ? ' disabled' : ''}>
          ${icons.download}<span>${tx('Install XeSS')}</span>
        </button>
      </div>
    </div>`
}

function renderQuickGraphicsInner(): string {
  const up = settingValue('upscaler')
  const fg = settingValue('frame_generation')
  const generatorDisabled = getFieldDimState('frame_generator').disabled
  const gen = settingValue('frame_generator')

  const row = (label: string, hint: string, control: string): string => `
      <div class="quick-item">
        <div class="quick-copy">
          <span class="quick-label">${esc(label)}</span>
          <small class="quick-hint">${esc(hint)}</small>
        </div>
        <div class="quick-pair">${control}</div>
      </div>`

  return `
    <div class="quick-grid">
      ${row(
        t('Console profile'),
        t('Series S uses less video memory. Series X shows more detail.'),
        renderSegmentedHtml('option', 'console', config.launch.console, [
          { value: 'series-s', label: 'Series S' },
          { value: 'series-x', label: 'Series X' },
        ]),
      )}
      ${row(t('Resolution'), t('Size of the game window.'), renderResolutionSelectHtml('quick-resolution'))}
      ${row(
        t('Upscaler'),
        displayChoice('upscaler_mode') !== settingValue('upscaler_mode') && up !== 'off'
          ? t('DLAA is unavailable with these settings. Using Quality.')
          : t('Boosts FPS by rendering fewer pixels.'),
        renderSegmentedHtml('setting', 'upscaler', up, segmentedTitleControls.upscaler) +
          renderUpscalerModeSelectHtml('quick-upscaler-mode', up === 'off'),
      )}
      ${row(
        t('Frame generation'),
        !generatorDisabled && gen === 'xess' && !isIntelGpu()
          ? t('Intel XeSS runs at 2× on NVIDIA/AMD (3×/4× require Intel Arc).')
          : !generatorDisabled && gen === 'fsr'
            ? t('AMD FSR inserts 1 generated frame (2×) on any GPU.')
            : t('Adds extra frames for smoother motion.'),
        renderSegmentedHtml('setting', 'frame_generation', fg, frameGenerationOptions()) +
          renderSegmentedHtml('setting', 'frame_generator', gen, segmentedTitleControls.frame_generator, generatorDisabled),
      )}
      ${row(
        t('FPS cap'),
        t('Highest frame rate the game runs at.'),
        renderSegmentedHtml('setting', 'frame_rate', settingValue('frame_rate'), segmentedTitleControls.frame_rate),
      )}
    </div>
    ${renderXessBannerOnPlay()}
    ${renderMfgBannerOnPlay()}`
}

function updateQuickGraphics(): void {
  const host = el('quick-graphics-body')
  if (host) replaceContent(host, renderQuickGraphicsInner())
  updateChrome()
}

function renderFactsBarInner(): string {
  const gpuShort = compactGpuName(hardware?.gpu)
  const vram = hardware?.vramBytes != null ? formatBytes(hardware.vramBytes) : ''
  const gpuLine = vram ? `${gpuShort} · ${vram}` : gpuShort
  const gameName = config.paths.gameDir ? baseName(config.paths.gameDir) : t('Not set')
  const { verified: verifiedCount, recommended, pending } = selectedRuntimes()
  const totalCount = recommended.length
  const rtOk = runtimesChecked && totalCount > 0 && verifiedCount === totalCount
  const rtLabel = !runtimesChecked
    ? t('Checking runtimes…')
    : rtOk
      ? t('{0}/{1} runtimes verified', verifiedCount, totalCount)
      : pending.some(p => p.mismatched.length) ? t('Repair required') : t('Missing runtimes: {0}', totalCount - verifiedCount)

  return `
    <span class="fact-item" title="${esc(hardware?.gpu ?? '')}">
      <span class="dot ok"></span>
      <span>${esc(gpuLine)}</span>
    </span>
    <button type="button" class="fact-item clickable" id="fact-game" data-jump-settings="game" data-focus-path="gameDir" title="${esc(config.paths.gameDir)}">
      ${icons.folder}
      <span>${esc(gameName)}</span>
    </button>
    <button type="button" class="fact-item clickable" id="fact-runtimes" data-tab="Runtimes">
      <span class="dot ${!runtimesChecked ? 'hollow' : rtOk ? 'ok' : 'warn'}"></span>
      <span>${esc(rtLabel)}</span>
    </button>`
}

function updateFactsBar(): void {
  const bar = el('play-facts')
  if (bar) replaceContent(bar, renderFactsBarInner())
}

function renderPlay(): string {
  // Prepare can run before the data folder is ready for Play.
  return `
    <div class="play-stack">
      ${!ready ? renderFirstRunSetup() : `
      <section class="live-panel" id="hero-telemetry" aria-label="${tx('Live game stats')}" hidden>
        <div class="live-stat">
          <span class="live-stat-label">${tx('Frame rate')}</span>
          <span class="live-stat-val" id="telemetry-fps">—</span>
        </div>
        <div class="live-stat">
          <span class="live-stat-label">${tx('Frame time')}</span>
          <span class="live-stat-val" id="telemetry-ms">—</span>
        </div>
        <div class="live-stat">
          <span class="live-stat-label">${tx('Session')}</span>
          <span class="live-stat-val" id="telemetry-elapsed">00:00</span>
        </div>
      </section>`}
        <div class="callout" id="shader-result" hidden>
          <p class="callout-text" id="shader-result-text" role="status"></p>
          <button type="button" class="btn sm ghost" data-action="dismiss-shader-result">${tx('Dismiss')}</button>
        </div>
        <div class="shader-drawer" id="shader-drawer" aria-label="${tx('Shader preparation')}" hidden>
          <div class="shader-drawer-top">
            <div class="shader-drawer-title">
              <span class="dot live"></span>
              <span>${tx('Preparing Shaders')}</span>
              <span class="shader-drawer-msg" id="shader-msg">${tx('Starting…')}</span>
            </div>
            <div class="shader-drawer-right">
              <span class="shader-pct" id="shader-pct">…</span>
              <button type="button" class="btn sm" id="shader-cancel" data-action="stop-process">${tx('Cancel')}</button>
            </div>
          </div>
          <div class="progress-track indeterminate" id="shader-track" role="progressbar" aria-label="${tx('Shader preparation progress')}">
            <div class="progress-fill" id="shader-fill"></div>
          </div>
          <p class="callout-text" id="shader-compile-limit" role="status" hidden></p>
          <dl class="shader-counters">
            <div class="shader-counter"><dt id="shader-counter-label">${tx('Processed')}</dt><dd id="shader-c-translated">—</dd></div>
            <div class="shader-counter"><dt>${tx('Cached')}</dt><dd id="shader-c-cached">—</dd></div>
            <div class="shader-counter"><dt>${tx('Pipelines')}</dt><dd id="shader-c-pipelines">—</dd></div>
            <div class="shader-counter"><dt>${tx('Elapsed')}</dt><dd id="shader-c-elapsed">00:00</dd></div>
          </dl>
        </div>

      ${ready ? `<section class="quick-card" aria-label="${tx('Quick graphics settings')}">
        <div class="section-head">
          <h2 class="section-title">${tx('Quick settings')}</h2>
          <button type="button" class="link-btn" data-jump-settings="graphics">
            <span>${tx('All settings')}</span>${icons.arrowRight}
          </button>
        </div>
        <div id="quick-graphics-body">${renderQuickGraphicsInner()}</div>
      </section>` : ''}

      <footer class="facts-bar" id="play-facts">${renderFactsBarInner()}</footer>
    </div>`
}

/* ============================================================================
 * SETTINGS VIEW (Downhill Revived Style: Clean Tabs, Flat Rows, Auto-Save)
 * ============================================================================ */

function renderTitleSettingRow(def: Definition): string {
  const isRes = def.launchOnly && def.key === 'resolution'
  const current = isRes ? config.launch.resolution : displayChoice(def.key)
  const modified = isRes ? isLaunchModified('resolution') : isTitleModified(def.key)
  const dim = getFieldDimState(def.key)
  const id = 'setting-' + def.key
  const desc = dim.disabled && dim.offHint ? dim.offHint
    : def.key === 'upscaler_mode' && isSeriesS() && !nativeAvailable()
      ? 'Series S DLAA requires DLSS and a resolution up to 2560×1440.'
      : friendlyDescriptions[def.key] ?? def.description

  let controlHtml = ''
  let cellClass = 'setting-control-cell'

  if (!isRes && (def.key === 'upscaler_sharpening' || def.key === 'gamma' || def.key === 'first_person_fov')) {
    const sl = formatSliderReadout(def.key, current)
    controlHtml = `
      <div class="slider-control">
        <input type="range" id="${id}" class="slider-input ${sl.isDefault ? 'is-default' : ''}"
          data-slider="${esc(def.key)}" min="${sl.min}" max="${sl.max}" step="1" value="${sl.index}"
          style="--fill:${sl.pct}%" aria-label="${tx(def.label)}" aria-valuetext="${esc(sl.text)}"${dim.disabled ? ' disabled' : ''}>
        <span class="slider-readout ${sl.isDefault ? 'is-default' : ''}" id="slider-readout-${esc(def.key)}">${esc(sl.text)}</span>
      </div>`
  } else if (def.key === 'upscaler_mode') {
    cellClass += ' wide'
    controlHtml = renderUpscalerModeSelectHtml(id, dim.disabled)
  } else if (!isRes && titleSwitchOff[def.key]) {
    controlHtml = renderSwitch('title-switch', def.key, def.label, current === 'on', dim.disabled)
  } else if (!isRes && segmentedTitleControls[def.key]) {
    const segOptions = def.key === 'frame_generation' ? frameGenerationOptions() : segmentedTitleControls[def.key]
    controlHtml = renderSegmentedHtml('setting', def.key, current, segOptions, dim.disabled)
  } else if (!isRes && isBinarySwitchDef(def)) {
    controlHtml = renderSegmentedHtml('setting', def.key, current, automaticSwitchOptions, dim.disabled)
  } else {
    cellClass += ' wide'
    const defaultLabel = isRes
      ? defaultResolutionLabel()
      : def.defaultDetail
        ? t('Auto ({0})', formatChoiceLabel(def.defaultDetail))
        : t('Auto')
    const opts: [string, string][] = [
      ['default', defaultLabel],
      ...def.choices.map(choice => [choice, formatChoiceLabel(choice)] as [string, string]),
    ]
    const attr = isRes ? 'data-option="resolution"' : `data-setting="${esc(def.key)}"`
    controlHtml = `
      <div class="select-wrap">
        <select id="${id}" class="select-native" ${attr}${dim.disabled ? ' disabled' : ''}>
          ${opts.map(([v, l]) => `<option value="${esc(v)}"${current === v ? ' selected' : ''}>${tx(l)}</option>`).join('')}
        </select>
        <span class="select-chevron">${icons.chevron}</span>
      </div>`
  }

  return `
    <div class="setting-row ${modified ? 'is-modified' : ''} ${dim.disabled ? 'is-dimmed' : ''}" data-row-key="${esc(def.key)}">
      <div class="setting-info">
        <div class="setting-label-row">
          ${!isRes && !titleSwitchOff[def.key] && (segmentedTitleControls[def.key] || isBinarySwitchDef(def))
            ? `<span class="setting-label">${tx(def.label)}</span>`
            : `<label class="setting-label" for="${id}">${tx(def.label)}</label>`}
          <span class="mod-dot" title="${esc(t('Modified from default'))}"></span>
        </div>
        ${def.advanced ? '' : '<p class="setting-desc">' + tx(desc) + '</p>'}
      </div>
      <div class="${cellClass}">
        <button type="button" class="btn sm icon-only ghost revert-btn"
          data-revert-kind="${isRes ? 'option' : 'setting'}" data-revert-key="${esc(def.key)}"
          title="${tx('Reset {0}', t(def.label))}" aria-label="${tx('Reset {0}', t(def.label))}"${dim.disabled ? ' disabled' : ''}>${icons.revert}</button>
        ${controlHtml}
      </div>
    </div>`
}

// Some catalogs use "Native" for display resolution. Give controller input
// its own translation key while keeping the English selector compact.
function launchChoiceLabel(label: string): string {
  return label === 'Native input' && getLanguage() === 'en' ? 'Native' : t(label)
}

function renderLaunchFieldRow(field: LaunchFieldMeta): string {
  const id = field.control === 'dll' ? 'path-mfgUnlocker' : 'option-' + field.key
  const val = config.launch[field.key]
  const modified = isLaunchModified(field.key)
  const dim = getFieldDimState(field.key)

  let desc = dim.disabled && dim.offHint ? dim.offHint : field.description
  let extraAction = ''

  if (field.key === 'dsInput' && val === 'native') {
    desc = t('Other controllers pause while a PlayStation controller is connected.')
  }
  if (field.key === 'dsInput' && val === 'sdl') {
    desc = t('SDL requires SDL3.dll. Trigger and light bar settings are saved for Auto or Native. USB haptics remain available.')
    // Runtime checks cover the executable folder only. A custom LARP_SDL_PATH
    // can still work, and a missing license alone does not prevent SDL loading.
    const sdl = runtimesChecked && packages.find(pkg => pkg.id === 'sdl')
    if (sdl && (sdl.missing.includes('SDL3.dll') || sdl.mismatched.includes('SDL3.dll'))) {
      desc += ' ' + t('Check SDL3.dll in Runtimes or in your custom SDL folder.')
    }
  }

  if (field.key === 'useMfgUnlocker' && !dim.disabled) {
    const stack = dlssFgStackState()
    if (stack.checked) {
      if (!stack.streamlineReady || !stack.mfgReady) {
        desc = t('Requires Streamline and the frame generation unlocker.')
        extraAction = `<button type="button" class="btn sm primary" data-action="install-dlss-fg">${icons.download}<span>${tx('Install')}</span></button>`
      }
    }
  }

  if (field.control === 'dll') {
    const strVal = String(val ?? '')
    return `
      <div class="setting-row is-path-row ${modified ? 'is-modified' : ''}" data-row-key="${esc(field.key)}">
        <div class="setting-path-head">
          <div class="setting-info">
            <div class="setting-label-row">
              <label class="setting-label" for="${id}">${tx(field.label)}</label>
              <span class="mod-dot" title="${tx('Modified from default')}"></span>
            </div>
            <p class="setting-desc">${tx(desc)}</p>
          </div>
          <button type="button" class="btn sm icon-only ghost revert-btn"
            data-revert-kind="option" data-revert-key="${esc(field.key)}"
            title="${tx('Clear {0}', t(field.label))}" aria-label="${tx('Clear {0}', t(field.label))}">${icons.revert}</button>
        </div>
        <div class="path-input-group">
          <input class="input" id="${id}" data-path="mfgUnlocker" spellcheck="false"
            value="${esc(strVal)}" placeholder="${tx('Auto · uses built-in mfg/MFGUnlocker.dll')}" title="${esc(strVal)}">
          ${strVal ? `<button type="button" class="btn sm icon-only ghost" data-clear-path="mfgUnlocker" title="${tx('Clear override')}" aria-label="${tx('Clear override')}">${icons.close}</button>` : ''}
          <button type="button" class="btn sm" id="browse-mfgUnlocker" data-pick="mfgUnlocker">${icons.folder}<span>${tx('Browse')}</span></button>
        </div>
      </div>`
  }

  let controlHtml = ''
  let cellClass = 'setting-control-cell'

  if (field.control === 'segmented' && field.choices) {
    controlHtml = renderSegmentedHtml(
      'option',
      field.key,
      String(val),
      field.choices.map(([v, l]) => ({ value: v, label: l })),
      dim.disabled,
    )
  } else if (field.control === 'select' && field.choices) {
    cellClass += ' wide'
    controlHtml = `
      <div class="select-wrap">
        <select id="${id}" class="select-native" data-option="${esc(field.key)}"${dim.disabled ? ' disabled' : ''}>
          ${field.choices.map(([v, l]) => `<option value="${esc(v)}"${String(val) === v ? ' selected' : ''}>${esc(launchChoiceLabel(l))}</option>`).join('')}
        </select>
        <span class="select-chevron">${icons.chevron}</span>
      </div>`
  } else if (field.control === 'toggle') {
    controlHtml = extraAction + renderSwitch('option', field.key, field.label, Boolean(val), dim.disabled)
  } else {
    cellClass += ' num-cell'
    controlHtml = `
      <div class="num-wrap ${field.unit ? 'has-unit' : ''}">
        <input id="${id}" class="input" type="number" data-option="${esc(field.key)}"
          value="${val == null ? '' : esc(val)}"
          ${field.min != null ? `min="${field.min}"` : ''}
          ${field.max != null ? `max="${field.max}"` : ''}
          step="${field.control === 'integer' ? '1' : 'any'}"
          placeholder="${esc(t(field.placeholder ?? ''))}"${dim.disabled ? ' disabled' : ''}>
        ${field.unit ? `<span class="num-unit">${esc(field.unit)}</span>` : ''}
      </div>`
  }

  return `
    <div class="setting-row ${modified ? 'is-modified' : ''} ${dim.disabled ? 'is-dimmed' : ''}" data-row-key="${esc(field.key)}">
      <div class="setting-info">
        <div class="setting-label-row">
          ${field.control === 'segmented'
            ? `<span class="setting-label">${tx(field.label)}</span>`
            : `<label class="setting-label" for="${id}">${tx(field.label)}</label>`}
          <span class="mod-dot" title="${esc(t('Modified from default'))}"></span>
        </div>
        <p class="setting-desc">${esc(t(desc))}</p>
      </div>
      <div class="${cellClass}">
        <button type="button" class="btn sm icon-only ghost revert-btn"
          data-revert-kind="option" data-revert-key="${esc(field.key)}"
          title="${tx('Reset {0}', t(field.label))}" aria-label="${tx('Reset {0}', t(field.label))}"${dim.disabled ? ' disabled' : ''}>${icons.revert}</button>
        ${controlHtml}
      </div>
    </div>`
}

function pathIndicator(key: keyof Paths) {
  const { state, detail } = pathStates[key]
  return {
    dot: 'dot ' + (state === 'ok' ? 'ok' : state === 'optional' ? 'hollow' : 'warn'),
    label: 'path-state-inline ' + (state === 'ok' ? 'ok' : state === 'optional' ? '' : 'warn'),
    invalid: state === 'error' || state === 'missing',
    detail: backendText(detail),
  }
}

function renderPathSettingRow(key: keyof Paths): string {
  const field = pathFields.find(f => f.key === key)!
  const val = key === 'cacheDir' && cacheEdit ? cacheEdit.value : config.paths[key]
  const status = pathIndicator(key)
  const clearBtn =
    field.optional && val
      ? `<button type="button" class="btn sm icon-only ghost" data-clear-path="${field.key}" title="${tx('Clear {0}', t(field.label))}" aria-label="${tx('Clear {0}', t(field.label))}">${icons.close}</button>`
      : ''

  return `
    <div class="setting-row is-path-row" data-path-row="${field.key}">
      <div class="setting-path-head">
        <div class="setting-info">
          <div class="setting-label-row">
            <span class="${status.dot}" id="path-dot-${field.key}"></span>
            <label class="setting-label" for="path-${field.key}">${tx(field.label)}</label>
            <span class="${status.label}" id="path-state-${field.key}">${esc(status.detail)}</span>
          </div>
          <p class="setting-desc">${tx(field.help)}</p>
        </div>
      </div>
      <div class="path-input-group">
        <input class="input" id="path-${field.key}" data-path="${field.key}" spellcheck="false"
          aria-describedby="path-state-${field.key}" aria-invalid="${status.invalid}"
          value="${esc(val)}" placeholder="${tx(field.help)}" title="${esc(val)}">
        ${clearBtn}
        ${field.key === 'cacheDir' ? `<button type="button" class="btn sm" id="open-cache" data-action="open-cache">${tx('Open shader cache')}</button>` : ''}
        <button type="button" class="btn sm" id="browse-${field.key}" data-pick="${field.key}">${icons.folder}<span>${tx('Browse')}</span></button>
      </div>
    </div>`
}

function renderFieldByKey(key: string): string {
  const def = definitions.get(key)
  if (def) return renderTitleSettingRow(def)
  const lf = launchFields.find(f => f.key === key)
  if (lf) return renderLaunchFieldRow(lf)
  return ''
}

function renderUpscalingCallout(): string {
  const nvidia = isNvidiaGpu()
  const stack = dlssFgStackState()

  if (!nvidia) {
    return `
      <div class="callout" role="note">
        <div class="callout-body">
          <span class="callout-icon">${icons.info}</span>
          <p class="callout-text">
            ${vendor(hardware) === 'amd' ? tx('Use FSR on Radeon. DLSS requires an NVIDIA RTX card.') : tx('Try FSR Quality with 2× frame generation on AMD or Intel.')}
          </p>
        </div>
        <div class="callout-actions">
          <button type="button" class="btn sm primary" data-action="apply-best-preset">${tx('Apply FSR 2× Setup')}</button>
        </div>
      </div>`
  }

  const needsInstall = stack.checked && (!stack.streamlineReady || !stack.mfgReady)
  return `
    <div class="callout" role="note">
      <div class="callout-body">
        <span class="callout-icon">${icons.spark}</span>
        <p class="callout-text">
          ${t('Use DLSS frame generation for smoother motion on RTX cards.')}
        </p>
      </div>
      <div class="callout-actions">
        ${
          needsInstall
            ? `<button type="button" class="btn sm primary" data-action="install-dlss-fg">${icons.download}<span>${tx('Install DLSS FG + MFG')}</span></button>`
            : ''
        }
        <button type="button" class="btn sm ${needsInstall ? '' : 'primary'}" data-action="apply-best-preset">${tx('Apply RTX preset')}</button>
      </div>
    </div>`
}

function renderDlssRuntimeCallouts(): string {
  if (!runtimesChecked) return ''
  const dlssAvailable = !getFieldDimState('dlssInt8').disabled
  const fg = settingValue('frame_generation')
  const fgActive = fg !== 'default' && fg !== 'off'
  const wantsXess = settingValue('upscaler') === 'xess' || (fgActive && settingValue('frame_generator') === 'xess')
  const features = [
    { enabled: wantsXess, id: 'xess', label: 'Intel XeSS 3.0.2' },
    { enabled: dlssAvailable && settingValue('ray_reconstruction') === 'on', id: 'dlss-rr', label: t('DLSS Ray Reconstruction') },
    { enabled: dlssAvailable && config.launch.dlssInt8 !== 'off', id: 'dlss-int8', label: t('DLSS INT8 Accelerator') },
  ]
  const unavailable = !config.paths.larpExe
  const disabled = unavailable || runtimeBusy || isBusyProcess() || updateInstalling
  return features
    .filter(({ enabled, id }) => enabled && packages.some(pkg => pkg.id === id && pkg.status === 'Missing'))
    .map(({ id, label }) => `
      <div class="callout" role="note">
        <div class="callout-body">
          <span class="callout-icon">${icons.info}</span>
          <p class="callout-text">${tx('Install {0} to use this option.', label)}</p>
        </div>
        <div class="callout-actions">
          <button type="button" class="btn sm primary" data-runtime="${esc(id)}" data-unavailable="${unavailable}"${disabled ? ' disabled' : ''}>
            ${icons.download}<span>${tx('Install {0}', label)}</span>
          </button>
        </div>
      </div>`)
    .join('')
}

function formatKeyLabel(token: string): string {
  const map: Record<string, string> = {
    Mouse1: t('LMB'),
    Mouse2: t('RMB'),
    Mouse3: t('MMB'),
    Mouse4: t('MB4'),
    Mouse5: t('MB5'),
    WheelUp: t('Wheel ↑'),
    WheelDown: t('Wheel ↓'),
    CapsLock: 'Caps',
    Backspace: 'Bksp',
    Left: '←',
    Up: '↑',
    Right: '→',
    Down: '↓',
  }
  if (map[token]) return map[token]
  if (/^0x[0-9a-f]{2}$/i.test(token)) {
    const code = Number.parseInt(token.slice(2), 16)
    if (code >= 0x70 && code <= 0x7b) return `F${code - 0x6f}`
    if (code >= 0x60 && code <= 0x69) return `Num${code - 0x60}`
    const vkNames: Record<number, string> = {
      0x14: 'Caps',
      0x21: 'PgUp',
      0x22: 'PgDn',
      0x23: 'End',
      0x24: 'Home',
      0x2d: 'Ins',
      0x2e: 'Del',
      0xa0: 'LShift',
      0xa1: 'RShift',
      0xa2: 'LCtrl',
      0xa3: 'RCtrl',
      0xa4: 'LAlt',
      0xa5: 'RAlt',
      0xba: ';',
      0xbb: '=',
      0xbc: ',',
      0xbd: '-',
      0xbe: '.',
      0xbf: '/',
      0xc0: '`',
      0xdb: '[',
      0xdc: '\\',
      0xdd: ']',
      0xde: "'",
    }
    if (vkNames[code]) return vkNames[code]
  }
  return token
}

function domKeyToToken(event: KeyboardEvent): string | null {
  const { code, key } = event
  // Numpad and top-row digits have distinct Windows virtual keys. For
  // letters prefer the keyboard layout, with a fallback for non-Latin input.
  if (/^Numpad[0-9]$/.test(code)) return 'Num' + code.slice(6)
  if (/^Digit[0-9]$/.test(code)) return code.slice(5)
  if (/^[a-z0-9]$/i.test(key)) return key.toUpperCase()
  if (/^Key[A-Z]$/.test(code)) return code.slice(3)
  const named: Record<string, string> = {
    Backspace: 'Backspace',
    Tab: 'Tab',
    Enter: 'Enter',
    NumpadEnter: 'Enter',
    ShiftLeft: 'Shift',
    ShiftRight: 'Shift',
    ControlLeft: 'Ctrl',
    ControlRight: 'Ctrl',
    AltLeft: 'Alt',
    AltRight: 'Alt',
    CapsLock: 'CapsLock',
    Space: 'Space',
    ArrowLeft: 'Left',
    ArrowUp: 'Up',
    ArrowRight: 'Right',
    ArrowDown: 'Down',
  }
  if (named[code]) return named[code]
  if (/^F([1-9]|1[0-2])$/.test(code)) {
    return code
  }
  const extraVk: Record<string, number> = {
    CapsLock: 0x14,
    PageUp: 0x21,
    PageDown: 0x22,
    End: 0x23,
    Home: 0x24,
    Insert: 0x2d,
    Delete: 0x2e,
    Semicolon: 0xba,
    Equal: 0xbb,
    Comma: 0xbc,
    Minus: 0xbd,
    Period: 0xbe,
    Slash: 0xbf,
    Backquote: 0xc0,
    BracketLeft: 0xdb,
    Backslash: 0xdc,
    BracketRight: 0xdd,
    Quote: 0xde,
  }
  if (extraVk[code] != null) {
    return '0x' + extraVk[code].toString(16).toUpperCase().padStart(2, '0')
  }
  return null
}

function mouseButtonToToken(button: number): string | null {
  switch (button) {
    case 0:
      return 'Mouse1'
    case 2:
      return 'Mouse2'
    case 1:
      return 'Mouse3'
    case 3:
      return 'Mouse4'
    case 4:
      return 'Mouse5'
    default:
      return null
  }
}

function bindingPaths() {
  const { bindings, gameDir, dataDir } = config.paths
  return { bindingsPath: bindings, gameDir, dataDir }
}

function applyBindings(payload: BindingsPayload): void {
  bindingsState = payload.bindings ?? undefined
  bindingsSource = payload.source
  bindingsError = payload.error ?? undefined
}

async function refreshBindings(notify = false): Promise<void> {
  if (bindingsSaveTimer !== undefined) void persistBindings()
  const pending = bindingsRevision
  await bindingsQueue
  if (pending !== bindingsRevision) return
  const revision = ++bindingsRevision
  bindingsLoading = true
  bindingsError = undefined
  try {
    const payload = await invoke<BindingsPayload>('load_bindings', bindingPaths())
    if (revision !== bindingsRevision) return
    applyBindings(payload)
    if (notify) {
      if (payload.error) setNotice(payload.error, true)
      else setNotice(t('Reloaded bindings.ini from disk.'))
    }
  } catch (error) {
    if (revision !== bindingsRevision) return
    bindingsState = undefined
    bindingsSource = undefined
    bindingsError = error instanceof Error ? error.message : String(error)
    if (notify) setNotice(error, true)
  } finally {
    if (revision === bindingsRevision) {
      bindingsLoading = false
      if (tab === 'Settings' && settingsTab === 'keybinds') drawSettingsTabContent()
    }
  }
}

// Both saves and resets replace the whole file. Serialize immutable snapshots
// and ignore stale responses so older edits cannot win on disk or on screen.
function persistBindings(label = t('Saved'), reset = false): Promise<void> {
  window.clearTimeout(bindingsSaveTimer)
  bindingsSaveTimer = undefined
  if (!bindingsSource || (!bindingsState && !reset)) return bindingsQueue
  // Queued edits from the same load share the last successfully written
  // revision. A reload starts a new chain and cannot retarget an older edit.
  const expected = bindingsSource
  const revision = ++bindingsRevision
  const paths = bindingPaths()
  const snapshot = reset ? undefined : structuredClone(bindingsState)
  bindingsLoading = reset
  if (reset) {
    // A second edit must start with the restored defaults, never the old map.
    bindingsState = undefined
    drawSettingsTabContent()
  }
  savingCount++
  updateSyncPill()
  bindingsQueue = bindingsQueue.then(async () => {
    const payload = reset
      ? await invoke<BindingsPayload>('reset_bindings', { ...paths, expected })
      : await invoke<BindingsPayload>('save_bindings', { ...paths, expected, bindings: snapshot })
    Object.assign(expected, payload.source)
    if (revision !== bindingsRevision) return
    applyBindings(payload)
    // A first save may have fallen back to the data folder. Update the label
    // without redrawing the active controls while the player is editing.
    const path = el('kb-toolbar-path')
    if (path) path.title = path.textContent = payload.source.path
    if (config.paths.bindings !== payload.source.path) {
      config.paths.bindings = payload.source.path
      await saveConfig()
    }
    if (revision === bindingsRevision) flashSaved(label)
  }).catch(error => {
    if (revision !== bindingsRevision) return
    if (error === 'bindings-changed') {
      bindingsState = undefined
      bindingsSource = undefined
      capturingBind = null
      bindingsError = t('Bindings changed on disk. Your edit was not saved. Reload and try again.')
      reportSaveFailure(bindingsError)
      if (!reset && tab === 'Settings' && settingsTab === 'keybinds') drawSettingsTabContent()
      return
    }
    bindingsError = error instanceof Error ? error.message : String(error)
    reportSaveFailure(error)
  }).finally(() => {
    savingCount = Math.max(0, savingCount - 1)
    updateSyncPill()
    if (reset && revision === bindingsRevision) {
      bindingsLoading = false
      if (tab === 'Settings' && settingsTab === 'keybinds') drawSettingsTabContent()
    }
  })
  return bindingsQueue
}

function scheduleBindingsSave(label = t('Saved'), delay = 180): void {
  bindingsRevision++
  bindingsLoading = false
  window.clearTimeout(bindingsSaveTimer)
  bindingsSaveTimer = window.setTimeout(() => {
    void persistBindings(label)
  }, delay)
}

// A binding save can enqueue a config save when it creates bindings.ini.
// Include edits made while waiting, and stop launch/update if a write fails.
async function flushPendingWrites(): Promise<void> {
  const previousFailure = lastSaveFailure
  while (true) {
    if (colorSaveTimer !== undefined) {
      window.clearTimeout(colorSaveTimer)
      colorSaveTimer = undefined
      void saveConfig().catch(() => undefined)
    }
    if (bindingsSaveTimer !== undefined) void persistBindings()
    void flushSettingWrites()
    const pending = [configQueue, settingsQueue, bindingsQueue]
    await Promise.all(pending)
    if (pending[0] === configQueue && pending[1] === settingsQueue && pending[2] === bindingsQueue &&
        colorSaveTimer === undefined && bindingsSaveTimer === undefined && settingFlushTimer === undefined) break
  }
  if (lastSaveFailure && lastSaveFailure !== previousFailure) throw lastSaveFailure.error
}

function commitCapturedKey(token: string): void {
  if (!capturingBind || !bindingsState) return
  const { action, index } = capturingBind
  capturingBind = null
  const current = [...(bindingsState.keys[action] ?? [])]
  const existingIdx = current.findIndex(k => k.toLowerCase() === token.toLowerCase())
  // Replacing a slot with a key that already belongs to the same action
  // removes only the old slot. Never overwrite an unrelated third key.
  if (index === null) {
    if (existingIdx === -1) current.push(token)
  } else if (existingIdx !== -1 && existingIdx !== index) {
    current.splice(index, 1)
  } else {
    current[index] = token
  }
  bindingsState.keys[action] = current
  drawSettingsTabContent()
  const selected = current.findIndex(k => k.toLowerCase() === token.toLowerCase())
  el(`bind-${action}-${selected}`)?.focus({ preventScroll: true })
  void persistBindings(t('Keybind saved'))
}

function renderAppearanceSection(): string {
  const active = detectActivePreset(config.theme)
  const custom = hasCustomTokenOverrides(config.theme)
  const preset = getPreset(active)
  const resolved = resolveEffectiveTokens(config.theme)
  const chips = PALETTE_PRESETS.map(p => {
    const pressed = p.id === active && !custom
    return `<button type="button" class="theme-chip" data-preset="${p.id}" aria-pressed="${pressed}" title="${tx(p.tagline)}">
      <span class="theme-chip-dots" aria-hidden="true">
        <span style="background:${p.tokens.bg}"></span>
        <span style="background:${p.tokens.surface}"></span>
        <span style="background:${p.tokens.accent}"></span>
      </span>
      <span>${tx(p.name)}</span>
    </button>`
  }).join('')

  const currentLang = config.language
  const langSelectHtml = `
    <div class="select-wrap">
      <select id="launcher-language" class="select-native" data-launcher-language="1">
        ${LAUNCHER_LANGUAGES.map(([code, label]) => `<option value="${esc(code)}"${currentLang === code ? ' selected' : ''}>${esc(code === 'auto' ? t(label) : label)}</option>`).join('')}
      </select>
      <span class="select-chevron">${icons.chevron}</span>
    </div>`

  return `
    <div class="adv-section">
      <h3 class="adv-section-title">${esc(t('Appearance & Language'))}</h3>
      <div class="flat-rows">
        <div class="setting-row">
          <div class="setting-info">
            <div class="setting-label-row">
              <label class="setting-label" for="launcher-language">${esc(t('Launcher Language'))}</label>
            </div>
            <p class="setting-desc">${esc(t('System Default follows Windows.'))}</p>
          </div>
          <div class="setting-control-cell wide">${langSelectHtml}</div>
        </div>
        <div class="setting-row">
          <div class="setting-info">
            <div class="setting-label-row">
              <span class="setting-label">${esc(t('Interface size'))}</span>
            </div>
            <p class="setting-desc">${esc(t('Auto scales text and controls to fit the window.'))}</p>
          </div>
          <div class="setting-control-cell">${renderUiScaleControl()}</div>
        </div>
        <div class="setting-row">
          <div class="setting-info">
            <div class="setting-label-row">
              <span class="setting-label">${esc(t('Color Theme'))}</span>
            </div>
            <p class="setting-desc">${esc(t('Changes colors in the launcher and game overlays.'))}</p>
          </div>
          <div class="setting-control-cell">
            <div class="theme-presets-inline" role="group" aria-label="${tx('Color Theme')}">${chips}</div>
          </div>
        </div>
        <div class="setting-row">
          <div class="setting-info">
            <div class="setting-label-row">
              <span class="setting-label">${esc(t('Palette Studio'))}</span>
            </div>
            <p class="setting-desc">${esc(t('Customize individual colors.'))}</p>
          </div>
          <div class="setting-control-cell">
            <button type="button" class="palette-trigger" id="palette-trigger"
              data-action="open-palette" aria-haspopup="dialog" aria-expanded="${paletteOpen}" aria-controls="palette-drawer">
              <span class="swatch-trio" id="palette-trigger-swatches" aria-hidden="true">
                ${[resolved.bg, resolved.surface, resolved.accent].map(c => `<span class="swatch-dot" style="background:${c}"></span>`).join('')}
              </span>
              <span id="palette-trigger-name">${esc(custom ? t('{0} (Custom)', t(preset.name)) : t(preset.name))}</span>
            </button>
          </div>
        </div>
      </div>
    </div>`
}

function renderBindingSwitch(key: keyof Bindings, label: string, description: string): string {
  return `
    <div class="setting-row">
      <div class="setting-info">
        <div class="setting-label-row"><label class="setting-label" for="kb-bool-${key}">${tx(label)}</label></div>
        <p class="setting-desc">${tx(description)}</p>
      </div>
      <div class="setting-control-cell">${renderSwitch('kb-bool', key, label, Boolean(bindingsState?.[key]))}</div>
    </div>`
}

function renderKeybindsTab(): string {
  if (bindingsLoading && !bindingsState) {
    return `<div class="empty-state">${tx('Loading bindings.ini…')}</div>`
  }
  if (!bindingsState) {
    return `<div class="empty-state">${esc(bindingsError ? backendText(bindingsError) : t('Could not load bindings.ini.'))}
      <div style="margin-top:10px"><button type="button" class="btn sm" data-action="reload-bindings">${icons.refresh}<span>${tx('Retry')}</span></button></div>
    </div>`
  }
  const b = bindingsState
  const aimSliderPct = Math.max(0, Math.min(100, ((b.aimSensitivity - 0.0001) / (0.01 - 0.0001)) * 100))
  const stickSliderPct = Math.max(0, Math.min(100, ((b.sensitivity - 0.01) / (0.5 - 0.01)) * 100))

  const groupsHtml = keybindGroups
    .map(group => {
      const rowsHtml = group.actions
        .map(action => {
          const bound = b.keys[action.key] ?? []
          const single = boot.singleKeyActions.includes(action.key)
          const isCapturingHere = capturingBind?.action === action.key
          const pillsHtml = bound
            .map((token, idx) => {
              if (isCapturingHere && capturingBind?.index === idx) {
                return `<span class="kb-capture-box">
                  <span class="kb-capture-prompt" role="status">${tx('Press key / mouse…')}</span>
                  <button type="button" class="btn sm ghost" data-kb-bind-esc="1" title="${tx('Bind Escape key')}">Esc</button>
                  <button type="button" class="btn sm ghost" id="bind-${esc(action.key)}-${capturingBind?.index ?? 'add'}" data-kb-cancel="1">${tx('Cancel')}</button>
                </span>`
              }
              return `<span class="kb-pill">
                <button type="button" class="kb-pill-key" id="bind-${esc(action.key)}-${idx}" data-kb-capture="${esc(action.key)}" data-kb-index="${idx}" title="${tx('Click to rebind ({0})', token)}">${esc(formatKeyLabel(token))}</button>
                <button type="button" class="kb-pill-remove" data-kb-remove="${esc(action.key)}" data-kb-index="${idx}" aria-label="${tx('Remove {0} from {1}', token, t(action.label))}">${icons.close}</button>
              </span>`
            })
            .join('')

          const addCaptureHtml =
            isCapturingHere && capturingBind?.index === null
              ? `<span class="kb-capture-box">
                  <span class="kb-capture-prompt" role="status">${tx('Press key / mouse…')}</span>
                  <button type="button" class="btn sm ghost" data-kb-bind-esc="1" title="${tx('Bind Escape key')}">Esc</button>
                  <button type="button" class="btn sm ghost" id="bind-${esc(action.key)}-${capturingBind?.index ?? 'add'}" data-kb-cancel="1">${tx('Cancel')}</button>
                </span>`
              : `<button type="button" class="kb-add-btn" id="bind-${esc(action.key)}-add" data-kb-capture="${esc(action.key)}">${bound.length ? t('+ Add') : t('+ Bind')}</button>`

          return `
            <div class="setting-row">
              <div class="setting-info">
                <div class="setting-label-row">
                  <span class="setting-label">${tx(action.label)}</span>
                  <span class="kb-pad-tag">${tx(action.pad)}</span>
                </div>
                <p class="setting-desc">${tx(action.description)}</p>
              </div>
              <div class="setting-control-cell">
                <div class="kb-pills" role="group" aria-label="${tx(action.label)}">${pillsHtml}${single && bound.length ? '' : addCaptureHtml}</div>
                ${single && bound.length > 1 ? `<strong role="alert">${tx('Keep only one key for this action.')}</strong>` : ''}
              </div>
            </div>`
        })
        .join('')

      if (group.collapsible) {
        return `
          <details class="card adv-disclosure" id="kb-look-disclosure"${lookKeysOpen ? ' open' : ''}>
            <summary>
              <span class="card-head-left">
                <span class="card-title">${tx(group.title)}</span>
                <span class="card-subtitle">${tx('Hold Alt + mouse or use I/J/K/L for 360° minigames (hotwiring, lockpicking, fishing)')}</span>
              </span>
              <span class="chevron">${icons.chevron}</span>
            </summary>
            <div class="flat-rows inset">${rowsHtml}</div>
          </details>`
      }

      return `
        <div class="adv-section">
          <h3 class="adv-section-title">${tx(group.title)}</h3>
          <div class="flat-rows">${rowsHtml}</div>
        </div>`
    })
    .join('')

  return `
    <div class="kb-toolbar">
      <div class="kb-toolbar-meta">
        <span id="kb-toolbar-path" class="kb-toolbar-path" title="${esc(bindingsSource?.path ?? '')}">${esc(bindingsSource?.path || 'bindings.ini')}${bindingsSource?.digest ? '' : tx(' (will be created on edit)')}</span>
        <span class="kb-toolbar-hint">${tx('Click any binding to rebind with keyboard, mouse buttons (LMB–MB5), or scroll wheel. Esc cancels capture.')}</span>
      </div>
      <button type="button" class="btn sm ghost" data-action="reload-bindings" title="${tx('Reload bindings.ini from disk')}">
        ${icons.refresh}<span>${tx('Reload')}</span>
      </button>
    </div>

    <div class="adv-section">
      <h3 class="adv-section-title">${tx('DualSense Controller')}</h3>
      <div class="flat-rows">${dualsenseFields.map(renderFieldByKey).join('')}</div>
    </div>

    <div class="adv-section">
      <h3 class="adv-section-title">${tx('Mouse, Aim & Sprint')}</h3>
      <div class="flat-rows">
        ${renderBindingSwitch('nativeAim', 'Native 1:1 Mouse Aim',
          'Hooks the game camera for raw 1:1 mouse input without stick acceleration.')}

        <div class="setting-row">
          <div class="setting-info">
            <div class="setting-label-row"><label class="setting-label" id="kb-label-aimSensitivity" for="kb-range-aimSensitivity">${tx('1:1 Aim Sensitivity')}</label></div>
            <p class="setting-desc">${tx('Radians per mouse count when Native 1:1 Aim is enabled (default 0.0015).')}</p>
          </div>
          <div class="setting-control-cell">
            <div class="kb-sens-control">
              <input type="range" class="slider-input" id="kb-range-aimSensitivity" data-kb-range="aimSensitivity" min="0.0001" max="0.01" step="0.0001"
                value="${Math.min(0.01, Math.max(0.0001, b.aimSensitivity))}" style="--fill:${aimSliderPct}%">
              <input type="number" class="input num" id="kb-num-aimSensitivity" aria-labelledby="kb-label-aimSensitivity" data-kb-num="aimSensitivity" min="0.00005" max="0.05" step="0.0001"
                value="${b.aimSensitivity}">
            </div>
          </div>
        </div>

        <div class="setting-row">
          <div class="setting-info">
            <div class="setting-label-row"><label class="setting-label" id="kb-label-sensitivity" for="kb-range-sensitivity">${tx('Stick Look Sensitivity')}</label></div>
            <p class="setting-desc">${tx('Fallback right-stick deflection per pixel when Native Aim is off or in weapon wheel (default 0.135).')}</p>
          </div>
          <div class="setting-control-cell">
            <div class="kb-sens-control">
              <input type="range" class="slider-input" id="kb-range-sensitivity" data-kb-range="sensitivity" min="0.01" max="0.5" step="0.005"
                value="${Math.min(0.5, Math.max(0.01, b.sensitivity))}" style="--fill:${stickSliderPct}%">
              <input type="number" class="input num" id="kb-num-sensitivity" aria-labelledby="kb-label-sensitivity" data-kb-num="sensitivity" min="0.005" max="5" step="0.005"
                value="${b.sensitivity}">
            </div>
          </div>
        </div>

        ${renderBindingSwitch('invertY', 'Invert Y-Axis',
          'Swaps vertical up and down look direction for 1:1 mouse aim.')}

        ${renderBindingSwitch('menuMouse', 'Menu & Map Mouse Cursor',
          'Enables hover selection, left/right click, wheel scroll, and map dragging with the mouse.')}

        <div class="setting-row">
          <div class="setting-info">
            <div class="setting-label-row"><span class="setting-label">${tx('On-Screen Button Prompts')}</span></div>
            <p class="setting-desc">${tx('Shows PC keyboard key caps matching your bindings.ini, PlayStation symbols, or Xbox icons (applies on next launch).')}</p>
          </div>
          <div class="setting-control-cell">
            ${renderChoices('kb-prompts', 'prompts', 'On-Screen Button Prompts', b.prompts, promptStyleOptions)}
          </div>
        </div>

        ${renderBindingSwitch('nativeActions', 'Native PC Actions',
          'Use the game’s keyboard controls for driving and other actions.')}

        ${renderBindingSwitch(autoPadLayoutControl.key, autoPadLayoutControl.label, autoPadLayoutControl.description)}

        ${renderBindingSwitch('wheelWeaponSwitch', 'Scroll-Wheel Weapon Switch',
          'Scroll wheel cycles weapons on foot and items inside the Weapon Wheel (Map zoom and Menus unaffected).')}

        ${renderBindingSwitch('keyboardDriving', 'Per-Seat Keyboard Driving & Aircraft',
          'W/S gas and brake, Space for handbrake, boat jump or cinematic Auto Drive. In flight, W/S control throttle, Shift/Ctrl pitch, Q/E yaw and G landing gear. F5 toggles keyboard driving.')}

        <div class="setting-row">
          <div class="setting-info">
            <div class="setting-label-row"><span class="setting-label">${tx('Vehicle Camera Auto-Center')}</span></div>
            <p class="setting-desc">${tx('Auto holds the camera free for 1.5s after mouse motion (GTA V PC feel). F8 cycles live in-game.')}</p>
          </div>
          <div class="setting-control-cell">
            ${renderChoices('kb-autocenter', 'vehicleAutoCenter', 'Vehicle Camera Auto-Center', b.vehicleAutoCenter, autoCenterOptions)}
          </div>
        </div>

        <div class="setting-row">
          <div class="setting-info">
            <div class="setting-label-row"><span class="setting-label">${tx('Sprint Mode')}</span></div>
            <p class="setting-desc">${tx('Only used with an extra sprint key.')}</p>
          </div>
          <div class="setting-control-cell">
            ${renderChoices('kb-sprint', 'sprintMode', 'Sprint Mode', b.sprintMode, sprintModeOptions)}
          </div>
        </div>
      </div>
    </div>

    ${groupsHtml}`
}

// Keep the same keyboard target through synchronous UI redraws. A reset button
// disappears when the value returns to its default, so focus its control instead.
function replaceContent(host: HTMLElement, html: string): void {
  const active = document.activeElement
  const previous = active instanceof HTMLElement && host.contains(active) ? active : null
  const rowKey = previous?.dataset.revertKey ?? previous?.dataset.clearPath
  host.innerHTML = html
  if (!previous) return
  const next = rowKey
    ? el('path-' + rowKey) ?? host.querySelector<HTMLElement>(`[data-row-key="${CSS.escape(rowKey)}"] :is(input, select, [role="radio"][tabindex="0"])`)
    : previous.id ? el(previous.id) : null
  next?.focus({ preventScroll: true })
}

function drawSettingsTabContent(): void {
  const host = el('settings-content')
  if (!host) return

  // Update underline tabs active state
  for (const btn of document.querySelectorAll<HTMLButtonElement>('[data-settings-tab]')) {
    const active = btn.dataset.settingsTab === settingsTab
    btn.setAttribute('aria-selected', String(active))
    btn.tabIndex = active ? 0 : -1
    if (active) host.setAttribute('aria-labelledby', btn.id)
  }

  // Update Reset Tab button label/visibility
  const resetBtn = el<HTMLButtonElement>('reset-tab-btn')
  if (resetBtn) {
    resetBtn.hidden = settingsTab === 'game'
    resetBtn.disabled = settingsTab === 'keybinds' && (!bindingsSource || bindingsLoading)
  }

  if (settingsTab === 'graphics') {
    replaceContent(host, `
      <div class="flat-rows">${graphicsTabFields.map(renderFieldByKey).join('')}</div>
      <div class="adv-section">
        <h3 class="adv-section-title">${esc(t('Post-Processing & Screen Effects'))}</h3>
        <div class="flat-rows">${postfxFields.map(renderFieldByKey).join('')}</div>
      </div>
      <div class="adv-section">
        <h3 class="adv-section-title">${esc(t('World & Performance'))}</h3>
        <div class="flat-rows">${worldFields.map(renderFieldByKey).join('')}</div>
      </div>`)
    return
  }

  if (settingsTab === 'upscaling') {
    replaceContent(host, `
      ${renderUpscalingCallout()}
      ${renderDlssRuntimeCallouts()}
      <div class="flat-rows">${upscalingTabFields.map(renderFieldByKey).join('')}</div>`)
    return
  }

  if (settingsTab === 'keybinds') {
    if (!bindingsState && !bindingsLoading && !bindingsError) {
      void refreshBindings()
    }
    replaceContent(host, renderKeybindsTab())
    return
  }

  if (settingsTab === 'game') {
    replaceContent(host, `
      ${renderAppearanceSection()}
      <div class="flat-rows">
        <div class="setting-row">
          <div class="setting-info">
            <span class="setting-label">${tx('VODKA version')}</span>
            <p class="setting-desc"><bdi dir="ltr">v${esc(boot.appVersion)}</bdi></p>
          </div>
          <div class="setting-control-cell">
            <button type="button" class="btn sm" data-action="previous-versions">
              ${icons.revert}<span>${tx('Previous versions')}</span>
            </button>
          </div>
        </div>
        ${gameTabLaunchFields.map(renderFieldByKey).join('')}
      </div>
      <div class="adv-section">
        <h3 class="adv-section-title">${esc(t('Paths & Driver Profile'))}</h3>
        <div class="flat-rows">
          ${gameTabPathKeys.map(renderPathSettingRow).join('')}
          <div class="setting-row">
            <div class="setting-info">
              <span class="setting-label">${tx('Coming from LarpCity?')}</span>
              <p class="setting-desc">${tx('Bring your story saves over. Your current VODKA saves are backed up first, never deleted.')}</p>
            </div>
            <div class="setting-control-cell">
              <button type="button" class="btn sm" data-action="show-saves">
                ${icons.folder}<span>${tx('Import saves')}</span>
              </button>
            </div>
          </div>
          ${isNvidiaGpu() ? `<div class="setting-row">
            <div class="setting-info">
              <div class="setting-label-row">
                <span class="setting-label">${tx('NVIDIA Driver Shader Profile')}</span>
              </div>
              <p class="setting-desc">${tx('Changes NVIDIA driver settings. May ask for administrator approval.')}</p>
            </div>
            <div class="setting-control-cell">
              <button type="button" class="btn sm" data-process="profile">${icons.spark}<span>${tx('Apply NV Profile')}</span></button>
            </div>
          </div>` : ''}
        </div>
      </div>`)
    updateChrome()
    return
  }

  // Advanced tab: search bar + Engine Tuning + Overrides + Untested 65 engine fields
  const words = search.toLowerCase().trim().split(/\s+/).filter(Boolean)
  const matches = (...parts: string[]): boolean => {
    if (!words.length) return true
    const hay = parts.map(part => `${part} ${t(part)}`).join(' ').toLowerCase()
    return words.every(w => hay.includes(w))
  }

  const filterKeys = (keys: string[], groupLabel: string, searchAliases: string): string =>
    keys
      .map(key => {
        const def = definitions.get(key)
        if (def && matches(groupLabel, searchAliases, key, def.label, def.description, friendlyDescriptions[key] ?? '', ...(segmentedTitleControls[key] ?? []).map(item => item.label), ...def.choices, ...def.choices.map(formatChoiceLabel))) {
          return renderTitleSettingRow(def)
        }
        const lf = launchFields.find(f => f.key === key)
        const choices = lf?.choices?.map(c => c[1]) ?? []
        if (lf && matches(groupLabel, searchAliases, key, lf.label, lf.description, ...choices)) {
          return renderLaunchFieldRow(lf)
        }
        return ''
      })
      .join('')

  const engineHtml = filterKeys(advancedEngineFields, 'Engine & Performance Tuning', 'engine performance tuning')
  const overridesHtml =
    filterKeys(advancedOverrideFields, 'Overrides & Entitlements', 'overrides entitlements mfg unlocker') +
    (matches('shader replacements folder override', 'shaderReplace', t('Shader Replacements Folder')) ? renderPathSettingRow('shaderReplace') : '')

  const advancedDefs = [...definitions.values()].filter(def => def.advanced)
  let untestedCount = 0
  const untestedGroupsHtml = advancedGroups
    .map(group => {
      const defs = advancedDefs.filter(
        def =>
          advancedGroup(def) === group &&
          matches('Untested Title Graphics', 'untested engine graphics', group, def.key, def.label, def.description, ...def.choices, ...def.choices.map(formatChoiceLabel)),
      )
      if (!defs.length) return ''
      untestedCount += defs.length
      return `<div class="adv-group-title">${tx(group)} · ${defs.length}</div>
        <div class="flat-rows inset">${defs.map(renderTitleSettingRow).join('')}</div>`
    })
    .join('')

  let sections = ''
  if (engineHtml) {
    sections += `
      <div class="adv-section">
        <h3 class="adv-section-title">${tx('DLSS and performance')}</h3>
        <div class="flat-rows">${engineHtml}</div>
      </div>`
  }
  if (overridesHtml) {
    sections += `
      <div class="adv-section">
        <h3 class="adv-section-title">${tx('Overrides & Entitlements')}</h3>
        <div class="flat-rows">${overridesHtml}</div>
      </div>`
  }
  if (untestedGroupsHtml) {
    const isOpen = words.length > 0 || untestedOpen
    sections += `
      <details class="card adv-disclosure" id="advanced-disclosure"${isOpen ? ' open' : ''}>
        <summary>
          <span class="card-head-left">
            <span class="card-title">${tx('Experimental graphics')}</span>
            <span class="card-subtitle">${tx('{0} raw engine settings · host effect untested', untestedCount)}</span>
          </span>
          <span class="chevron">${icons.chevron}</span>
        </summary>
        ${untestedGroupsHtml}
      </details>`
  }

  // Filtering must not replace the active input (including during IME composition).
  const results = sections || `<div class="empty-state">${tx('No advanced settings match “{0}”.', search.trim())}</div>`
  const existing = el('advanced-results')
  if (existing) {
    replaceContent(existing, results)
    const clear = el('search-clear')
    if (clear) clear.hidden = !search
    return
  }
  host.innerHTML = `
    <div class="adv-search-row">
      <div class="search-wrap">
        <span class="search-icon">${icons.search}</span>
        <input type="text" class="input" id="setting-search" value="${esc(search)}"
          placeholder="${tx('Filter advanced & engine settings…')}" autocomplete="off" spellcheck="false" aria-label="${tx('Filter advanced settings')}">
        <button type="button" class="search-clear" id="search-clear" data-action="clear-search" aria-label="${tx('Clear search')}"${search ? '' : ' hidden'}>${icons.close}</button>
      </div>
      <button type="button" class="btn sm ghost" data-action="reload-settings" title="${tx('Reload settings.ini from disk')}">
        ${icons.refresh}<span>${tx('Reload INI')}</span>
      </button>
    </div>
    <div id="advanced-results" class="settings-content">${results}</div>`
}

function renderSettings(): string {
  return `
    <div class="settings-shell">
      <div class="tabs-row">
        <div class="underline-tabs" role="tablist" aria-label="${tx('Settings categories')}">
          ${settingsTabs
            .map(
              item => `<button type="button" class="underline-tab" role="tab" id="category-${item.id}" aria-controls="settings-content" data-settings-tab="${item.id}" aria-selected="${settingsTab === item.id}">${esc(t(item.label))}</button>`,
            )
            .join('')}
        </div>
        <div class="settings-header-right">
          <span class="sync-pill" id="settings-sync-pill" role="status"><span class="dot ok"></span><span>${esc(t('Auto-saved'))}</span></span>
          <button type="button" class="link-btn quiet" id="reset-tab-btn" data-action="reset-tab">
            ${icons.revert}<span>${esc(t('Reset tab'))}</span>
          </button>
        </div>
      </div>
      <div class="settings-content" id="settings-content" role="tabpanel"></div>
    </div>`
}

function syncSliderInPlace(key: string): void {
  const current = settingValue(key)
  const slider = document.querySelector<HTMLInputElement>(`input[data-slider="${CSS.escape(key)}"]`)
  if (!slider) return
  const sl = formatSliderReadout(key, current)
  slider.value = String(sl.index)
  slider.setAttribute('aria-valuetext', sl.text)
  slider.style.setProperty('--fill', `${sl.pct}%`)
  slider.classList.toggle('is-default', sl.isDefault)
  const readout = el('slider-readout-' + key)
  if (readout) {
    readout.textContent = sl.text
    readout.classList.toggle('is-default', sl.isDefault)
  }
  const row = slider.closest<HTMLElement>('.setting-row')
  if (row) row.classList.toggle('is-modified', isTitleModified(key))
}

function refreshSettingsViewPreservingFocus(): void {
  if (tab === 'Play') {
    updateQuickGraphics()
    return
  }
  if (tab !== 'Settings') return
  drawSettingsTabContent()
}

/* ============================================================================
 * RUNTIMES VIEW
 * ============================================================================ */

function runtimeFolderFor(pkg: Package): string {
  const root = larpRootDir()
  if (!root) return ''
  return pkg.folder ? `${root}\\${pkg.folder}` : root
}

function renderRuntimeBadgeHtml(status: string): string {
  if (status === 'Verified') return `${icons.shieldCheck}<span>${tx('SHA-256 Verified')}</span>`
  if (status === 'Downloading') return `<span class="dot live"></span><span>${tx('Downloading')}</span>`
  if (status === 'Installed') return `<span class="dot warn"></span><span>${tx('Hash Mismatch')}</span>`
  return `<span class="dot hollow"></span><span>${tx('Missing')}</span>`
}

function renderRuntimes(): string {
  const root = larpRootDir()
  const { recommended, optional, pending, verified: verifiedCount } = selectedRuntimes()
  const canInstallAll = pending.length > 0 && !!root && runtimesChecked && !runtimeLoading

  const listHtml = packages.length
    ? [...recommended, ...optional]
        .map((pkg, index) => {
          const isDownloading = runtimeBusy && runtimeProgress?.id === pkg.id
          const status = isDownloading ? 'Downloading' : pkg.status
          const installLabel = pkg.status === 'Installed' ? t('Repair') : t('Install')
          const highlight = runtimeHighlights[pkg.id]
          const folderDisp = pkg.folder ? `${pkg.folder}\\` : '.\\'
          const dotCls =
            status === 'Verified'
              ? 'ok'
              : status === 'Downloading'
                ? 'live'
                : status === 'Installed'
                  ? 'warn'
                  : 'hollow'
          const missingNote = pkg.missing.length ? t('Missing: {0}', pkg.missing.join(', ')) : ''
          const mismatchNote = pkg.mismatched.length ? t('SHA-256 differs: {0}', pkg.mismatched.join(', ')) : ''

          return `
            ${index === recommended.length ? `<h3 class="adv-section-title">${tx('Other downloads')}</h3>` : ''}
            <article class="runtime-row">
              <div class="runtime-info">
                <div class="runtime-title-line">
                  <span class="dot ${dotCls}" id="rt-dot-${esc(pkg.id)}"></span>
                  <h2 class="runtime-title" id="package-${esc(pkg.id)}">${tx(pkg.title)}</h2>
                  ${highlight ? `<span class="runtime-tag">${tx(highlight)}</span>` : ''}
                  <span class="runtime-folder-tag">${esc(folderDisp)}</span>
                </div>
                <p class="runtime-detail">${tx(pkg.detail)}</p>
                ${missingNote ? `<p class="runtime-files-note">${esc(missingNote)}</p>` : ''}
                ${mismatchNote ? `<p class="runtime-files-note">${esc(mismatchNote)}</p>` : ''}
              </div>
              <div class="runtime-actions" role="group" aria-labelledby="package-${esc(pkg.id)}">
                <span class="verify-badge" id="badge-${esc(pkg.id)}" data-status="${esc(status)}">${renderRuntimeBadgeHtml(status)}</span>
                ${
                  pkg.status !== 'Verified'
                    ? `<button type="button" class="btn sm primary" data-runtime="${esc(pkg.id)}" data-unavailable="${!config.paths.larpExe}">${icons.download}<span>${installLabel}</span></button>`
                    : ''
                }
                <button type="button" class="btn sm" data-runtime="import" data-package="${esc(pkg.id)}" data-unavailable="${!config.paths.larpExe}" title="${tx('Import local verified files')}">
                  ${icons.upload}<span>${tx('Import')}</span>
                </button>
                <button type="button" class="btn sm ghost" id="folder-${esc(pkg.id)}" data-open-runtime-folder="${esc(pkg.id)}" ${!root ? 'disabled' : ''} title="${tx('Open {0}', runtimeFolderFor(pkg) || t('runtime folder'))}">
                  ${icons.folder}<span>${tx('Folder')}</span>
                </button>
              </div>
              <div class="runtime-progress-slot" id="progress-${esc(pkg.id)}" hidden>
                <div class="runtime-progress-meta">
                  <span id="progress-label-${esc(pkg.id)}"></span>
                  <span id="progress-pct-${esc(pkg.id)}"></span>
                </div>
                <div class="progress-track indeterminate" id="progress-track-${esc(pkg.id)}">
                  <div class="progress-fill" id="progress-fill-${esc(pkg.id)}"></div>
                </div>
              </div>
            </article>`
        })
        .join('')
    : `<div class="empty-state">${runtimeLoading ? t('Verifying local runtime SHA-256 digests…') : t('Configure vodka.exe first to inspect runtimes.')}</div>`

  return `
    <div class="runtimes-stack">
      <section class="runtimes-header-bar">
        <div class="runtimes-summary">
          <div class="runtimes-summary-top">
            <span class="card-title">${tx('Recommended for your GPU')}</span>
            <span class="readiness-pill">
              <span class="dot ${verifiedCount === recommended.length && recommended.length > 0 ? 'ok' : 'warn'}"></span>
              <span>${tx('{0}/{1} Verified', verifiedCount, recommended.length)}</span>
            </span>
          </div>
          <div class="runtimes-dir">
            <span class="runtimes-dir-text" title="${esc(root || t('Not configured'))}">${esc(root || t('Configure vodka.exe to set runtime directory'))}</span>
            ${root ? `<button type="button" class="btn sm icon-only ghost" data-action="copy-runtime-dir" title="${tx('Copy runtime folder path')}" aria-label="${tx('Copy runtime folder path')}">${icons.copy}</button>` : ''}
          </div>
        </div>
        <div class="runtimes-top-actions">
          <button type="button" class="btn sm" data-action="refresh-runtimes"${runtimeLoading ? ' disabled' : ''}>
            ${icons.refresh}<span>${tx('Recheck')}</span>
          </button>
          <button type="button" class="btn sm" data-open-runtime-folder="" ${!root ? 'disabled' : ''}>
            ${icons.folder}<span>${tx('Open Folder')}</span>
          </button>
          <button type="button" class="btn primary" data-runtime="all" data-unavailable="${!canInstallAll}">
            ${icons.download}<span>${pending.length ? tx('Install recommended') : recommended.length && runtimesChecked ? tx('All recommended runtimes are verified.') : tx('Checking runtimes…')}</span>
          </button>
        </div>
      </section>

      <section class="card" id="runtime-list" aria-label="${tx('Runtime packages')}">
        ${listHtml}
      </section>
    </div>`
}

function drawRuntimeProgress(): void {
  for (const pkg of packages) {
    const slot = el('progress-' + pkg.id)
    const badge = el('badge-' + pkg.id)
    const dot = el('rt-dot-' + pkg.id)
    if (!slot || !badge) continue

    const update = runtimeProgress
    if (runtimeBusy && update?.id === pkg.id) {
      slot.hidden = false
      badge.dataset.status = 'Downloading'
      badge.innerHTML = renderRuntimeBadgeHtml('Downloading')
      if (dot) dot.className = 'dot live'

      const labelEl = el('progress-label-' + pkg.id)
      const pctEl = el('progress-pct-' + pkg.id)
      const track = el('progress-track-' + pkg.id)
      const fill = el('progress-fill-' + pkg.id)

      const sizeText = update.total
        ? `${formatBytes(update.bytes)} / ${formatBytes(update.total)}`
        : update.bytes > 0
          ? formatBytes(update.bytes)
          : ''
      const message = backendText(update.message)
      if (labelEl) labelEl.textContent = sizeText ? `${message} · ${sizeText}` : message

      const hasTotal = update.total != null && update.total > 0
      const pct = hasTotal ? Math.min(100, Math.round((Math.min(update.bytes, update.total!) / update.total!) * 100)) : null
      if (pctEl) pctEl.textContent = pct != null ? `${pct}%` : '…'
      if (track && fill) {
        track.classList.toggle('indeterminate', !hasTotal)
        fill.style.width = pct != null ? `${pct}%` : '34%'
      }
    } else {
      slot.hidden = true
      badge.dataset.status = pkg.status
      badge.innerHTML = renderRuntimeBadgeHtml(pkg.status)
      if (dot) {
        dot.className = 'dot ' + (pkg.status === 'Verified' ? 'ok' : pkg.status === 'Installed' ? 'warn' : 'hollow')
      }
    }
  }
}

/* ============================================================================
 * CONSOLE VIEW
 * ============================================================================ */

function filteredLogs(): StoredLogLine[] {
  if (logFilter === 'all') return logLines
  return logLines.filter(line => line.category === logFilter)
}

function logFilterCounts(): { all: number; game: number; shaders: number } {
  let game = 0
  let shaders = 0
  for (const line of logLines) {
    if (line.category === 'shaders') shaders++
    else game++
  }
  return { all: logLines.length, game, shaders }
}

function formatPlainLog(line: StoredLogLine): string {
  return `[${line.timestamp}] [${line.source}] ${line.text}\n`
}

function createLogRowElement(line: StoredLogLine): HTMLDivElement {
  const row = document.createElement('div')
  row.className = 'log-row'
  row.dataset.source = line.source

  const time = document.createElement('span')
  time.className = 'log-time'
  time.textContent = line.timestamp

  const src = document.createElement('span')
  src.className = 'log-src'
  src.textContent = line.source === 'stdout' ? 'OUT' : line.source === 'stderr' ? 'ERR' : 'SYS'

  const msg = document.createElement('span')
  msg.className = 'log-msg'
  msg.textContent = line.text

  row.append(time, src, msg)
  return row
}

function updateConsoleFilterCounts(): void {
  const counts = logFilterCounts()
  const cAll = el('log-count-all')
  const cGame = el('log-count-game')
  const cShaders = el('log-count-shaders')
  if (cAll) cAll.textContent = String(counts.all)
  if (cGame) cGame.textContent = String(counts.game)
  if (cShaders) cShaders.textContent = String(counts.shaders)
  if (tab === 'Console') {
    const meta = el('topbar-meta')
    if (meta) meta.textContent = getTopbarSubtitle()
  }
}

function renderConsole(): string {
  const counts = logFilterCounts()
  return `
    <div class="console-shell">
      <div class="console-toolbar">
        ${renderChoices('log-filter', 'console', 'Console output filter', logFilter, [
          { value: 'all', label: 'All', count: counts.all },
          { value: 'game', label: 'Game', count: counts.game },
          { value: 'shaders', label: 'Shaders', count: counts.shaders },
        ])}
        <div class="console-actions">
          <label class="console-autoscroll">
            ${tx('Auto-scroll')}
            ${renderSwitch('autoscroll', 'console', 'Auto-scroll', autoScroll)}
          </label>
          <button type="button" class="btn sm" id="copy-logs-btn" data-action="copy-logs">${icons.copy}<span>${tx('Copy')}</span></button>
          <button type="button" class="btn sm" data-action="clear-logs">${tx('Clear')}</button>
          <button type="button" class="btn sm" data-action="open-logs">${icons.folder}<span>${tx('Open Logs Folder')}</span></button>
        </div>
      </div>
      <div class="console-surface">
        <div class="console-output" id="log-console" role="log" aria-label="${tx('Process output')}" tabindex="0"></div>
        <button type="button" class="btn sm primary jump-latest" id="jump-latest" data-action="jump-latest" hidden>${tx('Jump to latest')}</button>
      </div>
    </div>`
}

function appendConsoleLines(lines: StoredLogLine[], reset = false): void {
  const output = el('log-console')
  if (!output) return

  const matching = logFilter === 'all' ? lines : lines.filter(l => l.category === logFilter)

  if (reset) {
    output.replaceChildren()
    if (!matching.length) {
      output.innerHTML = `<div class="console-empty">${tx('No logs yet. Start the game or prepare shaders.')}</div>`
      return
    }
  } else {
    if (!matching.length) return
    const empty = output.querySelector('.console-empty')
    if (empty) empty.remove()
  }

  const fragment = document.createDocumentFragment()
  for (const line of matching) fragment.append(createLogRowElement(line))
  output.append(fragment)

  while (output.childElementCount > MAX_LOG_LINES) {
    output.firstElementChild?.remove()
  }

  if (autoScroll) {
    output.scrollTop = output.scrollHeight
    const jump = el('jump-latest')
    if (jump) jump.hidden = true
  }
}

/* ============================================================================
 * PALETTE STUDIO (Slide-over Drawer)
 * ============================================================================ */

function setPaletteOpen(next: boolean): void {
  paletteOpen = next
  const frame = el('app-frame')
  if (frame) frame.inert = next
  const drawer = el('palette-drawer')
  const backdrop = el('drawer-backdrop')
  const trigger = el('palette-trigger')
  if (drawer) {
    drawer.classList.toggle('open', next)
    drawer.setAttribute('aria-hidden', String(!next))
  }
  if (backdrop) backdrop.classList.toggle('open', next)
  if (trigger) trigger.setAttribute('aria-expanded', String(next))

  if (next) {
    drawPaletteDrawer()
    drawer?.querySelector<HTMLElement>('button, input')?.focus()
  } else {
    trigger?.focus()
  }
}

function drawPaletteDrawer(): void {
  const body = el('palette-drawer-body')
  const resetBtn = el<HTMLButtonElement>('palette-reset-btn')
  if (!body) return

  const activePreset = detectActivePreset(config.theme)
  const custom = hasCustomTokenOverrides(config.theme)
  const resolved = resolveEffectiveTokens(config.theme)

  const presetsHtml = PALETTE_PRESETS.map(preset => {
    const isPressed = preset.id === activePreset && !custom
    return `
      <button type="button" class="preset-card" id="preset-${preset.id}" data-preset="${preset.id}" aria-pressed="${isPressed}">
        <span class="preset-card-left">
          <span class="preset-chip" aria-hidden="true">
            <span style="background:${preset.tokens.bg}"></span>
            <span style="background:${preset.tokens.surface}"></span>
            <span style="background:${preset.tokens.accent}"></span>
          </span>
          <span>
            <span class="preset-name">${tx(preset.name)}</span><br>
            <span class="preset-tagline">${tx(preset.tagline)}</span>
          </span>
        </span>
        <span class="preset-check">${icons.check}</span>
      </button>`
  }).join('')

  const coreHtml = CORE_TOKEN_KEYS.map(key => {
    const meta = THEME_TOKENS.find(t => t.key === key)!
    const val = resolved[key]
    return `
      <div class="swatch-field">
        <span class="swatch-field-label">${tx(meta.label)}</span>
        <div class="swatch-input-row">
          <input type="color" class="swatch-picker" data-swatch-picker="${key}" value="${val}" aria-label="${tx('{0} color picker', t(meta.label))}">
          <input type="text" class="swatch-hex" data-swatch-hex="${key}" value="${val}" maxlength="7" spellcheck="false" aria-label="${tx('{0} hex', t(meta.label))}">
        </div>
      </div>`
  }).join('')

  const allTokensHtml = THEME_TOKENS.map(meta => {
    const val = resolved[meta.key]
    return `
      <div class="token-row">
        <span class="token-row-label" title="--${meta.key}">${tx(meta.label)}</span>
        <input type="color" class="swatch-picker" data-swatch-picker="${meta.key}" value="${val}" aria-label="${tx('{0} picker', t(meta.label))}">
        <input type="text" class="swatch-hex" data-swatch-hex="${meta.key}" value="${val}" maxlength="7" spellcheck="false" aria-label="${tx('{0} hex', t(meta.label))}">
      </div>`
  }).join('')

  replaceContent(body, `
    <div>
      <div class="drawer-section-label">${tx('Color Presets')}</div>
      <div class="preset-list">${presetsHtml}</div>
    </div>
    <div>
      <div class="drawer-section-label">${tx('Quick Swatches')}</div>
      <div class="swatch-grid">${coreHtml}</div>
    </div>
    <details class="tokens-disclosure" id="palette-tokens-disclosure"${tokensOpen ? ' open' : ''}>
      <summary>
        <span>${tx('All 14 CSS Tokens')}</span>
        <span class="chevron">${icons.chevron}</span>
      </summary>
      <div class="token-list">${allTokensHtml}</div>
    </details>`)

  if (resetBtn) {
    resetBtn.textContent = custom ? t('Reset Overrides') : t('Reset Default')
    resetBtn.disabled = !custom && activePreset === 'ember'
  }
}

function applyTokenColorChange(tokenKey: string, hexValue: string, fromCoreAccent = false): void {
  const normalized = normalizeHex(hexValue)
  if (!isValidHex(normalized)) return

  if (detectActivePreset(config.theme) === 'ink') {
    const inkTokens = getPreset('ink').tokens
    config.theme.colors = { ...inkTokens, ...config.theme.colors }
  }

  config.theme.colors[tokenKey] = normalized

  if (fromCoreAccent && tokenKey === 'accent') {
    const autoInk = contrastInkForHex(normalized)
    config.theme.colors['accent-fg'] = autoInk
    for (const input of document.querySelectorAll<HTMLInputElement>(
      `[data-swatch-picker="accent-fg"], [data-swatch-hex="accent-fg"]`,
    )) {
      input.value = autoInk
      input.removeAttribute('aria-invalid')
    }
  }

  for (const input of document.querySelectorAll<HTMLInputElement>(
    `[data-swatch-picker="${CSS.escape(tokenKey)}"], [data-swatch-hex="${CSS.escape(tokenKey)}"]`,
  )) {
    if (document.activeElement !== input) input.value = normalized
    input.removeAttribute('aria-invalid')
  }

  applyThemeToDocument(config.theme)
  updatePaletteTrigger()

  const activePreset = detectActivePreset(config.theme)
  const custom = hasCustomTokenOverrides(config.theme)
  for (const btn of document.querySelectorAll<HTMLButtonElement>('.preset-card[data-preset]')) {
    btn.setAttribute('aria-pressed', String(btn.dataset.preset === activePreset && !custom))
  }
  const resetBtn = el<HTMLButtonElement>('palette-reset-btn')
  if (resetBtn) {
    resetBtn.textContent = custom ? t('Reset Overrides') : t('Reset Default')
    resetBtn.disabled = !custom && activePreset === 'ember'
  }

  scheduleColorSave()
}

/* ============================================================================
 * Main View Renderer
 * ============================================================================ */

function renderPane(): void {
  const canvas = el('canvas')
  const pane = el('pane')
  if (!canvas || !pane) return

  canvas.classList.toggle('is-console', tab === 'Console')
  pane.setAttribute('aria-labelledby', 'tab-' + tab)

  switch (tab) {
    case 'Play':
      replaceContent(pane, renderPlay())
      break
    case 'Setup':
      replaceContent(pane, renderSetup())
      if (document.activeElement?.id === 'saves-heading') document.activeElement.scrollIntoView({ block: 'start' })
      break
    case 'Settings':
      pane.innerHTML = renderSettings()
      drawSettingsTabContent()
      break
    case 'Mods':
      replaceContent(pane, renderMods(mods, config.paths.modsDir, config.launch.disableNativeMods, modsLocked()))
      break
    case 'Runtimes':
      replaceContent(pane, renderRuntimes())
      drawRuntimeProgress()
      break
    case 'Console':
      pane.innerHTML = renderConsole()
      appendConsoleLines(logLines, true)
      wireConsoleScroll()
      break
  }

  updateChrome()
}

function setAutoScroll(enabled: boolean): void {
  autoScroll = enabled
  const toggle = el<HTMLInputElement>('autoscroll-console')
  if (toggle) toggle.checked = enabled
  if (enabled) {
    const output = el('log-console')
    if (output) output.scrollTop = output.scrollHeight
    const jump = el('jump-latest')
    if (jump) jump.hidden = true
  }
}

function wireConsoleScroll(): void {
  const output = el('log-console')
  if (!output) return
  output.addEventListener('scroll', () => {
    const atBottom = output.scrollHeight - output.scrollTop - output.clientHeight < 36
    const jump = el('jump-latest')
    if (!atBottom && autoScroll) {
      setAutoScroll(false)
      if (jump) jump.hidden = false
    } else if (atBottom && !autoScroll) {
      if (jump) jump.hidden = true
    }
  })
}

/* ============================================================================
 * Backend Data Sync & IPC Actions
 * ============================================================================ */

async function refreshReady(): Promise<void> {
  const allKeys: (keyof Paths)[] = ['gameDir', 'larpExe', 'dataDir', 'cacheDir', 'bindings', 'shaderReplace']
  const snapshot = allKeys.map(k => config.paths[k])

  const results = await Promise.allSettled(
    allKeys.map((key, i) => invoke<void>('check_path', { key, path: snapshot[i] })),
  )

  if (allKeys.some((k, i) => config.paths[k] !== snapshot[i])) return

  const wasReady = ready
  allKeys.forEach((key, i) => {
    const field = pathFields.find(f => f.key === key)!
    const raw = snapshot[i]
    const res = results[i]
    if (res.status === 'fulfilled') {
      if (field.optional && !raw) {
        pathStates[key] = { state: 'optional', detail: key === 'shaderReplace' ? 'Auto' : 'Optional' }
      } else {
        pathStates[key] = { state: 'ok', detail: field.optional ? 'Active' : 'Ready' }
      }
    } else {
      const reason = String(res.reason ?? 'Invalid path')
      pathStates[key] = {
        state: raw ? 'error' : 'missing',
        detail: raw ? reason : 'Not set',
      }
    }
  })

  ready = pathsReady('play', pathStates)
  if (tab === 'Play' && (wasReady !== ready || !ready)) {
    renderPane()
  } else if (tab === 'Play') {
    updateFactsBar()
    updateChrome()
  } else {
    if (tab === 'Settings' && settingsTab === 'advanced') drawSettingsTabContent()
    if (tab === 'Settings' && settingsTab === 'game') {
      // A blur can finish validation between mousedown and click. Leave the
      // controls mounted and refresh only the path indicators.
      for (const key of gameTabPathKeys) {
        const status = pathIndicator(key)
        const dot = el('path-dot-' + key)
        const label = el('path-state-' + key)
        if (dot) dot.className = status.dot
        if (label) {
          label.className = status.label
          label.textContent = status.detail
        }
        el('path-' + key)?.setAttribute('aria-invalid', String(status.invalid))
      }
    }
    updateChrome()
  }
}

async function refreshSettings(report = false): Promise<void> {
  if (savingCount > 0 || Object.keys(pendingSettingWrites).length > 0 || !config.paths.dataDir) return
  const request = ++settingsRequest
  try {
    const snapshot = await invoke<Values>('load_settings', { dataDir: config.paths.dataDir })
    if (request !== settingsRequest) return
    const changed = JSON.stringify(snapshot) !== JSON.stringify(values)
    values = snapshot
    if (changed) {
      if (tab === 'Play') updateQuickGraphics()
      else if (tab === 'Settings' && settingsTab !== 'keybinds' && settingsTab !== 'game') refreshSettingsViewPreservingFocus()
    }
    if (report) setNotice(t('Reloaded settings.ini from disk.'))
  } catch (error) {
    if (report && request === settingsRequest) setNotice(error, true)
  }
}

function changePath(key: keyof Paths | 'mfgUnlocker', value: string): Promise<boolean> {
  if (updateInstalling) return Promise.resolve(false)
  if (key !== 'cacheDir') return savePath(key, value)
  // The input's change event runs on blur, before Open receives its click.
  // Keep that edit's result even if validation finishes before the click.
  const edit: CacheEdit = { value }
  cacheEdit = edit
  edit.saved = savePath(key, value, edit)
  return edit.saved
}

async function savePath(key: keyof Paths | 'mfgUnlocker', value: string, edit?: CacheEdit): Promise<boolean> {
  const revision = updateRevision
  const previous = key === 'mfgUnlocker' ? config.launch.mfgUnlocker : config.paths[key]
  const original = el<HTMLInputElement>('path-' + key)
  const syncInput = (next: string) => {
    const input = edit ? el<HTMLInputElement>('path-cacheDir') : original
    if (input) input.value = input.title = next
  }
  const pending = edit && cacheWrite
  if (edit && pending) {
    try {
      await pending.done
    } catch {
      if (edit !== cacheEdit || revision !== updateRevision) return false
      if (value === pending.value) {
        syncInput(edit.value = config.paths.cacheDir)
        return false
      }
    }
    if (edit !== cacheEdit || revision !== updateRevision) return false
  }
  if (value === (edit ? config.paths.cacheDir : previous)) {
    if (edit) {
      syncInput(value)
      await refreshReady()
      return edit === cacheEdit && revision === updateRevision && pathStates.cacheDir.state === 'ok'
    }
    return true
  }
  let saved = false
  try {
    await invoke<void>('check_path', { key, path: value })
    if (revision === updateRevision && (key === 'dataDir' || key === 'bindings' || key === 'gameDir')) {
      await flushPendingWrites()
    }
    if (edit && edit !== cacheEdit) return false
    if (revision !== updateRevision) {
      syncInput(key === 'mfgUnlocker' ? config.launch.mfgUnlocker : config.paths[key])
      return false
    }
    // Without a chosen file, the bindings file follows the game and data folders.
    const reloadBindings = key === 'bindings' || key === 'gameDir' ||
      (key === 'dataDir' && config.paths.bindings !== bindingsSource?.path)
    if (reloadBindings) {
      bindingsRevision++
      bindingsState = undefined
      bindingsSource = undefined
      bindingsLoading = false
      capturingBind = null
    }
    if (key === 'mfgUnlocker') config.launch.mfgUnlocker = value
    else if (!edit && key !== 'larpExe') config.paths[key] = value
    if (key === 'dataDir') {
      saveSourcesRequest++
      saveSources = null
      if (tab === 'Setup') {
        renderPane()
        void refreshSaveSources()
      }
    }
    syncInput(value)
    setNotice()
    const label = key === 'mfgUnlocker' ? t('Custom MFG DLL') : pathFields.find(f => f.key === key)?.label
    if (edit) {
      const done = saveConfig(label, { key: 'cacheDir', value })
      cacheWrite = { value, done }
      try {
        await done
      } finally {
        cacheWrite = undefined
        if (!cacheEdit) syncInput(config.paths.cacheDir)
      }
    } else if (key === 'larpExe') {
      await saveConfig(label, { key, value })
    } else await saveConfig(label)
    saved = true
    if (edit && (edit !== cacheEdit || revision !== updateRevision)) return false

    if (key === 'dataDir') {
      settingsRequest++
      values = {}
      await refreshSettings()
      if (previous) {
        setNotice(t('Data folder changed. Existing saves in "{0}" were not moved — use PC Setup → Import Saves if you want to copy them here.', previous))
      }
    }
    if (reloadBindings) await refreshBindings()
    if (key === 'larpExe') {
      packages = []
      runtimesChecked = false
      runtimeRequest++
      void refreshRuntimes(tab === 'Runtimes')
    }
    if (tab === 'Settings' && !edit) drawSettingsTabContent()
    await refreshReady()
    return !edit || pathStates.cacheDir.state === 'ok'
  } catch (error) {
    if (edit && (edit !== cacheEdit || revision !== updateRevision)) return false
    if (edit && !saved) syncInput(edit.value = config.paths.cacheDir)
    else if (!edit && (key === 'mfgUnlocker' ? config.launch.mfgUnlocker : config.paths[key]) === previous) syncInput(previous)
    setNotice(error, true)
    return false
  }
}

async function pickPath(key: keyof Paths | 'mfgUnlocker'): Promise<void> {
  if (updateInstalling) return
  const revision = updateRevision
  const before = key === 'cacheDir' ? cacheEdit : undefined
  const field = pathFields.find(f => f.key === key)
  const ext = key === 'mfgUnlocker' ? 'dll' : field?.ext
  const current = key === 'mfgUnlocker' ? config.launch.mfgUnlocker : config.paths[key]
  const chosen = await open({
    title: t('Select {0}', t(field?.label ?? 'MFG-Unlocker DLL')),
    directory: !ext,
    multiple: false,
    defaultPath: current || undefined,
    filters: ext ? [{ name: t('{0} files', ext.toUpperCase()), extensions: [ext] }] : undefined,
  })
  if (key === 'cacheDir' && cacheEdit !== before) return
  if (revision === updateRevision && typeof chosen === 'string') await changePath(key, chosen)
}

async function launchProcess(kind: ProcessKind): Promise<void> {
  if (isBusyProcess() || runtimeBusy || modsBusy || updateInstalling) return
  if (!pathsReady(kind, pathStates)) return
  starting = true
  updateChrome()

  try {
    // Blur starts path validation before Play or Prepare gets the click.
    // That work can still be waiting to enter the config queue.
    const revision = updateRevision
    const needsCache = kind !== 'profile'
    if (needsCache && cacheEdit && !cacheEdit.saved) void changePath('cacheDir', cacheEdit.value.trim())
    const edit = needsCache ? cacheEdit : undefined
    if (edit && !await edit.saved) {
      if (cacheEdit === edit) cacheEdit = undefined
      return
    }
    await flushPendingWrites()
    if (needsCache && edit !== cacheEdit) return
    if (revision !== updateRevision || updateInstalling || !pathsReady(kind, pathStates)) return
    // A rejected blur can finish before this click. Preserve its error and the
    // previous run's counters until launch passes validation. The first active
    // status resets the counters for the new child.
    setNotice()
    await invoke<void>('start_process', { config, kind, changes: {} })
  } catch (error) {
    telemetry.startedAt = null
    setNotice(error, true)
  } finally {
    starting = false
    updateChrome()
  }
}

async function stopProcess(): Promise<void> {
  if (stopping || !process?.active) return
  stopping = true
  updateChrome()
  try {
    await invoke<void>('stop_process')
  } catch (error) {
    stopping = false
    setNotice(error, true)
    updateChrome()
  }
}

async function refreshRuntimes(rerender = true): Promise<void> {
  const request = ++runtimeRequest
  runtimeLoading = true
  if (rerender && tab === 'Runtimes') renderPane()
  try {
    const next = await invoke<Package[]>('runtime_status', { larpExe: config.paths.larpExe })
    if (request === runtimeRequest) {
      packages = next
      runtimesChecked = true
    }
  } catch (error) {
    if (request === runtimeRequest && rerender) setNotice(error, true)
  } finally {
    if (request === runtimeRequest) {
      runtimeLoading = false
      if (tab === 'Runtimes') renderPane()
      else if (tab === 'Play') {
        updateQuickGraphics()
        updateFactsBar()
      } else if (tab === 'Settings' && (settingsTab === 'upscaling' ||
        (settingsTab === 'keybinds' && config.launch.dsInput === 'sdl'))) {
        drawSettingsTabContent()
        updateChrome()
      } else {
        updateChrome()
      }
    }
  }
}

async function installRuntimeIds(ids: string[]): Promise<void> {
  if (runtimeBusy || isBusyProcess() || !config.paths.larpExe || !ids.length) return
  runtimeBusy = true
  runtimeRequest++
  runtimeLoading = false
  setNotice()
  updateChrome()

  try {
    const larpExe = config.paths.larpExe
    for (const id of ids) {
      runtimeProgress = { id, message: t('Installing {0}…', id), bytes: 0, total: null }
      updateChrome()
      drawRuntimeProgress()
      packages = await invoke<Package[]>('install_runtimes', { larpExe, id })
    }
    runtimesChecked = true
    setNotice(t('Runtime installation complete.'))
  } catch (error) {
    setNotice(error, true)
    await refreshRuntimes(false)
  } finally {
    runtimeBusy = false
    runtimeProgress = undefined
    if (tab === 'Runtimes') renderPane()
    else if (tab === 'Play') {
      updateQuickGraphics()
      updateFactsBar()
    } else if (tab === 'Settings') {
      drawSettingsTabContent()
      updateChrome()
    } else {
      updateChrome()
    }
  }
}

async function runRuntimeAction(act: string, id?: string): Promise<void> {
  if (runtimeBusy || isBusyProcess() || !config.paths.larpExe) return
  if (act === 'all') {
    await installRuntimeIds(selectedRuntimes().pending.map(pkg => pkg.id))
    return
  }
  let files: string[] = []
  if (act === 'import') {
    const selection = await open({
      title: t('Import runtime files'),
      multiple: true,
      filters: [{ name: t('Runtime files'), extensions: ['dll', 'zip', 'nupkg', 'txt'] }],
    })
    files = Array.isArray(selection) ? selection : selection ? [selection] : []
    if (!files.length || runtimeBusy || isBusyProcess()) return
  }

  runtimeBusy = true
  runtimeRequest++
  runtimeLoading = false
  runtimeProgress = {
    id: id ?? act,
    message: 'Preparing…',
    bytes: 0,
    total: null,
  }
  updateChrome()
  drawRuntimeProgress()
  setNotice()

  try {
    const larpExe = config.paths.larpExe
    packages =
      act === 'import'
        ? await invoke<Package[]>('import_runtime', { larpExe, id, files })
        : await invoke<Package[]>('install_runtimes', { larpExe, id: act })
    runtimesChecked = true
    setNotice(act === 'import' ? t('Verified and imported runtime files.') : t('Runtime installation complete.'))
  } catch (error) {
    setNotice(error, true)
    await refreshRuntimes(false)
  } finally {
    runtimeBusy = false
    runtimeProgress = undefined
    if (tab === 'Runtimes') renderPane()
    else if (tab === 'Play') {
      updateQuickGraphics()
      updateFactsBar()
    } else if (tab === 'Settings') {
      drawSettingsTabContent()
      updateChrome()
    } else {
      updateChrome()
    }
  }
}

async function openRuntimeFolderDialog(pkgId: string): Promise<void> {
  const root = larpRootDir()
  if (!root) return
  const pkg = packages.find(p => p.id === pkgId)
  const targetDir = pkg && pkg.status !== 'Missing' && pkg.folder ? `${root}\\${pkg.folder}` : root
  try {
    await open({
      title: pkg ? `${t(pkg.title)} — ${targetDir}` : t('Runtime Directory — {0}', root),
      directory: true,
      multiple: false,
      defaultPath: targetDir,
    })
  } catch {
    await open({
      title: t('Runtime Directory — {0}', root),
      directory: true,
      multiple: false,
      defaultPath: root,
    })
  }
}

/* ============================================================================
 * Settings Mutation & Presets
 * ============================================================================ */

function setLaunchOptionValue(key: keyof LaunchOptions, value: string | boolean | number | null): void {
  Object.assign(config.launch, { [key]: value })
  const field = launchFields.find(f => f.key === key)
  const label = key === 'resolution' ? t('Resolution') : t(field?.label ?? key)
  const choice = field?.choices?.find(([id]) => id === String(value))
  const valStr = choice ? launchChoiceLabel(choice[1])
    : typeof value === 'boolean' ? (value ? t('On') : t('Off'))
    : value == null ? t('Default') : formatChoiceLabel(String(value))
  void saveConfig(`${label}: ${valStr}`).catch(() => undefined)
  refreshSettingsViewPreservingFocus()
}

function handleLaunchInput(target: HTMLInputElement | HTMLSelectElement, key: keyof LaunchOptions): void {
  if (!target.reportValidity()) return
  const field = launchFields.find(f => f.key === key)
  let value: string | boolean | number | null = target.value
  if (target instanceof HTMLInputElement) {
    if (target.type === 'checkbox') value = target.checked
    else if (target.type === 'number') value = target.value === '' ? null : target.valueAsNumber
  } else if (key === 'subrenderWorkers') {
    value = Number(target.value)
  }
  if (
    typeof value === 'number' &&
    (!Number.isFinite(value) || (field?.control === 'integer' && !Number.isSafeInteger(value)))
  ) {
    setNotice(t('Enter a valid number for {0}.', t(field?.label ?? key)), true)
    return
  }
  setLaunchOptionValue(key, value)
}

function applyBestPreset(): void {
  const nvidia = isNvidiaGpu()
  if (nvidia) {
    config.launch.useMfgUnlocker = true
    void saveConfig(t('MFG-Unlocker: On')).catch(() => undefined)
    pendingSettingWrites.upscaler = 'dlss'
    pendingSettingWrites.upscaler_mode = 'quality'
    pendingSettingWrites.frame_generation = '2x'
    pendingSettingWrites.frame_generator = 'dlss'
    pendingSettingWrites.reflex = 'on'
    values.upscaler = 'dlss'
    values.upscaler_mode = 'quality'
    values.frame_generation = '2x'
    values.frame_generator = 'dlss'
    values.reflex = 'on'
    void flushSettingWrites(t('DLSS Quality + DLSS FG 2× + Reflex'))
  } else {
    pendingSettingWrites.upscaler = 'fsr'
    pendingSettingWrites.upscaler_mode = 'quality'
    pendingSettingWrites.frame_generation = '2x'
    pendingSettingWrites.frame_generator = 'fsr'
    values.upscaler = 'fsr'
    values.upscaler_mode = 'quality'
    values.frame_generation = '2x'
    values.frame_generator = 'fsr'
    void flushSettingWrites(t('FSR Quality + FSR FG 2×'))
  }
  refreshSettingsViewPreservingFocus()
}

async function resetActiveSettingsTab(): Promise<void> {
  if (settingsTab === 'keybinds') {
    capturingBind = null
    await persistBindings(t('Keybinds reset'), true)
    return
  }

  const resetKeys = (keys: string[]) => {
    let launchChanged = false
    for (const key of keys) {
      if (key === 'resolution') {
        config.launch.resolution = boot.defaultLaunch.resolution
        launchChanged = true
        continue
      }
      const def = definitions.get(key)
      if (def && !def.launchOnly) {
        delete values[key]
        pendingSettingWrites[key] = 'default'
      } else if (key in boot.defaultLaunch) {
        Object.assign(config.launch, { [key]: boot.defaultLaunch[key as keyof LaunchOptions] })
        launchChanged = true
      }
    }
    return launchChanged
  }

  let launchChanged = false
  let tabLabel = ''
  if (settingsTab === 'graphics') {
    tabLabel = 'Graphics'
    launchChanged = resetKeys([...graphicsTabFields, ...postfxFields, ...worldFields])
  } else if (settingsTab === 'upscaling') {
    tabLabel = 'Upscaling & Frame Gen'
    launchChanged = resetKeys(upscalingTabFields)
  } else if (settingsTab === 'advanced') {
    tabLabel = 'Advanced'
    const allAdv = [
      ...advancedEngineFields,
      ...advancedOverrideFields,
      ...[...definitions.values()].filter(d => d.advanced).map(d => d.key),
    ]
    launchChanged = resetKeys(allAdv)
  }

  drawSettingsTabContent()
  if (launchChanged) await saveConfig(t('{0} reset', t(tabLabel)))
  await flushSettingWrites(t('{0} reset', t(tabLabel)))
}

/* ============================================================================
 * PC Setup
 * ============================================================================ */

let setupChecks: SetupCheck[] = []
let setupLoading = false
let setupBusy: string | null = null
let setupResults: Record<string, string> = {}
let saveSources: SaveSource[] | null = null
let savesExtra: string | null = null
let saveSourcesRequest = 0
let saveSourcesNotice: typeof notice

/** Mirrors `pcsetup::recommended_preset` (Rust): console and texture detail by VRAM. */
function recommendedPreset(): { console: string; texture: string } | null {
  const gb = (hardware?.vramBytes ?? 0) / 2 ** 30
  if (gb <= 0) return null
  if (gb < 7) return { console: 'series-s', texture: '2 levels down' }
  if (gb < 11) return { console: 'series-s', texture: 'default' }
  return null
}

async function refreshSetup(): Promise<void> {
  await Promise.all([refreshPcChecks(), refreshSaveSources()])
}

// Folder picks can arrive while the startup PC checks are still running.
async function refreshSaveSources(): Promise<void> {
  const request = ++saveSourcesRequest
  const dataDir = config.paths.dataDir
  if (!dataDir) return
  try {
    const sources = await invoke<(SaveSource & { chosen: boolean })[]>('find_saves', { dataDir, extra: savesExtra })
    if (request !== saveSourcesRequest) return
    saveSources = sources
    if (savesExtra && !sources.some(src => src.chosen)) {
      setNotice(t('No saves found in that folder (looked for data\\7952987A\\saves).'), true)
      saveSourcesNotice = notice
    } else {
      if (saveSourcesNotice && notice === saveSourcesNotice) setNotice()
      saveSourcesNotice = undefined
    }
  } catch (error) {
    if (request !== saveSourcesRequest) return
    saveSources = []
    setNotice(error, true)
    saveSourcesNotice = notice
  }
  if (tab === 'Setup') renderPane()
}

async function refreshPcChecks(): Promise<void> {
  if (setupLoading) return
  setupLoading = true
  if (tab === 'Setup') renderPane()
  try {
    setupChecks = await invoke<SetupCheck[]>('pc_checks', {
      config,
      console: config.launch.console,
      texture: settingValue('texture_detail'),
    })
  } catch (error) {
    setNotice(error, true)
  } finally {
    setupLoading = false
    if (tab === 'Setup') renderPane()
    updateSetupBadge()
  }
}

function updateSetupBadge(): void {
  const badge = el('nav-badge-setup')
  if (!badge) return
  const problems = setupChecks.filter(c => c.status === 'bad' || c.status === 'warn').length
  badge.hidden = problems === 0
  badge.textContent = String(problems)
}

async function applySetupFix(id: string): Promise<boolean> {
  setupBusy = id
  if (tab === 'Setup') renderPane()
  try {
    if (id === 'preset') {
      const preset = recommendedPreset()
      if (preset) {
        if (config.launch.console !== preset.console) {
          config.launch.console = preset.console
          await saveConfig(t('Console: Series S'))
        }
        if (preset.texture !== 'default' && settingValue('texture_detail') !== preset.texture) {
          saveTitleSetting('texture_detail', preset.texture, t('Texture Detail'))
          await flushSettingWrites(t('Recommended settings'))
        }
      }
      setupResults[id] = t('Recommended settings applied.')
    } else if (id === 'gpu') {
      await invoke<void>('open_link', { name: 'larpcity-releases' })
    } else if (id === 'driver') {
      await invoke<void>('open_link', { name: 'nvidia-driver' })
    } else {
      setupResults[id] = await invoke<string>('pc_fix', { config, id })
    }
    return true
  } catch (error) {
    setupResults[id] = String(error)
    return false
  } finally {
    setupBusy = null
  }
}

// Opening links and removing files require an explicit click on their own row.
function isBulkSetupFix(check: SetupCheck): boolean {
  return Boolean(check.fix) && !['gpu', 'driver', 'shaders'].includes(check.id)
}

async function applyAllSetupFixes(): Promise<void> {
  const fixable = setupChecks.filter(isBulkSetupFix)
  const errors: string[] = []
  for (const check of fixable) {
    if (!await applySetupFix(check.id)) errors.push(backendText(setupResults[check.id]))
  }
  await refreshSetup()
  if (errors.length) {
    setNotice(errors.join('\n'), true)
    return
  }
  const reboot = fixable.some(c => c.reboot)
  setNotice(reboot ? t('Recommended fixes applied. Restart Windows so the pagefile / GPU scheduling changes take effect.') : t('Recommended fixes applied.'))
}

function renderSetupRow(check: SetupCheck): string {
  const dot = check.status === 'ok' ? 'ok' : check.status === 'info' ? 'hollow' : 'warn'
  const label = check.status === 'ok' ? t('OK') : check.status === 'bad' ? t('Fix needed') : check.status === 'warn' ? t('Recommended') : t('Info')
  const busy = setupBusy === check.id
  const result = setupResults[check.id]
  const flags = [check.admin ? t('asks for admin') : '', check.reboot ? t('needs a restart') : ''].filter(Boolean).join(' · ')
  return `
    <article class="runtime-row setup-row" data-status="${esc(check.status)}">
      <div class="runtime-info">
        <div class="runtime-title-line">
          <span class="dot ${dot}"></span>
          <h2 class="runtime-title">${tx(check.title)}</h2>
          <span class="runtime-tag setup-tag-${esc(check.status)}">${esc(label)}</span>
        </div>
        <p class="runtime-detail">${esc(backendText(check.detail))}</p>
        ${result ? `<p class="runtime-files-note">${esc(backendText(result))}</p>` : ''}
      </div>
      <div class="runtime-actions" role="group" aria-label="${tx(check.title)}">
        ${
          check.fix
            ? `<button type="button" class="btn sm ${check.status === 'bad' ? 'primary' : ''}" data-action="setup-fix" data-fix="${esc(check.id)}"${busy || setupBusy ? ' disabled' : ''} title="${esc(flags)}">
                ${busy ? icons.refresh : icons.check}<span>${esc(busy ? t('Applying…') : t(check.fix))}</span>
              </button>`
            : ''
        }
        ${flags && check.fix ? `<span class="setup-flags">${esc(flags)}</span>` : ''}
      </div>
    </article>`
}

function renderSaves(): string {
  const dataDir = config.paths.dataDir
  if (!dataDir) return ''
  const list = saveSources ?? []
  const rows = list.length
    ? list
        .map(src => {
          const when = src.newest ? new Date(src.newest * 1000).toLocaleString(getLanguage()) : t('unknown date')
          const result = setupResults['saves:' + JSON.stringify([dataDir, src.dataDir])]
          return `
            <article class="runtime-row">
              <div class="runtime-info">
                <div class="runtime-title-line">
                  <span class="dot ok"></span>
                  <h2 class="runtime-title">${tx(src.label)}</h2>
                  <span class="runtime-tag">${tx('Saves: {0}', src.slots)}</span>
                </div>
                <p class="runtime-detail">${tx('{0} · newest {1}', src.dataDir, when)}</p>
                ${result ? `<p class="runtime-files-note">${esc(backendText(result))}</p>` : ''}
              </div>
              <div class="runtime-actions" role="group" aria-label="${esc(src.dataDir)}">
                <button type="button" class="btn sm primary" data-action="saves-import" data-source="${esc(src.dataDir)}" data-destination="${esc(dataDir)}"${setupBusy ? ' disabled' : ''}>
                  ${icons.download}<span>${tx('Import saves')}</span>
                </button>
              </div>
            </article>`
        })
        .join('')
    : `<div class="empty-state">${saveSources === null ? t('Looking for LarpCity saves…') : t('No LarpCity saves found automatically. Pick the LarpCity folder (the one with larp.exe or its data folder).')}</div>`
  return `
    <section class="runtimes-header-bar">
      <div class="runtimes-summary">
        <div class="runtimes-summary-top">
          <h2 class="card-title" id="saves-heading" tabindex="-1">${tx('Coming from LarpCity?')}</h2>
        </div>
        <p class="runtime-detail">${tx('Save destination')} <bdi dir="ltr" class="mod-path">${esc(dataDir)}</bdi></p>
        <p class="runtime-detail">${tx('Bring your story saves over. Your current VODKA saves are backed up first, never deleted.')}</p>
      </div>
      <div class="runtimes-top-actions">
        <button type="button" class="btn sm" id="saves-browse" data-action="saves-browse">${icons.folder}<span>${tx('Pick folder')}</span></button>
      </div>
    </section>
    <section class="card" aria-label="${tx('LarpCity saves')}">${rows}</section>`
}

function renderSetup(): string {
  const problems = setupChecks.filter(c => c.status === 'bad' || c.status === 'warn')
  const fixable = setupChecks.filter(isBulkSetupFix)
  const needsAdmin = fixable.some(c => c.admin)
  const list = setupChecks.length
    ? setupChecks.map(renderSetupRow).join('')
    : `<div class="empty-state">${setupLoading ? t('Checking your PC…') : t('Press Recheck to check your PC.')}</div>`
  return `
    <div class="runtimes-stack">
      <section class="runtimes-header-bar">
        <div class="runtimes-summary">
          <div class="runtimes-summary-top">
            <span class="card-title">${tx('PC Setup')}</span>
            <span class="readiness-pill">
              <span class="dot ${problems.length ? 'warn' : setupChecks.length ? 'ok' : 'hollow'}"></span>
              <span>${setupLoading ? t('Checking…') : problems.length ? t('{0} to look at', problems.length) : setupChecks.length ? t('Checks complete') : t('Not checked')}</span>
            </span>
          </div>
          <p class="runtime-detail">${needsAdmin ? tx('Some fixes ask for administrator approval once. ') : ''}${tx('Nothing changes until you press a button.')}</p>
        </div>
        <div class="runtimes-top-actions">
          <button type="button" class="btn sm" id="setup-recheck" data-action="setup-recheck"${setupLoading ? ' disabled' : ''}>${icons.refresh}<span>${tx('Recheck')}</span></button>
          <button type="button" class="btn primary" id="setup-apply-all" data-action="setup-apply-all"${!fixable.length || setupBusy || setupLoading ? ' disabled' : ''}>
            ${icons.check}<span>${fixable.length ? t('Apply all recommended ({0})', fixable.length) : t('No automatic fixes')}</span>
          </button>
        </div>
      </section>
      <section class="card" aria-label="${tx('PC checks')}">${list}</section>
      ${renderSaves()}
    </div>`
}

function focusPath(key: string): void {
  const input = el('path-' + key)
  input?.focus({ preventScroll: true })
  input?.closest('.setting-row')?.scrollIntoView({ block: 'center' })
}

// A second click while "Copied" is showing must restore the original label, not "Copied".
function flashCopied(button: HTMLButtonElement, ms: number): void {
  const active = copyFeedback.get(button)
  if (active) window.clearTimeout(active.timer)
  const html = active?.html ?? button.innerHTML
  button.innerHTML = `${icons.check}<span>${tx('Copied')}</span>`
  const timer = window.setTimeout(() => {
    button.innerHTML = html
    copyFeedback.delete(button)
  }, ms)
  copyFeedback.set(button, { html, timer })
}

function selectTab(next: Tab, focus = false): void {
  if (tab !== next) {
    tab = next
    if (tab === 'Mods') mods = undefined
    if (notice && !notice.error) setNotice()
    renderPane()
    const canvas = el('canvas')
    if (canvas) canvas.scrollTop = 0
    if (tab === 'Settings' || tab === 'Play') void refreshSettings()
    if (tab === 'Runtimes' && !runtimeBusy) void refreshRuntimes()
    if (tab === 'Setup') void refreshSetup()
    if (tab === 'Mods') void refreshMods()
  }
  if (focus) el('tab-' + next)?.focus()
}

/* ============================================================================
 * Named Actions
 * ============================================================================ */

async function runAction(name: string, triggerBtn?: HTMLButtonElement): Promise<void> {
  switch (name) {
    case 'mods-refresh':
      await refreshMods()
      break
    case 'mods-open':
      await invoke('open_mods_folder', { config, kind: triggerBtn?.dataset.folder })
      break
    case 'mods-clear':
    case 'mods-browse':
      await changeMods(() => chooseModFolder(name === 'mods-clear'))
      break
    case 'dismiss-shader-result':
      shaderResult = undefined
      updateShaderDrawer()
      break
    case 'dismiss-notice':
      setNotice()
      break
    case 'notice-open-setup':
      capturingBind = null
      selectTab('Setup', true)
      break
    case 'notice-open-runtimes':
      capturingBind = null
      selectTab('Runtimes', true)
      el('package-agility')?.scrollIntoView({ block: 'nearest' })
      break
    case 'notice-pick-game':
      if (capturingBind) {
        capturingBind = null
        drawSettingsTabContent()
      }
      await pickPath('gameDir')
      break
    case 'notice-open-graphics':
      capturingBind = null
      settingsTab = 'graphics'
      if (tab === 'Settings') drawSettingsTabContent()
      else selectTab('Settings')
      el('category-graphics')?.focus()
      break
    case 'hero-play':
    case 'topbar-launch':
      if (process?.active) await stopProcess()
      else await launchProcess('play')
      break
    case 'stop-process':
      await stopProcess()
      break
    case 'rail-status':
      if (process?.active || process?.failed) selectTab('Console')
      else selectTab('Play')
      break
    case 'open-palette':
      setPaletteOpen(!paletteOpen)
      break
    case 'close-palette':
      setPaletteOpen(false)
      break
    case 'win-min':
      await getCurrentWindow().minimize()
      break
    case 'win-max':
      await getCurrentWindow().toggleMaximize()
      await syncWindowMaxState()
      break
    case 'win-close':
      if (!updateLocksClose()) await getCurrentWindow().close()
      break
    case 'palette-reset': {
      const activePreset = detectActivePreset(config.theme)
      const custom = hasCustomTokenOverrides(config.theme)
      config.theme = custom ? buildThemeForPreset(activePreset) : buildThemeForPreset('ember')
      applyThemeToDocument(config.theme)
      drawPaletteDrawer()
      updatePaletteTrigger()
      await saveConfig()
      break
    }
    case 'palette-copy': {
      const css = formatCssTokensSnippet(config.theme)
      await navigator.clipboard.writeText(css)
      if (triggerBtn) flashCopied(triggerBtn, 1600)
      break
    }
    case 'clear-search': {
      search = ''
      const inp = el<HTMLInputElement>('setting-search')
      if (inp) {
        inp.value = ''
        inp.focus()
      }
      drawSettingsTabContent()
      break
    }
    case 'apply-best-preset':
      applyBestPreset()
      break
    case 'install-dlss-fg': {
      const stack = dlssFgStackState()
      const toInstall = stack.missingIds.length ? stack.missingIds : ['streamline', 'mfg']
      await installRuntimeIds(toInstall)
      if (isNvidiaGpu()) {
        applyBestPreset()
      }
      break
    }
    case 'reload-settings':
      await refreshSettings(true)
      break
    case 'reload-bindings':
      capturingBind = null
      await refreshBindings(true)
      break
    case 'reset-tab':
      await resetActiveSettingsTab()
      break
    case 'refresh-runtimes':
      await refreshRuntimes()
      break
    case 'copy-runtime-dir': {
      const dir = larpRootDir()
      if (!dir) break
      await navigator.clipboard.writeText(dir)
      setNotice(t('Copied runtime directory path.'))
      break
    }
    case 'jump-latest': {
      setAutoScroll(true)
      el('log-console')?.focus()
      break
    }
    case 'copy-logs': {
      const visible = filteredLogs()
      if (!visible.length) break
      await navigator.clipboard.writeText(visible.map(formatPlainLog).join(''))
      if (triggerBtn) flashCopied(triggerBtn, 1400)
      break
    }
    case 'clear-logs':
      logLines = []
      updateConsoleFilterCounts()
      appendConsoleLines([], true)
      setNotice()
      break
    case 'open-cache': {
      if (updateInstalling) return
      const revision = updateRevision
      if (cacheEdit && !cacheEdit.saved) void changePath('cacheDir', cacheEdit.value.trim())
      const edit = cacheEdit
      if (edit) {
        const saved = await edit.saved
        if (cacheEdit !== edit || revision !== updateRevision || updateInstalling) return
        cacheEdit = undefined
        if (!saved || config.paths.cacheDir !== edit.value) return
      } else if (cacheWrite) {
        try { await cacheWrite.done } catch { return }
        await refreshReady()
        if (pathStates.cacheDir.state !== 'ok') return
        if (cacheEdit || revision !== updateRevision || updateInstalling) return
      }
      if (triggerBtn?.isConnected === false) return
      await invoke<void>('open_cache', { path: config.paths.cacheDir })
      break
    }
    case 'open-logs':
      await invoke<void>('open_logs')
      break
    case 'open-link':
      await invoke<void>('open_link', { name: triggerBtn?.dataset.link ?? '' })
      break
    case 'setup-recheck':
      setupResults = {}
      await refreshSetup()
      break
    case 'setup-pagefile':
      if (setupChecks.some(c => c.id === 'pagefile' && c.fix)) {
        const ok = await applySetupFix('pagefile')
        await refreshSetup()
        setNotice(setupResults.pagefile, !ok)
      }
      break
    case 'setup-fix': {
      const id = triggerBtn?.dataset.fix ?? ''
      if (id) {
        await applySetupFix(id)
        await refreshSetup()
      }
      break
    }
    case 'setup-apply-all':
      await applyAllSetupFixes()
      break
    case 'show-saves':
      if (pathStates.dataDir.state !== 'ok') {
        focusPath('dataDir')
      } else {
        selectTab('Setup')
        el('saves-heading')?.focus()
        el('saves-heading')?.scrollIntoView({ block: 'start' })
      }
      break
    case 'saves-browse': {
      const chosen = await open({ title: t('Select your LarpCity folder'), directory: true, multiple: false })
      if (typeof chosen === 'string') {
        savesExtra = chosen
        saveSources = null
        if (tab === 'Setup') renderPane()
        await refreshSaveSources()
      }
      break
    }
    case 'saves-import': {
      const source = triggerBtn?.dataset.source ?? ''
      const dataDir = triggerBtn?.dataset.destination
      if (!dataDir || dataDir !== config.paths.dataDir || setupBusy || !saveSources?.some(src => src.dataDir === source)) break
      const resultKey = 'saves:' + JSON.stringify([dataDir, source])
      setupBusy = 'saves'
      renderPane()
      try {
        setupResults[resultKey] = await invoke<string>('import_saves', { source, dataDir })
      } catch (error) {
        setupResults[resultKey] = String(error)
      } finally {
        setupBusy = null
        renderPane()
      }
      break
    }
    case 'previous-versions':
      await showPreviousVersions()
      break
    case 'check-update':
      await checkForUpdates(true)
      break
    case 'install-update':
      await installUpdate()
      break
    case 'dismiss-update':
      updateDismissed = true
      drawUpdateUi()
      break
  }
}

/* ============================================================================
 * Auto-Updater (GitHub Releases, git.gtahub.st mirror)
 * ============================================================================ */

// Lock the editable regions, keeping the progress banner and window buttons
// available. A picker opened before the lock may return even after a failed
// update. Its result belongs to the previous revision and must be discarded.
function setUpdateEditingLocked(locked: boolean): void {
  updateInstalling = locked
  if (locked) {
    updateRevision++
    cacheEdit = undefined
    const cache = el<HTMLInputElement>('path-cacheDir')
    if (cache) cache.value = cache.title = config.paths.cacheDir
    capturingBind = null
  }
  for (const region of document.querySelectorAll<HTMLElement>('.rail, .page-head, #pane, .actionbar, #palette-drawer')) {
    region.inert = locked
  }
}

function updateLocksClose(): boolean {
  return updateInstalling && (updateProgress?.stage === 'installing' || updateProgress?.stage === 'restarting')
}

function drawUpdateUi(): void {
  const close = document.querySelector<HTMLButtonElement>('[data-action="win-close"]')
  if (close) close.disabled = updateLocksClose()
  const version = boot?.appVersion || '0.2.0'
  const railBtn = el<HTMLButtonElement>('rail-update-btn')
  if (railBtn) {
    railBtn.disabled = updateChecking || updateInstalling
    railBtn.classList.toggle('has-update', Boolean(updateInfo?.updateAvailable))
    if (updateInstalling) {
      railBtn.innerHTML = `<span class="dot live"></span><span class="rail-update-label">${tx('Updating…')}</span>`
    } else if (updateChecking) {
      railBtn.innerHTML = `<span class="rail-update-ver">v${esc(version)}</span><span class="rail-update-label">${tx('Checking…')}</span>`
    } else if (updateInfo?.updateAvailable) {
      railBtn.innerHTML = `<span class="dot live"></span><span class="rail-update-label">${tx('Update v{0}', updateInfo.latestVersion)}</span>`
      railBtn.title = t('VODKA v{0} is available — click to install', updateInfo.latestVersion)
    } else {
      railBtn.innerHTML = `<span class="rail-update-ver">v${esc(version)}</span><span class="rail-update-label">${tx('Check updates')}</span>`
      railBtn.title = t('VODKA v{0} — check for updates (GitHub, mirror git.gtahub.st)', version)
    }
  }

  const banner = el('update-banner')
  if (!banner) return
  const show = updateInstalling || (Boolean(updateInfo?.updateAvailable) && !updateDismissed)
  banner.hidden = !show
  if (!show) return

  if (updateInstalling) {
    const p = updateProgress
    const msg = p?.message ? backendText(p.message) : t('Preparing update…')
    const hasTotal = p?.total != null && p.total > 0
    const pct = hasTotal ? Math.min(100, Math.round((p!.bytes / p!.total!) * 100)) : null
    const detail =
      p?.stage === 'downloading' && hasTotal
        ? `${formatBytes(p.bytes)} / ${formatBytes(p.total!)} (${pct}%)`
        : p?.stage === 'downloading' && p.bytes > 0
          ? formatBytes(p.bytes)
          : ''
    banner.innerHTML = `
      <div class="update-banner-head">
        <div class="update-banner-copy">
          <strong>${esc(msg)}</strong>
          ${detail ? `<small>${esc(detail)}</small>` : ''}
        </div>
      </div>
      <div class="update-banner-track${pct == null ? ' indeterminate' : ''}">
        <div class="update-banner-fill" style="width:${pct ?? 35}%"></div>
      </div>`
    return
  }

  if (updateInfo?.updateAvailable) {
    const sizeText = updateInfo.assetSize ? ` · ${formatBytes(updateInfo.assetSize)}` : ''
    const busy = isBusyProcess() || runtimeBusy || modsBusy || !!setupBusy
    banner.innerHTML = `
      <div class="update-banner-head">
        <div class="update-banner-copy">
          <strong>${tx('VODKA v{0} is available', updateInfo.latestVersion)}</strong>
          <small>${tx('Installed v{0}{1} · Verified with SHA-256 from {2}', updateInfo.currentVersion, sizeText, updateInfo.source ?? 'GitHub')}</small>
        </div>
        <div class="update-banner-actions">
          <button type="button" class="btn sm ghost" data-action="dismiss-update">${tx('Later')}</button>
          <button type="button" class="btn sm primary" data-action="install-update"${busy ? ' disabled' : ''}>
            <span>${tx('Update & Restart')}</span>
          </button>
        </div>
      </div>`
  }
}

async function checkForUpdates(manual: boolean): Promise<void> {
  if (updateChecking || updateInstalling) return
  if (manual && updateInfo?.updateAvailable && updateDismissed) {
    updateDismissed = false
    drawUpdateUi()
    return
  }
  updateChecking = true
  drawUpdateUi()
  try {
    const info = await invoke<UpdateInfo>('check_update')
    updateInfo = info
    if (info.updateAvailable) {
      updateDismissed = false
    } else if (manual) {
      setNotice(t('VODKA v{0} is up to date.', info.currentVersion))
    }
  } catch (error) {
    if (manual) setNotice(error, true)
  } finally {
    updateChecking = false
    drawUpdateUi()
  }
}

// Fetch only on request. Keep the selected tag local to this dialog, separate
// from the latest-version banner and any in-flight startup update check.
async function showPreviousVersions(): Promise<void> {
  if (updateInstalling || modsBusy || setupBusy || document.querySelector('dialog.version-picker')) return
  const dialog = document.createElement('dialog')
  dialog.className = 'version-picker'
  dialog.setAttribute('aria-labelledby', 'version-title')
  dialog.innerHTML = `
    <h2 id="version-title">${tx('Previous versions')}</h2>
    <p role="status">${tx('Loading versions…')}</p>
    <div class="select-wrap" hidden>
      <select class="select-native" aria-label="${tx('Choose a version')}"></select>
      <span class="select-chevron">${icons.chevron}</span>
    </div>
    <div class="version-actions">
      <button class="btn" type="button" autofocus>${tx('Cancel')}</button>
      <button class="btn primary" type="button" hidden disabled>${tx('Roll back')}</button>
    </div>`
  const title = dialog.querySelector('h2')!
  const status = dialog.querySelector('p')!
  const picker = dialog.querySelector('select')!
  const [cancel, next] = dialog.querySelectorAll('button')
  dialog.onkeydown = event => {
    if (event.repeat && (event.key === 'Enter' || event.key === ' ')) event.preventDefault()
  }
  cancel.onclick = () => dialog.close()
  dialog.onclose = () => dialog.remove()
  app.append(dialog)
  dialog.showModal()
  try {
    const versions = await invoke<UpdateInfo[]>('previous_releases')
    if (!dialog.open) return
    if (!versions.length) {
      status.textContent = t('No older versions available.')
      return
    }
    status.textContent = t('Choose a version')
    picker.add(new Option(t('Choose a version'), '', true, true))
    for (const { latestVersion, assetSize } of versions) {
      const size = assetSize ? ' · ' + formatBytes(assetSize) : ''
      const option = new Option('v' + latestVersion + size, latestVersion)
      option.dir = 'ltr'
      picker.add(option)
    }
    picker.parentElement!.hidden = next.hidden = false
    picker.onchange = () => { next.disabled = !picker.value }
    picker.focus()
    next.onclick = () => {
      const version = picker.value
      if (!versions.some(v => v.latestVersion === version)) return
      title.textContent = t('Install VODKA v{0}?', version)
      status.textContent = t('This replaces VODKA and its launcher. Your game and saves stay in place. Older versions may ignore newer settings.')
      picker.parentElement!.hidden = true
      next.textContent = t('Install and restart')
      cancel.focus()
      next.onclick = event => {
        // A double-click on Roll back must not approve the replacement.
        if (!dialog.open || event.detail > 1) return
        dialog.close()
        void installUpdate('v' + version)
      }
    }
  } catch {
    status.textContent = t('Could not load previous versions. Check your connection and try again.')
  }
}

async function installUpdate(version?: string): Promise<void> {
  if (updateInstalling || modsBusy || setupBusy) return
  if (isBusyProcess()) {
    setNotice(t('Stop VODKA before installing an update.'), true)
    return
  }
  if (runtimeBusy) {
    setNotice(t('Wait for runtime installation to finish before updating.'), true)
    return
  }
  setUpdateEditingLocked(true)
  updateDismissed = false
  updateProgress = { stage: 'checking', message: 'Starting update…', bytes: 0, total: null }
  updateChrome()
  try {
    await flushPendingWrites()
    await invoke<UpdateInfo>('install_update', { larpExe: config.paths.larpExe, version: version ?? null })
  } catch (error) {
    setUpdateEditingLocked(false)
    updateProgress = undefined
    setNotice(error, true)
    updateChrome()
  }
}

/* ============================================================================
 * Event Delegation & Keyboard Navigation
 * ============================================================================ */

function wireEvents(): void {
  app.addEventListener('click', async event => {
    const target = event.target as HTMLElement

    if (target.id === 'drawer-backdrop') {
      setPaletteOpen(false)
      return
    }

    const button = target.closest<HTMLButtonElement>('button')
    if (!button || (updateInstalling && !button.closest('.win-controls'))) return

    try {
      if (button.dataset.uiScale) {
        writeUiScale(button.dataset.uiScale)
        for (const b of document.querySelectorAll<HTMLButtonElement>('[data-ui-scale]')) {
          const selected = b.dataset.uiScale === button.dataset.uiScale
          b.setAttribute('aria-checked', String(selected))
          b.tabIndex = selected ? 0 : -1
        }
        await applyUiScale()
        return
      } else if (button.dataset.kbCancel) {
        capturingBind = null
        drawSettingsTabContent()
        return
      } else if (button.dataset.kbBindEsc) {
        commitCapturedKey('Esc')
        return
      } else if (button.dataset.kbCapture) {
        const action = button.dataset.kbCapture
        const index = button.dataset.kbIndex !== undefined ? Number.parseInt(button.dataset.kbIndex, 10) : null
        capturingBind = { action, index: Number.isNaN(index as number) ? null : index }
        drawSettingsTabContent()
        return
      } else if (button.dataset.kbRemove && button.dataset.kbIndex !== undefined && bindingsState) {
        const action = button.dataset.kbRemove
        const idx = Number.parseInt(button.dataset.kbIndex, 10)
        const list = [...(bindingsState.keys[action] ?? [])]
        if (idx >= 0 && idx < list.length) {
          list.splice(idx, 1)
          bindingsState.keys[action] = list
          drawSettingsTabContent()
          el(`bind-${action}-add`)?.focus({ preventScroll: true })
          void persistBindings(t('Keybind removed'))
        }
        return
      } else if (button.dataset.kbSprint && bindingsState) {
        bindingsState.sprintMode = button.dataset.kbSprint as SprintMode
        drawSettingsTabContent()
        void persistBindings(t('Sprint mode saved'))
        return
      } else if (button.dataset.kbPrompts && bindingsState) {
        bindingsState.prompts = button.dataset.kbPrompts as PromptStyle
        drawSettingsTabContent()
        void persistBindings(t('Button prompts saved'))
        return
      } else if (button.dataset.kbAutocenter && bindingsState) {
        bindingsState.vehicleAutoCenter = button.dataset.kbAutocenter as AutoCenterMode
        drawSettingsTabContent()
        void persistBindings(t('Vehicle auto-center saved'))
        return
      } else if (button.dataset.jumpSettings) {
        capturingBind = null
        settingsTab = button.dataset.jumpSettings as SettingsTab
        selectTab('Settings')
        if (button.dataset.focusPath) focusPath(button.dataset.focusPath)
        else el('category-' + settingsTab)?.focus()
      } else if (button.dataset.tab) {
        capturingBind = null
        selectTab(button.dataset.tab as Tab, button.getAttribute('role') !== 'tab')
      } else if (button.dataset.settingsTab) {
        capturingBind = null
        settingsTab = button.dataset.settingsTab as SettingsTab
        drawSettingsTabContent()
        const canvas = el('canvas')
        if (canvas) canvas.scrollTop = 0
      } else if (button.dataset.action) {
        await runAction(button.dataset.action, button)
      } else if (button.dataset.pick) {
        await pickPath(button.dataset.pick as keyof Paths | 'mfgUnlocker')
      } else if (button.dataset.clearPath) {
        await changePath(button.dataset.clearPath as keyof Paths | 'mfgUnlocker', '')
      } else if (button.dataset.process) {
        await launchProcess(button.dataset.process as ProcessKind)
      } else if (button.dataset.runtime) {
        await runRuntimeAction(button.dataset.runtime, button.dataset.package)
      } else if (button.dataset.openRuntimeFolder !== undefined) {
        await openRuntimeFolderDialog(button.dataset.openRuntimeFolder)
      } else if (button.dataset.segKind && button.dataset.segKey && button.dataset.segValue !== undefined) {
        const kind = button.dataset.segKind
        const key = button.dataset.segKey
        const val = button.dataset.segValue
        if (kind === 'setting') {
          saveTitleSetting(key, val)
          refreshSettingsViewPreservingFocus()
        } else {
          setLaunchOptionValue(key as keyof LaunchOptions, val)
        }
      } else if (button.dataset.revertKind && button.dataset.revertKey) {
        const kind = button.dataset.revertKind
        const key = button.dataset.revertKey
        if (kind === 'setting') {
          saveTitleSetting(key, 'default')
          refreshSettingsViewPreservingFocus()
        } else if (key === 'mfgUnlocker') {
          await changePath('mfgUnlocker', '')
        } else {
          const defVal = boot.defaultLaunch[key as keyof LaunchOptions]
          setLaunchOptionValue(key as keyof LaunchOptions, defVal)
        }
      } else if (button.dataset.logFilter) {
        logFilter = button.dataset.logFilter as LogFilter
        for (const b of document.querySelectorAll<HTMLButtonElement>('[data-log-filter]')) {
          const selected = b.dataset.logFilter === logFilter
          b.setAttribute('aria-checked', String(selected))
          b.tabIndex = selected ? 0 : -1
        }
        appendConsoleLines(logLines, true)
      } else if (button.dataset.preset) {
        const nextPreset = button.dataset.preset as PresetId
        config.theme = buildThemeForPreset(nextPreset)
        applyThemeToDocument(config.theme)
        drawPaletteDrawer()
        updatePaletteTrigger()
        await saveConfig()
      }
    } catch (error) {
      setNotice(error, true)
    }
  })

  app.addEventListener('change', event => {
    if (updateInstalling) return
    const target = event.target as HTMLInputElement | HTMLSelectElement
    if (target.dataset.mod && target instanceof HTMLInputElement) {
      const action: ModChange = JSON.parse(decodeURIComponent(target.dataset.mod))
      const checked = target.checked
      void changeMods(() => setMod(action, checked))
    } else if (target.dataset.autoscroll && target instanceof HTMLInputElement) {
      setAutoScroll(target.checked)
    } else if (target.dataset.launcherLanguage) {
      void changeLanguage(target.value).catch(error => setNotice(error, true))
    } else if (target.dataset.path) {
      void changePath(target.dataset.path as keyof Paths | 'mfgUnlocker', target.value.trim())
    } else if (target.dataset.titleSwitch && target instanceof HTMLInputElement) {
      const key = target.dataset.titleSwitch
      const off = titleSwitchOff[key]
      if (off) {
        saveTitleSetting(key, target.checked ? 'on' : off)
        refreshSettingsViewPreservingFocus()
      }
    } else if (target.dataset.setting) {
      saveTitleSetting(target.dataset.setting, target.value)
      refreshSettingsViewPreservingFocus()
    } else if (target.dataset.option) {
      handleLaunchInput(target, target.dataset.option as keyof LaunchOptions)
    } else if (target.dataset.kbBool && bindingsState) {
      const key = target.dataset.kbBool as
        | 'nativeAim'
        | 'invertY'
        | 'menuMouse'
        | 'keyboardDriving'
        | 'nativeActions'
        | 'autoPadLayout'
        | 'wheelWeaponSwitch'
      bindingsState[key] = (target as HTMLInputElement).checked
      void persistBindings(t('Saved'))
    } else if (target.dataset.kbNum && bindingsState) {
      const key = target.dataset.kbNum as 'aimSensitivity' | 'sensitivity'
      const parsed = Number.parseFloat(target.value)
      if (Number.isFinite(parsed) && parsed > 0) {
        bindingsState[key] =
          key === 'aimSensitivity'
            ? Math.min(0.05, Math.max(0.00005, parsed))
            : Math.min(5, Math.max(0.005, parsed))
        // Update in place: rebuilding the tab here drops the focus Tab is about to move.
        target.value = String(bindingsState[key])
        const range = document.querySelector<HTMLInputElement>(`input[data-kb-range="${key}"]`)
        if (range) {
          const min = Number.parseFloat(range.min)
          const max = Number.parseFloat(range.max)
          const shown = Math.min(max, Math.max(min, bindingsState[key]))
          range.value = String(shown)
          range.style.setProperty('--fill', `${((shown - min) / (max - min)) * 100}%`)
        }
        void persistBindings(t('Sensitivity saved'))
      } else {
        target.value = String(bindingsState[key])
      }
    } else if (target.dataset.swatchHex) {
      const token = target.dataset.swatchHex
      if (!isValidHex(target.value)) {
        const resolved = resolveEffectiveTokens(config.theme)
        target.value = resolved[token]
        target.removeAttribute('aria-invalid')
      }
    }
  })

  app.addEventListener('input', event => {
    if (updateInstalling) return
    const target = event.target as HTMLInputElement

    if (target.dataset.path === 'cacheDir') {
      // Invalidate older checks as soon as typing resumes, before the next blur.
      cacheEdit = { value: target.value }
    } else if (target.id === 'setting-search') {
      if (!search.trim()) untestedOpen = !!el<HTMLDetailsElement>('advanced-disclosure')?.open
      search = target.value
      drawSettingsTabContent()
    } else if (target.dataset.slider) {
      const key = target.dataset.slider
      const idx = Number.parseInt(target.value, 10)
      if (key === 'upscaler_sharpening') {
        const steps = ['off', '0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9', '1']
        saveTitleSetting(key, steps[idx] ?? 'default', undefined, 180)
        syncSliderInPlace(key)
      } else if (key === 'first_person_fov') {
        saveTitleSetting(key, fovSetting(definitions.get(key)?.choices ?? [], idx), undefined, 180)
        syncSliderInPlace(key)
      } else if (key === 'gamma') {
        saveTitleSetting(key, String(idx), undefined, 180)
        syncSliderInPlace(key)
      }
    } else if (target.dataset.kbRange && bindingsState) {
      const key = target.dataset.kbRange as 'aimSensitivity' | 'sensitivity'
      const parsed = Number.parseFloat(target.value)
      if (Number.isFinite(parsed) && parsed > 0) {
        bindingsState[key] = parsed
        const min = Number.parseFloat(target.min)
        const max = Number.parseFloat(target.max)
        const pct = Math.max(0, Math.min(100, ((parsed - min) / (max - min)) * 100))
        target.style.setProperty('--fill', `${pct}%`)
        const numInput = document.querySelector<HTMLInputElement>(`input[data-kb-num="${key}"]`)
        if (numInput) numInput.value = String(parsed)
        scheduleBindingsSave(t('Sensitivity saved'))
      }
    } else if (target.dataset.swatchPicker) {
      const key = target.dataset.swatchPicker
      const isCore = CORE_TOKEN_KEYS.includes(key as (typeof CORE_TOKEN_KEYS)[number])
      applyTokenColorChange(key, target.value, isCore)
    } else if (target.dataset.swatchHex) {
      const key = target.dataset.swatchHex
      if (isValidHex(target.value)) {
        const isCore = CORE_TOKEN_KEYS.includes(key as (typeof CORE_TOKEN_KEYS)[number])
        applyTokenColorChange(key, target.value, isCore)
      } else {
        target.setAttribute('aria-invalid', 'true')
      }
    }
  })

  app.addEventListener(
    'toggle',
    event => {
      const target = event.target as HTMLElement
      if (target.id === 'palette-tokens-disclosure') {
        tokensOpen = (target as HTMLDetailsElement).open
      } else if (target.id === 'advanced-disclosure') {
        untestedOpen = (target as HTMLDetailsElement).open
      } else if (target.id === 'kb-look-disclosure') {
        lookKeysOpen = (target as HTMLDetailsElement).open
      }
    },
    true,
  )

  document.addEventListener(
    'keydown',
    event => {
      capturedButton = null
      if (updateInstalling || (event.target instanceof Element && event.target.closest('dialog.version-picker'))) return
      if (capturingBind) {
        if (event.key !== 'Escape' && event.target instanceof Element && event.target.closest('#notice button')) return
        event.preventDefault()
        event.stopPropagation()
        if (event.key === 'Escape') {
          capturingBind = null
          drawSettingsTabContent()
          return
        }
        const token = domKeyToToken(event)
        if (token) commitCapturedKey(token)
        return
      }
      if (paletteOpen) {
        if (event.key === 'Escape') {
          event.preventDefault()
          setPaletteOpen(false)
        }
        return
      }

      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault()
        settingsTab = 'advanced'
        if (tab !== 'Settings') selectTab('Settings')
        else drawSettingsTabContent()
        el<HTMLInputElement>('setting-search')?.focus()
        return
      }

      if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return
      const current = event.target
      if (!(current instanceof HTMLButtonElement)) return
      const group = current.closest('[role="tablist"], [role="radiogroup"]')
      if (!group) return
      const items = [...group.querySelectorAll<HTMLButtonElement>('button:not(:disabled)')]
      const next = navigationIndex(event.key, items.indexOf(current), items.length, document.documentElement.dir === 'rtl')
      if (next === null) return
      event.preventDefault()
      if (items[next] !== current) {
        items[next].focus()
        items[next].click()
      }
    },
    true,
  )

  document.addEventListener(
    'mousedown',
    event => {
      capturedButton = null
      if (!capturingBind) return
      const target = event.target as HTMLElement | null
      if (target?.closest('[data-kb-cancel], [data-kb-bind-esc], #notice button')) return
      event.preventDefault()
      event.stopPropagation()
      const token = mouseButtonToToken(event.button)
      if (token) {
        capturedButton = event.button
        commitCapturedKey(token)
      }
    },
    true,
  )

  // Capture completes on mousedown. Its follow-up events must not activate
  // whichever control appears under the pointer after the row is redrawn.
  for (const type of ['click', 'auxclick', 'contextmenu'] as const) {
    document.addEventListener(type, event => {
      if (capturedButton === event.button && (event.detail > 0 || type === 'contextmenu')) {
        event.preventDefault()
        event.stopPropagation()
      } else if (capturingBind && type === 'contextmenu') {
        event.preventDefault()
      }
    }, true)
  }

  document.addEventListener(
    'wheel',
    event => {
      if (!capturingBind || event.deltaY === 0) return
      if (event.target instanceof Element && event.target.closest('#notice button')) return
      event.preventDefault()
      event.stopPropagation()
      commitCapturedKey(event.deltaY < 0 ? 'WheelUp' : 'WheelDown')
    },
    { capture: true, passive: false },
  )

  window.addEventListener('focus', () => {
    if (tab === 'Mods') void refreshMods()
    void refreshSettings()
  })

  window.setInterval(() => {
    if (!document.hidden && (tab === 'Settings' || tab === 'Play')) {
      void refreshSettings()
    }
  }, 2500)

  window.setInterval(() => {
    if (!process?.active || !telemetry.startedAt) return
    updateTopbarLiveChip()
    updateHeroLiveReadout()
    updateShaderDrawer()
    const statusText = el('rail-status-text')
    if (statusText && process.kind === 'play') {
      statusText.textContent = t('Running · {0}', formatDuration(Date.now() - telemetry.startedAt))
    }
  }, 1000)
}

/* ============================================================================
 * Shell Bootstrap
 * ============================================================================ */

/* ============================================================================
 * UI Scale: the whole page zooms with the window (like a console launcher), so a
 * maximized window on a big screen gets bigger type and controls instead of empty
 * space. Design size 1040x700 = 100 %. A fixed scale can be picked in Appearance.
 * ============================================================================ */

const UI_SCALE_KEY = 'vodka.uiScale'
const UI_SCALE_CHOICES: [string, string][] = [
  ['auto', 'Auto'],
  ['0.9', '90%'],
  ['1', '100%'],
  ['1.15', '115%'],
  ['1.3', '130%'],
]
let appliedZoom = 0

function readUiScale(): string {
  try {
    const value = localStorage.getItem(UI_SCALE_KEY)
    return value && UI_SCALE_CHOICES.some(([v]) => v === value) ? value : 'auto'
  } catch {
    return 'auto'
  }
}

function writeUiScale(value: string): void {
  try {
    localStorage.setItem(UI_SCALE_KEY, value)
  } catch {
    // storage unavailable: the choice lasts for this session only
  }
}

async function autoUiZoom(): Promise<number> {
  try {
    const win = getCurrentWindow()
    const [size, factor] = await Promise.all([win.innerSize(), win.scaleFactor()])
    const fit = Math.min(size.width / factor / 1040, size.height / factor / 700)
    return Math.min(1.5, Math.max(0.85, Math.round(fit * 20) / 20))
  } catch {
    return 1
  }
}

async function applyUiScale(): Promise<void> {
  const pref = readUiScale()
  const zoom = pref === 'auto' ? await autoUiZoom() : Number(pref)
  if (!Number.isFinite(zoom) || Math.abs(zoom - appliedZoom) < 0.001) return
  appliedZoom = zoom
  try {
    await getCurrentWebview().setZoom(zoom)
  } catch {
    // outside Tauri (vite dev in a browser): CSS zoom is close enough
    document.documentElement.style.zoom = String(zoom)
  }
}

function renderUiScaleControl(): string {
  const current = readUiScale()
  return renderChoices('ui-scale', 'size', 'Interface size', current, UI_SCALE_CHOICES.map(([value, label]) => ({ value, label })))
}

async function syncWindowMaxState(): Promise<void> {
  try {
    const maximized = await getCurrentWindow().isMaximized()
    const frame = el('app-frame')
    if (frame) frame.classList.toggle('is-maximized', maximized)
    const btn = el<HTMLButtonElement>('win-max-btn')
    if (btn) {
      btn.innerHTML = maximized ? icons.winRestore : icons.winMax
      btn.setAttribute('aria-label', maximized ? t('Restore window') : t('Maximize window'))
      btn.title = maximized ? t('Restore') : t('Maximize')
    }
  } catch {
    // Ignore when running outside Tauri window context
  }
}

function mountShell(): void {
  app.innerHTML = `
    <div class="app-frame" id="app-frame">
      <div class="titlebar" data-tauri-drag-region>
        <div class="win-controls" role="group" aria-label="${tx('Window controls')}">
          <button type="button" class="win-btn" data-action="win-min" title="${tx('Minimize')}" aria-label="${tx('Minimize window')}">${icons.winMin}</button>
          <button type="button" class="win-btn" id="win-max-btn" data-action="win-max" title="${tx('Maximize')}" aria-label="${tx('Maximize window')}">${icons.winMax}</button>
          <button type="button" class="win-btn close" data-action="win-close" title="${tx('Close')}" aria-label="${tx('Close window')}">${icons.winClose}</button>
        </div>
      </div>

      <div class="shell">
        <aside class="rail" aria-label="${tx('Launcher navigation')}">
          <div class="wordmark" data-tauri-drag-region aria-label="VODKA ${tx('by skuza')}">
            <span class="wordmark-name" data-tauri-drag-region>VODKA</span>
            <span class="wordmark-by" data-tauri-drag-region>${tx('by skuza')}</span>
          </div>
          <nav class="rail-nav" role="tablist" aria-orientation="vertical" aria-label="${tx('Primary views')}">
            ${TABS.map(
              item => `
              <button type="button" class="nav-item" id="tab-${item.id}" role="tab"
                data-tab="${item.id}" title="${tx(item.label)}" aria-controls="pane" aria-selected="${item.id === tab}">
                ${item.icon}
                <span class="nav-label">${tx(item.label)}</span>
                <span class="nav-meta">
                  ${item.id === 'Runtimes' ? '<span class="nav-pill" id="nav-badge-runtimes" hidden>0</span>' : ''}
                  ${item.id === 'Setup' ? '<span class="nav-pill" id="nav-badge-setup" hidden>0</span>' : ''}
                  ${item.id === 'Console' ? '<span class="dot live" id="nav-dot-console" hidden></span>' : ''}
                </span>
              </button>`,
            ).join('')}
          </nav>
          <div class="rail-footer">
            <div class="rail-links">
              <button type="button" class="rail-link fluxer" data-action="open-link" data-link="fluxer" title="${tx('Join the VODKA server on Fluxer')}">
                <span class="rail-link-icon">${icons.chat}</span>
                <span class="rail-link-text"><strong>${tx('Join Fluxer')}</strong><small>${tx('VODKA community')}</small></span>
              </button>
              <button type="button" class="rail-link kofi" data-action="open-link" data-link="kofi" title="${tx('Support VODKA on Ko-fi')}">
                <span class="rail-link-icon">${icons.kofi}</span>
                <span class="rail-link-text"><strong>${tx('Support VODKA')}</strong><small>${tx('Buy me a Ko-fi')}</small></span>
              </button>
            </div>
            <button type="button" class="rail-update-btn" id="rail-update-btn" data-action="check-update" title="${tx('Check for updates (GitHub, mirror git.gtahub.st)')}">
              <span class="rail-update-ver">v0.2.0</span>
              <span class="rail-update-label">${tx('Check updates')}</span>
            </button>
          </div>
        </aside>

        <div class="workspace">
          <main class="canvas" id="canvas">
            <div class="canvas-inner">
              <header class="page-head">
                <h1 class="page-title" id="topbar-title">${tx('Play')}</h1>
                <p class="page-meta" id="topbar-meta"></p>
              </header>
              <div class="update-banner" id="update-banner" role="region" aria-label="${tx('VODKA update')}" hidden></div>
              <div class="notice" id="notice" role="status" hidden></div>
              <div id="pane" role="tabpanel"></div>
            </div>
          </main>
        </div>
      </div>

      <footer class="actionbar">
        <button type="button" class="foot-status" data-action="rail-status" title="${tx('Show details')}">
          <span class="dot" id="rail-status-dot"></span>
          <span class="rail-status-text" id="rail-status-text" aria-live="polite">${tx('Initializing…')}</span>
          <span class="live-chip" id="topbar-live-chip" hidden>
            <span class="dot live"></span>
            <span class="live-chip-label" id="topbar-live-label"></span>
          </span>
        </button>
        <button type="button" class="btn text" data-process="shaders" disabled>
          ${icons.shaders}<span>${tx('Prepare Shaders')}</span>
        </button>
        <button type="button" class="btn primary btn-launch" id="topbar-launch" data-action="topbar-launch">
          ${icons.play}<span>${tx('Play')}</span>
        </button>
      </footer>
    </div>

    <div class="drawer-backdrop" id="drawer-backdrop"></div>
    <aside class="palette-drawer" id="palette-drawer" role="dialog" aria-modal="true" aria-label="${tx('Palette Studio')}" aria-hidden="true">
      <div class="drawer-head">
        <span class="drawer-head-title">${icons.palette}<span>${tx('Palette Studio')}</span></span>
        <button type="button" class="btn sm icon-only ghost" data-action="close-palette" aria-label="${tx('Close Palette Studio')}">${icons.close}</button>
      </div>
      <div class="drawer-body" id="palette-drawer-body"></div>
      <div class="drawer-foot">
        <button type="button" class="btn sm" id="palette-reset-btn" data-action="palette-reset">${tx('Reset')}</button>
        <button type="button" class="btn sm primary" data-action="palette-copy">${icons.copy}<span>${tx('Copy CSS Tokens')}</span></button>
      </div>
    </aside>`
}

async function changeLanguage(value: string): Promise<void> {
  const revision = updateRevision
  const scroll = el('canvas')?.scrollTop ?? 0
  const preference = await setLanguage(value, boot.systemLanguage)
  if (!preference || revision !== updateRevision) return
  config.language = preference
  saveFlashText = ''
  if (notice && !notice.error) notice = undefined
  paletteOpen = false
  mountShell()
  renderPane()
  renderNotice()
  updateSetupBadge()
  void syncWindowMaxState()
  const canvas = el('canvas')
  if (canvas) canvas.scrollTop = scroll
  el('launcher-language')?.focus({ preventScroll: true })
  void saveConfig().catch(() => { /* saveConfig already reports errors. */ })
}

async function main(): Promise<void> {
  boot = await invoke<Bootstrap>('bootstrap')
  config = boot.config
  await setLanguage(config.language, boot.systemLanguage).catch(() => setLanguage('en', null))
  mountShell()
  definitions = new Map(boot.definitions.map(def => [def.key, def]))

  await Promise.all([
    listen<ProcessStatus>('process-status', ({ payload }) => {
      const wasActive = !!process?.active
      process = payload
      if (tab === 'Mods' && wasActive !== process.active) renderPane()
      if (process.active && !wasActive) resetLiveMetrics(process.kind)
      if (!process.active) {
        stopping = false
        if (process.kind === 'shaders') {
          shaderStats.compileLimit = null
          shaderResult = { interrupted: process.cancelled || process.failed }
        }
        telemetry.startedAt = null
        if (process.failed && process.message) {
          const refined = refineFailureNotice(process)
          setNotice(refined.text, true, refined.actions)
        } else {
          setNotice(process.message, process.failed)
        }
        if (process.kind === 'play') {
          void refreshSettings()
          void refreshBindings()
        }
      }
      updateChrome()
    }),
    listen<LogLine[]>('process-log', ({ payload }) => {
      const ts = formatTimestamp()
      const currentKind = process?.kind
      const stamped: StoredLogLine[] = payload.map(line => {
        ingestLogMetrics(line)
        const looksShader =
          currentKind === 'shaders' ||
          /^(?:PROGRESS |programs\s+\d+|containers\s+\d+|DXIL\s+|replaced\s+\d+)/i.test(line.text.trim())
        return {
          ...line,
          category: looksShader ? 'shaders' : 'game',
          timestamp: ts,
        }
      })
      logLines.push(...stamped)
      if (logLines.length > MAX_LOG_LINES) {
        logLines.splice(0, logLines.length - MAX_LOG_LINES)
      }
      updateConsoleFilterCounts()
      if (tab === 'Console') appendConsoleLines(stamped)
    }),
    listen<RuntimeProgress>('runtime-progress', ({ payload }) => {
      runtimeProgress = payload
      updateTopbarLiveChip()
      if (tab === 'Runtimes') drawRuntimeProgress()
    }),
    listen<UpdateProgress>('update-progress', ({ payload }) => {
      updateProgress = payload
      drawUpdateUi()
    }),
  ])

  applyThemeToDocument(config.theme)
  wireEvents()
  renderPane()
  void syncWindowMaxState()
  void applyUiScale()
  window.addEventListener('resize', () => {
    void syncWindowMaxState()
    void applyUiScale()
  })

  if (boot.notice) {
    setNotice(boot.notice + '\n' + boot.configPath, true)
  }

  void refreshReady()
  void refreshSettings()
  void refreshBindings()
  if (config.paths.larpExe) {
    void refreshRuntimes(false)
  }
  drawUpdateUi()
  window.setTimeout(() => {
    void checkForUpdates(false)
  }, 1200)

  // Keep the Play checklist visible while recommendations load in the background.
  void refreshSetup()

  void detectHardware().catch(error => setNotice(error, true))
}

async function detectHardware(): Promise<void> {
  try {
    hardware = await invoke<Hardware>('hardware_info')
  } finally {
    hardwarePending = false
    if (tab === 'Play') {
      updateFactsBar()
      updateQuickGraphics()
    } else if (tab === 'Settings') {
      drawSettingsTabContent()
    } else if (tab === 'Runtimes') renderPane()
    updateChrome()
    const meta = el('topbar-meta')
    if (meta && tab === 'Play') meta.textContent = getTopbarSubtitle()
  }
}

void main().catch(error => {
  if (!el('notice')) mountShell()
  setNotice(error, true)
})
