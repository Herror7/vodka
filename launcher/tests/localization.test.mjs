import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { registerHooks } from 'node:module'
import test from 'node:test'
import { runInNewContext } from 'node:vm'
import ts from 'typescript'
import { launcherScript, modules, statements } from './launcher-source.mjs'
import {
  launchFields, dualsenseFields, advancedEngineFields, graphicsTabFields, friendlyDescriptions, allowsNative, renderDimensions, segmentedTitleControls,
  advancedGroups, runtimeHighlights, keybindGroups, sprintModeOptions, promptStyleOptions, autoCenterOptions, autoPadLayoutControl, pathsReady,
} from '../src/controls.ts'
import { getLanguage, LAUNCHER_LANGUAGES, setLanguage, systemLocale, t } from '../src/i18n.ts'
import { PALETTE_PRESETS } from '../src/palette.ts'
import { bindingConflicts } from '../src/pages/settings/bindings.ts'
import { ShaderStats } from '../src/shaderStats.ts'

// Resolve the extensionless imports that Vite normally handles.
registerHooks({
  resolve(specifier, context, next) {
    return next(specifier.startsWith('./locales/') || specifier === './i18n' ? specifier + '.ts' : specifier, context)
  },
})
const { backendText } = await import('../src/backend-text.ts')
const { esc, renderChoices, renderSwitch } = await import('../src/ui.ts')
const read = file => readFileSync(new URL(file, import.meta.url), 'utf8')
const languages = LAUNCHER_LANGUAGES.map(([code]) => code).filter(code => !['en', 'auto'].includes(code))
globalThis.document = { documentElement: {} }

test('Windows display language, regional aliases and manual overrides', async () => {
  for (const [tag, expected] of [
    ['ar-SA', 'ar'], ['es_MX', 'es'], ['pt-PT', 'pt-BR'], ['zh-SG', 'zh-CN'],
    ['zh-HK', 'zh-TW'], ['zh-Hans-HK', 'zh-CN'], ['zh-Hant', 'zh-TW'], ['xx', 'en'],
  ]) assert.equal(systemLocale([tag]), expected)
  assert.equal(systemLocale(['?', 'ko-KR']), 'ko')
  assert.equal(await setLanguage('auto', 'ar-EG'), 'auto')
  assert.deepEqual(document.documentElement, { lang: 'ar', dir: 'rtl' })
  assert.match(t('Play'), /\p{Script=Arabic}/u)
  assert.match(t('Missing: {0}', 'abc.ini'), /\u2068abc.ini\u2069/)
  assert.ok(t('{0}/{1} Verified', 2, 4).includes('\u2066\u20682\u2069/\u20684\u2069\u2069'))
  assert.equal(t('{0} / {1}', '٢٤٠', '٤٨٠'), '\u2066\u2068٢٤٠\u2069 / \u2068٤٨٠\u2069\u2069')
  assert.match(t('{0} MiB', 5.7) + ' / ' + t('{0} MiB', 9.5), /5\.7.*MiB\u2069\u200e \/ \u200e\u2066.*9\.5.*MiB/)
  await setLanguage('en', 'ar-EG')
  assert.deepEqual(document.documentElement, { lang: 'en', dir: 'ltr' })
  assert.equal(t('Play'), 'Play')
  await Promise.all([setLanguage('fr', null), setLanguage('de', null)])
  assert.equal(getLanguage(), 'de')
  assert.equal(t('toString'), 'toString')
})

test('Game Default labels only the upscaler and preserves the saved off value', () => {
  const button = key => segmentedTitleControls[key].find(option => option.value === 'off')
  assert.equal(button('upscaler').label, 'Game Default (TAAU)')
  assert.equal(button('reflex').label, 'Off')
  assert.equal(renderDimensions('series-s', 'default', 'native', button('upscaler').value, true), '')
})

test('Series S native mode matches supported DLSS output sizes', () => {
  for (const mode of ['dlss', 'default']) {
    for (const size of ['default', '1280x720', '1280x800', '1664x936', '1680x1050', '1920x1080', '1920x1200', '2560x1440']) assert.ok(allowsNative('series-s', size, mode, true))
    for (const size of ['2560x1600', '3440x1440', '3840x2160', '3840x2400', 'unknown']) assert.ok(!allowsNative('series-s', size, mode, true))
  }
  for (const mode of ['fsr', 'xess', 'off']) assert.ok(!allowsNative('series-s', '1280x720', mode, true))
  assert.ok(!allowsNative('series-s', '1280x720', 'default', false))
  assert.ok(allowsNative('series-x', '3840x2160', 'dlss', true))
})

test('DLSS preview follows the output resolution on both profiles', () => {
  for (const profile of ['series-s', 'series-x']) {
    for (const [mode, size] of Object.entries({
      native: '1920×1080', 'ultra quality': '1472×832', quality: '1280×720',
      balanced: '1120×624', performance: '960×544', 'ultra performance': '640×368', default: '960×544',
    })) assert.equal(renderDimensions(profile, '1920x1080', mode, 'dlss', true), size)
  }
  assert.equal(renderDimensions('series-s', '3440x1440', 'balanced', 'dlss', true), '2000×832')
  assert.equal(renderDimensions('series-s', '3440x1440', 'native', 'dlss', true), '2288×960')
  assert.equal(renderDimensions('series-x', '3440x1440', 'native', 'dlss', true), '3440×1440')
  assert.equal(renderDimensions('series-x', '3440x1440', 'performance', 'dlss', true), '1728×720')
  assert.equal(renderDimensions('series-s', '2560x1440', 'balanced', 'dlss', true), '1488×832')
  assert.equal(renderDimensions('series-s', 'default', 'native', 'default', true), '1920×1080')
  assert.equal(renderDimensions('series-s', '2560x1440', 'quality', 'dlss', true), '1712×960')
  assert.equal(renderDimensions('series-s', '3840x2160', 'native', 'dlss', true), '2560×1440')
  assert.equal(renderDimensions('series-x', 'default', 'native', 'dlss', true), '3840×2160')
  assert.equal(renderDimensions('series-s', 'default', 'performance', 'fsr', true), '960×544')
  assert.equal(renderDimensions('series-s', 'default', 'performance', 'off', true), '')
})

test('PlayStation input uses one localized select and preserves effects while SDL is selected', async () => {
  const [input, ...effects] = dualsenseFields
  assert.equal(input, 'dsInput')
  assert.deepEqual(effects, ['dsTriggers', 'dsTriggerStrength', 'dsLightbar', 'dsHaptics'])
  const field = key => launchFields.find(f => f.key === key)
  assert.equal(field(input).control, 'select')
  assert.deepEqual(field(input).choices.map(([id]) => id), ['auto', 'native', 'sdl'])
  const names = ['renderLaunchFieldRow', 'getFieldDimState', 'launchChoiceLabel', 'isLaunchModified',
    'handleLaunchInput', 'setLaunchOptionValue']
  const functions = statements.filter(node => ts.isFunctionDeclaration(node) && names.includes(node.name?.text))
  const prefs = { dsTriggers: true, dsTriggerStrength: 'weak', dsLightbar: 'amber', dsHaptics: false }
  const config = { launch: { dsInput: 'auto', ...prefs } }
  const sdl = { id: 'sdl', missing: [], mismatched: [] }
  let notice
  const state = {
    config, boot: { defaultLaunch: { ...config.launch } }, launchFields, dualsenseFields,
    getLanguage, t, esc, tx: (...args) => esc(t(...args)), icons: {}, renderSwitch,
    HTMLInputElement: class {}, isNvidiaGpu: () => false, settingValue: () => 'default',
    packages: [sdl], runtimesChecked: true, refreshSettingsViewPreservingFocus() {},
    saveConfig: async text => { notice = text },
  }
  runInNewContext(launcherScript(functions.map(node => node.getText()).join('\n')), state)
  const render = key => state.renderLaunchFieldRow(field(key))
  for (const code of ['en', ...languages]) {
    await setLanguage(code, null)
    const labels = [t('Auto'), code === 'en' ? 'Native' : t('Native input'), 'SDL']
    assert.equal(new Set(labels).size, 3, code)
    for (const [value, label] of [['sdl', labels[2]], ['native', labels[1]], ['auto', labels[0]]]) {
      state.handleLaunchInput({ value, reportValidity: () => true }, input)
      assert.equal(notice, t('PlayStation input') + ': ' + label, code)
      assert.deepEqual(config.launch, { dsInput: value, ...prefs })
      const html = render(input)
      assert.match(html, /<select [^>]*data-option="dsInput">/)
      assert.ok(html.includes('<option value="' + value + '" selected>' + esc(label) + '</option>'), code)
      for (const key of effects) {
        const row = render(key)
        assert.equal(/<(?:select|input)\b[^>]* disabled>/.test(row), value === 'sdl' && key !== 'dsHaptics', code + ' ' + key)
        assert.equal(/<button\b[^>]* disabled>/.test(row), value === 'sdl' && key !== 'dsHaptics', code + ' ' + key)
      }
      if (value !== 'sdl') continue
      assert.ok(html.includes('SDL3.dll') && html.includes('USB'), code)
      for (const checked of [true, false]) {
        const target = Object.assign(new state.HTMLInputElement(), { type: 'checkbox', checked, reportValidity: () => true })
        state.handleLaunchInput(target, 'dsHaptics')
        assert.deepEqual(config.launch, { dsInput: 'sdl', ...prefs, dsHaptics: checked })
      }
      const warning = esc(t('Check SDL3.dll in Runtimes or in your custom SDL folder.'))
      assert.ok(!html.includes(warning))
      sdl.missing = ['sdl3-license.txt']
      assert.ok(!render(input).includes(warning))
      for (const property of ['missing', 'mismatched']) {
        sdl[property] = ['SDL3.dll']
        assert.ok(render(input).includes(warning), code)
        sdl[property] = []
      }
    }
  }
})

test('Graphics offers display sync as one localized choice shared with F10', async () => {
  assert.equal(graphicsTabFields.filter(key => key === 'display_sync').length, 1)
  assert.ok(!launchFields.some(field => ['allowTearing', 'vsync'].includes(field.key)))
  for (const code of languages) {
    const catalog = (await import('../src/locales/' + code + '.ts')).default
    const choices = ['No tearing', 'VRR (FreeSync / G-SYNC)', 'VSync', 'Allow tearing']
    assert.equal(new Set(choices.map(label => catalog[label])).size, choices.length, code)
    assert.ok(catalog[friendlyDescriptions.display_sync].includes('FreeSync'), code)
    assert.ok(catalog[friendlyDescriptions.display_sync].includes('G-SYNC'), code)
  }
})

test('Graphics groups the F9 size with its switch and translates both the label and hint', async () => {
  assert.equal(graphicsTabFields.filter(key => key === 'panel_scale').length, 1)
  assert.equal(graphicsTabFields[graphicsTabFields.indexOf('perfOverlay') + 1], 'panel_scale')
  for (const code of languages) {
    const catalog = (await import('../src/locales/' + code + '.ts')).default
    assert.ok(catalog['Performance overlay size'], code)
    assert.ok(catalog[friendlyDescriptions.panel_scale]?.includes('F9'), code)
  }
})

test('the Play page keeps preparation results and cancellation available while the data folder needs setup', () => {
  const render = statements.find(node => ts.isFunctionDeclaration(node) && node.name?.text === 'renderPlay')
  const state = {
    tx: esc, icons: {}, renderFactsBarInner: () => '', renderFirstRunSetup: () => 'SETUP',
    showFirstRun: () => !state.ready || state.firstRunPending,
    renderQuickGraphicsInner: () => 'QUICK',
  }
  const bar = statements.find(node => ts.isFunctionDeclaration(node) && node.name?.text === 'actionbar')
  runInNewContext(launcherScript(render.getText() + '\n' + bar.getText()), state)
  const ok = { state: 'ok' }
  for (const dataDir of [{ state: 'missing' }, ok]) {
    const paths = { gameDir: ok, larpExe: ok, cacheDir: ok, dataDir }
    assert.equal(pathsReady('shaders', paths), true)
    state.ready = pathsReady('play', paths)
    const html = state.renderPlay()
    assert.equal(html.includes('SETUP'), !state.ready)
    assert.equal(html.includes('QUICK'), state.ready)
    const footer = state.actionbar()
    assert.equal(footer.split('data-action="topbar-launch"').length, 2)
    for (const id of ['shader-progress', 'shader-pct', 'shader-track', 'shader-eta', 'play-after']) {
      assert.equal(footer.split(`id="${id}"`).length, 2, id)
    }
    for (const id of ['shader-result', 'shader-drawer', 'shader-compile-limit']) {
      assert.equal(html.split(`id="${id}"`).length, 2, id)
    }
  }
  state.firstRunPending = true
  assert.match(state.renderPlay(), /SETUP/)
  assert.doesNotMatch(state.renderPlay(), /QUICK|play-facts/)
})

test('the Prepare drawer localizes memory limits separately from progress and clears them between runs', async () => {
  const names = ['resetLiveMetrics', 'ingestLogMetrics', 'updateShaderDrawer']
  const functions = statements.filter(node => ts.isFunctionDeclaration(node) && names.includes(node.name?.text))
  const notice = {}, progress = {}, percent = {}
  const elements = { 'shader-drawer': {}, 'shader-compile-limit': notice, 'shader-msg': progress, 'shader-pct': percent, 'shader-c-translated': {} }
  const state = { process: { active: true, kind: 'shaders' }, ShaderStats, el: id => elements[id], t, getLanguage }
  runInNewContext(launcherScript(functions.map(fn => fn.getText()).join('\n')), state)
  state.resetLiveMetrics('shaders')
  const log = text => state.ingestLogMetrics({ source: 'stdout', text })
  log('PROGRESS 2/5')
  for (const code of languages) {
    await setLanguage(code, null)
    log('COMPILE_LIMIT commit 2')
    assert.equal(notice.hidden, false)
    assert.equal(notice.textContent, t('Windows is near its commit limit. Worker limit reduced to {0}.', 2), code)
    log('COMPILE_LIMIT ram 1')
    assert.equal(notice.textContent, t('Available RAM is low. Worker limit reduced to {0}.', 1), code)
    assert.equal(progress.textContent, t('Translating shaders'), code)
    assert.equal(elements['shader-c-translated'].textContent, t('{0} / {1}', (2).toLocaleString(code), (5).toLocaleString(code)), code)
    assert.equal(percent.textContent, '40%')
    log('COMPILE_LIMIT none 0')
    assert.equal(notice.hidden, true)
    assert.equal(notice.textContent, '')
  }
  log('COMPILE_LIMIT ram 2')
  state.process.active = false
  state.updateShaderDrawer()
  assert.equal(notice.textContent, '')
  state.resetLiveMetrics('shaders')
  state.process.active = true
  state.updateShaderDrawer()
  assert.equal(notice.hidden, true)
  await setLanguage('en', null)
})

test('shader preparation modes are available in Advanced and use translated labels', async () => {
  const field = launchFields.find(field => field.key === 'prepareMode')
  assert.equal(field.control, 'select')
  assert.deepEqual(field.choices.map(([value]) => value), ['full', 'balanced', 'fast'])
  assert.equal(advancedEngineFields.filter(key => key === field.key).length, 1)
  for (const code of languages) {
    const catalog = (await import('../src/locales/' + code + '.ts')).default
    const labels = field.choices.map(([, label]) => catalog[label])
    assert.ok(labels.every(label => label?.trim()), code)
    assert.equal(new Set(labels).size, 3, code)
    assert.ok(catalog['Balanced requires a newer VODKA core. Update or choose Fast or Full.']?.includes('VODKA'), code)
  }
})

test('segmented controls translate visible labels without changing stored values', async () => {
  const groups = [
    ...Object.entries(segmentedTitleControls).map(([key, options]) => ['setting', key, options]),
    ...launchFields.filter(f => f.control === 'segmented').map(f =>
      ['option', f.key, f.choices.map(([value, label]) => ({ value, label }))]),
    ['kb-prompts', 'prompts', promptStyleOptions],
    ['kb-autocenter', 'vehicleAutoCenter', autoCenterOptions],
    ['kb-sprint', 'sprintMode', sprintModeOptions],
  ]
  for (const code of languages) {
    await setLanguage(code, null)
    const catalog = (await import('../src/locales/' + code + '.ts')).default
    for (const [kind, key, options] of groups) {
      const html = renderChoices(kind, key, key, options[0].value, options)
      const attr = kind.startsWith('kb-') ? kind : 'seg-value'
      for (const { value, label } of options) {
        assert.ok(html.includes('data-' + attr + '="' + esc(value) + '"'), code + ' ' + key + ' ' + value)
        assert.ok(html.includes('>' + esc(catalog[label] ?? label) + '</button>'), code + ' ' + key + ' ' + label)
      }
    }
  }
})

test('DLSS choices preserve model letters, precision and sparsity in every language', async () => {
  const technical = label => (label.match(/(?<!\p{L})(?:[A-Z]|FP16|INT8|2:4)(?!\p{L})/gu) ?? []).sort()
  for (const code of languages) {
    await setLanguage(code, null)
    for (const key of ['dlssInt8', 'dlssPreset']) {
      const { choices } = launchFields.find(field => field.key === key)
      for (const [, label] of choices) assert.deepEqual(technical(t(label)), technical(label), code + ' ' + label)
    }
  }
})

// Run just the launcher's formatter with an identity translator. This gives us
// the exact catalog keys used in save notices and search, including numeric
// prefixes such as "1 level down", without booting the launcher.
function titleChoiceLabels(settings) {
  const declarations = statements.filter(node =>
    (ts.isVariableStatement(node) && node.declarationList.declarations.some(d => d.name.getText() === 'TITLE_CASE')) ||
    (ts.isFunctionDeclaration(node) && node.name?.text === 'formatChoiceLabel'))
  const source = declarations.map(node => node.getText()).join('\n') + '\nformatChoiceLabel'
  const format = runInNewContext(launcherScript(source), { t: text => text })
  return [...settings.matchAll(/\bc\(\s*"([^"]+)",/g)].map(([, value]) => format(value))
}

function requiredMessages() {
  const required = new Set([...advancedGroups, ...Object.values(runtimeHighlights)])
  const stats = new ShaderStats()
  required.add(stats.label)
  stats.compatibility = true
  required.add(stats.label)
  for (const { actions } of keybindGroups) for (const { pad } of actions) required.add(pad)
  for (const { name } of PALETTE_PRESETS) required.add(name)
  for (const { key, choices } of launchFields) {
    for (const [value, label] of choices ?? []) {
      // Language names are autonyms. Only the system default is localized.
      if (key !== 'gameLanguage' || value === 'auto') required.add(label)
    }
  }
  const settings = read('../../crates/larp-game/src/settings.rs')
  for (const label of titleChoiceLabels(settings)) required.add(label)
  for (const root of modules) {
    function scan(node) {
      if (ts.isStringLiteralLike(node)) {
        const p = node.parent
        const call = ts.isCallExpression(p) && (
          (['t', 'tx', 'backendText'].includes(p.expression.getText()) && p.arguments[0] === node) ||
          (['renderSwitch', 'renderChoices'].includes(p.expression.getText()) && p.arguments[2] === node) ||
          (p.expression.getText() === 'renderBindingSwitch' && p.arguments.indexOf(node) > 0)
        )
        // Status fields reach backendText later, including conditional path details.
        const expr = ts.isConditionalExpression(p) && p.condition !== node ? p : node
        const prop = expr.parent
        const field = ts.isPropertyAssignment(prop) && prop.initializer === expr &&
          (/^(label|shortLabel|help|description|placeholder|title|offHint|tagline|message|detail)$/.test(prop.name.getText()) ||
            ['TITLE_CASE', 'friendlyDescriptions'].includes(prop.parent.parent.name?.getText()))
        const pathError = ts.isBinaryExpression(p) && p.operatorToken.kind === ts.SyntaxKind.QuestionQuestionToken &&
          p.right === node && ts.isPropertyAccessExpression(p.left) && p.left.name.text === 'reason'
        if (call || field || pathError || (root.fileName === 'backend-text.ts' && ts.isArrayLiteralExpression(p))) required.add(node.text)
      }
      ts.forEachChild(node, scan)
    }
    scan(root)
  }
  for (const match of settings.matchAll(/(?:label: |untested\("[^"]+", )"([^"]+)"/g)) required.add(match[1])
  for (const match of read('../src-tauri/src/runtimes.rs').matchAll(/detail: "([^"]+)"/g)) required.add(match[1])
  // Native diagnostics and status messages that reach the UI without a frontend literal.
  const rules = read('../src-tauri/src/process/crash.rs').split('#[cfg(test)]')[0]
  for (const [, message] of rules.matchAll(/"([A-Z][^"\n]+\.)"/g)) required.add(message)
  const nativeSources = ['main', 'process', 'process/diagnose', 'runtimes', 'pcsetup', 'pcsetup/shaders',
    'platform/windows/checks', 'save_import']
    .map(name => read('../src-tauri/src/' + name + '.rs')).join('\n')
  for (const message of [
    "The driver's shader heap is raised for vodka.exe (fewer 0x887A0005 device resets).",
    "Missing shader-replace folder next to vodka.exe. Extract the full vodka-win64.zip archive (including shader-replace) into one folder.",
    "Downloading official archive",
    "Verifying archive files",
    "Installing verified files",
    "Another launcher operation is in progress",
    "Stop the current operation before importing saves.",
    "Choose a save folder separate from the current VODKA saves.",
    "Backup already exists. Please retry the import.",
    "AMD shader compiler crashed (0xC0000005). Update your Radeon driver. If it happens again, share launcher.log.",
    "Crash (0xC0000005 in AMD shader compiler): Update your AMD Radeon driver, try Series S, and share launcher.log if the crash repeats.",
  ]) {
    assert.ok(nativeSources.includes(JSON.stringify(message)), 'Native message changed: ' + message)
    required.add(message)
  }
  const processSource = read('../src-tauri/src/process.rs') + '\n' + read('../src-tauri/src/process/runner.rs')
  for (const [, message] of processSource.matchAll(/output\.message\("([^"]+)"\)/g)) required.add(message)
  // Completion notices also arrive over IPC, assembled from the process kind.
  const completion = processSource.match(/let message = if output\.status\.cancelled\b(.*?)output\.note\(&message\)/s)[1]
  for (const [, message] of completion.matchAll(/"([^"]+)"\.into\(\)/g)) required.add(message)
  const finished = completion.match(/format!\("([^"]+)", kind\.label\(\)\)/)[1]
  const kindLabels = processSource.match(/fn label\(self\).*?match self \{([^}]+)}/s)[1]
  for (const [, label] of kindLabels.matchAll(/Self::\w+ => "([^"]+)"/g)) required.add(finished.replace('{}', label))
  const brands = /^(?:Xbox|PlayStation|DLSS|XeSS|FSR|RCAS|CAS|NVIDIA Reflex|VODKA|HDR10|Series [XS]|USB|LS\+RS|[LR][SBT]|[A-Z]|MB|GB|MiB|GiB|vodka\.exe)$/
  return [...required].filter(key => /[a-z]/i.test(key) && !brands.test(key))
}

test('startup recovery renders localized notices and opens only the relevant destination', async () => {
  const names = [
    'refineFailureNotice', 'setNotice', 'renderNotice', 'renderNoticeActions', 'runAction', 'normalizeTab', 'selectTab', 'refreshRuntimes', 'selectSettingsSection',
    'pickPath', 'wireEvents', 'handleBindingClick', 'handleBindingChange', 'handleBindingRange', 'createLogRowElement', 'formatPlainLog',
  ]
  const functions = statements.filter(node => ts.isFunctionDeclaration(node) && names.includes(node.name?.text))
  const calls = []
  const canvas = { scrollTop: 800 }
  let reveals = 0
  const host = {
    classList: { toggle() {} },
    scrollIntoView({ block }) { assert.equal(block, 'nearest'); reveals++; canvas.scrollTop = 0 },
  }
  const handlers = {}, capture = {}
  class Element {
    closest(selector) {
      if (selector === 'button' || selector.includes('#notice button')) return this.button
      return null
    }
  }
  const state = {
    Element, capturedButton: null, drawSettingsTabContent() {}, settingsTab: "keybinds", async refreshPcChecks() {}, updateSystemBadge() {},
    app: { addEventListener(type, handler) { handlers[type] = handler } },
    document: {
      addEventListener(type, handler) { capture[type] = handler },
      createElement() { return { dataset: {}, append(...children) { this.children = children } } },
    },
    window: { addEventListener() {}, setInterval() {} },
    mouseButtonToToken: () => 'Mouse1', domKeyToToken: event => event.key,
    commitCapturedKey: token => calls.push(['binding', token]),
    t, esc, backendText, tx: (...args) => esc(t(...args)), icons: {}, notice: undefined,
    setupChecks: [{ fix: true }], isBulkSetupFix: () => true,
    config: { paths: { gameDir: 'F:/old', larpExe: 'F:/vodka.exe' } },
    pathFields: [{ key: 'gameDir', label: 'Game Folder' }], updateInstalling: false, updateRevision: 0,
    tab: 'Play', capturingBind: {}, runtimeBusy: false, runtimeRequest: 0, renderPane() {},
    el(id) {
      if (id === 'notice') return host
      if (id === 'canvas') return canvas
      if (id === 'package-agility') return { scrollIntoView: () => calls.push(id) }
      if (id.startsWith('tab-')) return { focus: () => calls.push(id) }
    },
    async invoke(command) { calls.push(command); return [] },
    async open(options) {
      assert.equal(options.directory, true)
      assert.equal(options.defaultPath, 'F:/old')
      calls.push('picker')
      return state.selection
    },
    async changePath(key, path) { calls.push([key, path]) },
  }
  runInNewContext(launcherScript(functions.map(node => node.getText().replace(/^export /, '')).join('\n')), state)
  const show = startupError => {
    const { text, actions } = state.refineFailureNotice({ startupError, message: 'original diagnostic' })
    state.setNotice(text, true, actions)
    assert.equal(actions.length, 2)
    assert.equal(actions[0].primary, true)
    assert.equal(actions[1].action, 'open-logs')
    assert.notEqual(backendText(text), text)
    assert.ok(host.innerHTML.includes(esc(backendText(text))))
    for (const { label } of actions) assert.ok(host.innerHTML.includes(esc(t(label))))
    return host.innerHTML.match(/class="btn sm primary" data-action="([^"]+)"/)[1]
  }
  for (const code of languages) {
    await setLanguage(code, null)
    assert.equal(show('agility'), 'notice-open-runtimes')
    assert.match(host.innerHTML, /0x887E0003/)
    assert.notEqual(t('Open Runtimes'), 'Open Runtimes')
    assert.equal(show('gameBuild'), 'notice-pick-game')
    assert.match(host.innerHTML, /game_scarlett_master\.exe/)
    const incomplete = { kind: 'shaders', message: 'Shader preparation incomplete', startupError: null }
    const empty = state.refineFailureNotice({ ...incomplete, total: 0 })
    state.setNotice(empty.text, true, empty.actions)
    assert.ok(host.innerHTML.includes(esc(t(incomplete.message))))
    assert.equal(empty.actions[0].action, 'notice-pick-game')
    assert.equal(empty.actions[1].action, 'open-logs')
    const skipped = state.refineFailureNotice({ ...incomplete, total: 2 })
    assert.equal(skipped.actions.length, 1)
    assert.equal(skipped.actions[0].action, 'open-logs')
  }
  assert.deepEqual(calls, [])
  const init = 'VODKA could not initialize Direct3D 12 ({0}). See launcher.log for details.'
  for (const code of ['en', ...languages]) {
    await setLanguage(code, null)
    for (const [startupError, expected, hex] of [
      [{ d3d12: 0x8007000E }, init, '0x8007000E'],
      [{ d3d12: 0x887A0004 }, init, '0x887A0004'],
      ['enhancedBarriers', 'VODKA requires Direct3D 12 enhanced barriers, which are unavailable on the selected GPU (0x887A0004).', '0x887A0004'],
    ]) {
      const { text, actions } = state.refineFailureNotice({ kind: 'play', startupError, message: 'Play ended with exit code 1' })
      const localized = t(expected, hex)
      if (code !== 'en') assert.notEqual(localized, expected.replace('{0}', hex))
      assert.ok(localized.includes(hex))
      assert.equal(actions.length, 1)
      assert.equal(actions[0].action, 'open-logs')
      assert.equal(actions[0].primary, true)
      canvas.scrollTop = 800
      state.setNotice(text, true, actions)
      assert.equal(canvas.scrollTop, 0)
      assert.ok(host.innerHTML.includes(esc(localized)))
      assert.ok(host.innerHTML.includes(esc(t('Open Logs Folder'))))
      await state.runAction(actions[0].action)
      assert.deepEqual(calls.splice(0), ['open_logs'])
    }
  }
  const line = { source: 'stderr', timestamp: '12:00', text: 'Error: VODKA could not initialize Direct3D 12 (0x8007000E).' }
  assert.equal(state.createLogRowElement(line).children[2].textContent, line.text)
  assert.equal(state.formatPlainLog(line), '[12:00] [stderr] ' + line.text + '\n')
  state.wireEvents()
  for (const key of [null, 'Enter', ' ']) {
    for (const failure of ['agility', 'gameBuild']) {
      state.tab = 'Settings'
      state.capturingBind = { action: 'jump', index: 0 }
      canvas.scrollTop = 800
      const previous = reveals
      const action = show(failure)
      assert.equal(canvas.scrollTop, 0)
      const before = state.notice
      canvas.scrollTop = 120
      show(failure)
      state.renderNotice()
      assert.equal(reveals, previous + 1)
      assert.equal(canvas.scrollTop, 120)
      assert.deepEqual(calls, [])
      const button = Object.assign(new Element(), { dataset: { action } })
      button.button = button
      const target = key ? button : Object.assign(new Element(), { button }) // nested label
      const event = {
        target, button: 0, detail: key ? 0 : 1, key,
        preventDefault: () => assert.fail('blocked notice action'),
        stopPropagation: () => assert.fail('swallowed notice action'),
      }
      capture[key ? 'keydown' : 'mousedown'](event)
      capture.click(event)
      await handlers.click(event)
      assert.equal(state.capturingBind, null)
      assert.equal(state.notice, before)
      if (failure === 'agility') {
        assert.equal(state.tab, 'System')
        assert.deepEqual(calls.splice(0), ['runtime_status', 'tab-System', 'package-agility'])
      } else {
        assert.deepEqual(calls.splice(0), ['picker'])
      }
    }
  }
  for (const action of ['notice-open-setup', 'notice-open-graphics']) {
    state.tab = 'Settings'
    state.settingsTab = 'keybinds'
    state.capturingBind = { action: 'jump', index: 0 }
    const button = Object.assign(new Element(), { dataset: { action } })
    button.button = button
    const event = { target: button, button: 0, detail: 1 }
    capture.mousedown(event)
    capture.click(event)
    await handlers.click(event)
    capture.mousedown({ target: new Element(), button: 0, preventDefault: () => assert.fail('hidden capture') })
    assert.equal(state.capturingBind, null)
    assert.deepEqual(calls.splice(0), action === 'notice-open-setup' ? ['runtime_status', 'tab-System'] : [])
  }
  state.selection = 'F:/supported'
  await state.runAction(show('gameBuild'))
  await state.runAction(state.notice.actions[1].action)
  assert.deepEqual(calls, ['picker', ['gameDir', 'F:/supported'], 'open_logs'])
  for (const message of [
    'Play ended with exit code 1', 'internal VODKA error: 0x887E0003', 'D3D12 XDXR Error:',
    'title said: ' + line.text, 'Error: VODKA requires Direct3D 12 enhanced barriers (0x887A0004).',
  ]) {
    const result = state.refineFailureNotice({ message, startupError: null })
    assert.equal(result.text, message)
    assert.ok(result.actions.every(a => !['notice-open-runtimes', 'notice-pick-game'].includes(a.action)))
  }
})

test('GPU removal preserves the verified reason and reserves memory advice for VRAM', async () => {
  const refine = statements.find(node => ts.isFunctionDeclaration(node) && node.name?.text === 'refineFailureNotice')
  const state = {
    t, launchFields, config: { launch: { gpuCrashDiagnostics: false, console: 'series-x' } },
    setupChecks: [{ title: 'Pagefile', fix: true }], isBulkSetupFix: () => true, settingValue: () => 'default',
  }
  runInNewContext(launcherScript(refine.getText()), state)
  const notice = (message, kind = 'play') => state.refineFailureNotice({ kind, message, startupError: null })
  const prefix = 'GPU failure (0x887A0005). '
  const hung = 'DXGI_ERROR_DEVICE_HUNG (0x887A0006)'
  const reset = 'DXGI_ERROR_DEVICE_RESET (0x887A0007)'
  const details = launchFields.find(field => field.key === 'gpuCrashDiagnostics')
  for (const code of ['en', ...languages]) {
    await setLanguage(code, null)
    for (const reason of [hung, reset]) {
      const { text, actions } = notice(prefix + reason + '.')
      assert.ok(text.includes(t('GPU failure (0x{0})', '887A0005')) && text.includes(reason), code)
      assert.ok(text.includes(t(details.label)) && text.includes(t(details.description)), code)
      assert.equal(actions.length, 1)
      assert.equal(actions[0].action, 'open-logs')
      assert.equal(actions[0].primary, true)
    }
  }
  await setLanguage('en', null)
  state.config.launch.gpuCrashDiagnostics = true
  for (const suffix of ['Check the driver and see launcher.log for details.', 'debug layer: ' + hung + '.',
    hung.replace('0006', '0007') + '.', reset + '. ' + hung + '.']) {
    assert.equal(notice(prefix + suffix).text, 'GPU failure (0x887A0005)')
  }
  assert.equal(notice(prefix + hung + '.', 'shaders').text, 'GPU failure (0x887A0005)')
  assert.equal(notice('Out of VRAM').actions[0].action, 'setup-apply-all')
  assert.match(notice('Out of VRAM').text, /PC recommendations in System/)
  assert.equal(notice('Out of VRAM').actions[1].label, 'Open System')
  assert.equal(notice('Windows ran out of virtual memory / pagefile').actions[0].label, 'Open System')
  state.setupChecks = []
  assert.equal(notice(prefix + hung + '.').text, 'GPU failure (0x887A0005) · ' + hung)
  assert.match(notice('Out of VRAM').text, /To reduce GPU memory pressure: .*Texture Detail/)
  assert.equal(notice('Out of VRAM').actions[0].action, 'notice-open-graphics')
})

test('save import results and option changes render localized, escaped labels', async () => {
  const functions = statements.filter(node => ts.isFunctionDeclaration(node) &&
    ['renderSaves', 'saveDate', 'slotCount', 'isBusyProcess', 'saveChangesBlocked', 'setLaunchOptionValue', 'launchChoiceLabel'].includes(node.name?.text))
  const source = functions.map(node => node.getText().replace(/^export /, '')).join('\n') + '\n;({ renderSaves, setLaunchOptionValue })'
  const path = 'F:/Old & new'
  const setupResults = {}
  const config = { paths: { dataDir: 'F:/Current' }, launch: {} }
  let notice
  const { renderSaves, setLaunchOptionValue } = runInNewContext(launcherScript(source), {
    config, launchFields, getLanguage, t, esc, backendText, tx: (...args) => esc(t(...args)),
    icons: {}, saveSources: [{ label: 'Backup', dataDir: path, slots: 1 }], setupResults, setupBusy: false,
    saveConfig: async text => { notice = text }, refreshSettingsViewPreservingFocus() {},
  })
  const field = launchFields.find(f => f.key === 'dlssInt8')
  const preset = field.choices.find(([id]) => id === 'm-perf')[1]
  for (const code of languages) {
    await setLanguage(code, null)
    setLaunchOptionValue('dlssInt8', 'm-perf')
    assert.equal(config.launch.dlssInt8, 'm-perf')
    assert.equal(notice, t(field.label) + ': ' + t(preset), code)
    const imported = t('Imported {0} save files.', '3')
    for (const [raw, expected] of [
      ['Imported 3 save files.', imported],
      ['Imported 3 save files. Your previous VODKA saves were kept in ' + path + '.',
        imported + t(' Your previous VODKA saves were kept in {0}.', path)],
      ['No story saves in ' + path, t('No story saves in {0}', path)],
      ['Unusable save containers: Player, SARC0000. Choose another backup.',
        t('Unusable save containers: {0}. Choose another backup.', 'Player, SARC0000')],
    ]) {
      setupResults['saves:' + JSON.stringify([config.paths.dataDir, path])] = raw
      assert.ok(renderSaves().includes('<p class="runtime-files-note">' + esc(expected) + '</p>'), code + ' ' + raw)
    }
  }
})

test('trigger hints keep the correct pressure shortcuts in every language', async () => {
  const actions = keybindGroups.flatMap(group => group.actions)
  for (const code of ['en', ...languages]) {
    await setLanguage(code, null)
    for (const [key, hold, digits] of [['LT', 'U', '7/8'], ['RT', 'O', '9/0']]) {
      const { description } = actions.find(action => action.key === key)
      const hint = t(description)
      if (code !== 'en') assert.notEqual(hint, description, code + ' ' + key)
      assert.match(hint, /50\s*%|%50/, code + ' ' + key)
      const shortcuts = hint.match(/\b[UO]\b|\d\/\d|RightStickMouse|Alt/g)
      assert.deepEqual(new Set(shortcuts), new Set([hold, digits, 'RightStickMouse', 'Alt']), code + ' ' + key)
    }
  }
})

function keyboardFixture() {
  const functions = statements.filter(node =>
    ts.isFunctionDeclaration(node) && ['renderBindingSwitch', 'renderKeybindsTab'].includes(node.name?.text))
  const state = {
    bindingsLoading: false, bindingsSource: undefined, bindingsState: { keys: {}, aimSensitivity: 0.0015, sensitivity: 0.135 },
    bindingConflicts, autoPadLayoutControl, keybindGroups, boot: { singleKeyActions: [] }, capturingBind: null, lookKeysOpen: false,
    promptStyleOptions, autoCenterOptions, sprintModeOptions, icons: {}, dualsenseFields: [], renderFieldByKey: () => '',
    t, tx: (...args) => esc(t(...args)), esc, renderSwitch, renderChoices,
  }
  runInNewContext(launcherScript(functions.map(node => node.getText()).join('\n')), state)
  return state
}

test('on-foot layout is a single localized switch reflecting the saved preference', async () => {
  const state = keyboardFixture()
  for (const code of ['en', ...languages]) {
    await setLanguage(code, null)
    for (const enabled of [false, true]) {
      state.bindingsState.autoPadLayout = enabled
      const html = state.renderKeybindsTab()
      const controls = html.match(/<input [^>]*data-kb-bool="autoPadLayout"[^>]*>/g)
      assert.equal(controls?.length, 1, code)
      assert.equal(controls[0].includes(' checked'), enabled, code)
      assert.doesNotMatch(html, /data-kb-capture="autopadlayout"/i)
      assert.ok(controls[0].includes(esc(t(autoPadLayoutControl.label))), code)
      assert.ok(html.includes(esc(t(autoPadLayoutControl.description))), code)
    }
  }
})

test('conflict buttons name the binding they remove and distinguish multiple keys', async () => {
  await setLanguage('en', null)
  const state = keyboardFixture()
  state.bindingsState.keys = { Headlights: ['H'], Horn: ['H'], B: ['Space', 'Backspace'], X: ['Space'] }
  state.formatKeyLabel = String
  const html = state.renderKeybindsTab()
  assert.match(html, /data-kb-remove="B" data-kb-index="0"\s*aria-label="(Clear [^"]+) · Space">\1<\/button>/)
  assert.match(html, /Also bound to Horn ·\s*<button [^>]*data-kb-remove="Headlights" data-kb-index="0"\s*>Clear Headlights<\/button>/)
  assert.match(html, /Also bound to Headlights ·\s*<button [^>]*data-kb-remove="Horn" data-kb-index="0"\s*>Clear Horn<\/button>/)
})

test('aircraft bindings match F10 defaults and have translated controls', async () => {
  const runtime = read('../../crates/larp-hle/src/modules/gameinput/mnk.rs').replaceAll('\r\n', '\n')
  const aircraft = keybindGroups.find(group => group.title === 'Vehicles & Aircraft').actions
  for (const [key, pad, binding] of [
    ['AircraftPitchForward', 'LS Up', 'Shift'],
    ['AircraftPitchBack', 'LS Down', 'Ctrl'],
    ['AircraftGear', 'LS', 'G'],
  ]) {
    const rows = aircraft.filter(action => action.key === key)
    assert.equal(rows.length, 1, key)
    const [row] = rows
    assert.equal(row.pad, pad)
    const control = runtime.split('\n').find(line => line.includes('ControlMeta { key: "' + key + '"'))
    assert.ok(control?.includes('default_text: "' + binding + '"'), key)
    assert.ok(control.includes(row.description), key)
    assert.ok(runtime.includes('\n' + key + ' = ' + binding + '\n'), key)
    for (const code of languages) {
      const catalog = (await import('../src/locales/' + code + '.ts')).default
      for (const text of [row.label, row.description]) {
        assert.ok(catalog[text]?.trim() && catalog[text] !== text, code + ' ' + key)
      }
    }
  }
})

test('catalogs cover launcher controls, messages and runtime descriptions', async () => {
  const required = requiredMessages()
  const tokens = text => (text.match(/\{\d+\}|<\/?[a-z]+>/gi) ?? []).sort()
  for (const code of languages) {
    const catalog = (await import('../src/locales/' + code + '.ts')).default
    assert.deepEqual(required.filter(key => !Object.hasOwn(catalog, key) || !catalog[key].trim()), [], code)
    for (const [source, text] of Object.entries(catalog)) {
      assert.deepEqual(tokens(text), tokens(source), code + ' ' + source)
    }
    await setLanguage(code, null)
    assert.equal(t('Play'), catalog.Play)
    assert.equal(backendText('containers   scanning for shaders (files scanned: 9, unique shaders: 7, processed: 4)'),
      t('{0} files scanned · {1} shaders found · {2} processed', '9', '7', '4'))
    assert.equal(backendText('Headlights accepts only one key. Remove extra bindings before saving.'),
      t('{0}: {1}', 'Headlights', t('Keep only one key for this action.')), code)
    assert.ok(backendText('Custom, up to 42 GB.').includes('42'))
    assert.notEqual(backendText('Custom, up to 42 GB.'), 'Custom, up to 42 GB.')
    assert.notEqual(backendText('The cache folder does not exist yet. Prepare shaders first.'), 'The cache folder does not exist yet. Prepare shaders first.')
    assert.notEqual(backendText('The game could not read packs.rpf. Verify your game files and try again.'), 'The game could not read packs.rpf. Verify your game files and try again.')
    assert.equal(backendText('untouched diagnostic 0x1234'), 'untouched diagnostic 0x1234')
    const trap = 'VODKA could not resolve the import libHttpClient.GDK.dll!HCInitialize (0xC0000409). See launcher.log for details.'
    const translated = backendText(trap)
    assert.notEqual(translated, trap, code)
    assert.ok(translated.includes('libHttpClient.GDK.dll!HCInitialize') && translated.includes('0xC0000409'), code)
    for (const reason of ['Certificate verification failed.', 'DNS lookup failed.', 'Connection timed out.',
      'Network request failed.', 'Connection failed.', 'HTTP error 503.']) {
      const message = backendText('Could not download SDL3 3.4.20. ' + reason)
      assert.ok(message.includes('SDL3 3.4.20') && !message.includes(reason), code + ' ' + message)
      if (reason.startsWith('HTTP')) assert.ok(message.includes('503'))
    }
  }
})

test('Play: repeated zero reads have a distinct localized archive hint', async () => {
  const hint = 'The game read only zeros from a compressed archive entry twice. Verify your game files and check the storage drive.'
  const packs = 'The game could not read packs.rpf. Verify your game files and try again.'
  assert.ok(read('../src-tauri/src/process/evidence.rs').includes(JSON.stringify(hint)), 'Native archive hint changed')
  await setLanguage('en', null)
  assert.equal(backendText(hint), hint)
  for (const code of languages) {
    await setLanguage(code, null)
    const translated = backendText(hint)
    assert.ok(translated.trim(), code)
    assert.notEqual(translated, hint, code)
    assert.notEqual(translated, backendText(packs), code)
    assert.equal(translated, t(hint), code)
  }
})

test('Bindings: saving a stale edit explains how to recover in each language', async () => {
  const conflict = 'Bindings changed on disk. Your edit was not saved. Reload and try again.'
  assert.ok(read('../src-tauri/src/bindings.rs').includes('"bindings-changed"'))
  assert.ok(modules.some(file => file.text.includes("error === 'bindings-changed'")))
  assert.ok(modules.some(file => file.text.includes(conflict)))
  for (const code of languages) {
    await setLanguage(code, null)
    assert.notEqual(backendText(conflict), conflict, code)
    assert.equal(backendText(conflict), t(conflict), code)
  }
})

test('Play: the missing shader-replace launch error is localized and keeps its path', async () => {
  const literal = /"(Missing 'shader-replace' folder next to vodka\.exe \(\{\}\)\.[^"]*)"/.exec(read('../src-tauri/src/process/environment.rs'))?.[1]
  assert.ok(literal, 'The launch environment no longer sends this message')
  const path = 'F:\\Games (SSD)\\VODKA\\shader-replace'
  const message = literal.replace('{}', path)
  const key = 'Missing shader-replace folder next to vodka.exe. Extract the full vodka-win64.zip archive (including shader-replace) into one folder.'
  await setLanguage('en', null)
  assert.equal(backendText(message), message)
  for (const code of languages) {
    await setLanguage(code, null)
    assert.notEqual(backendText(message), message, code + ' shows the English backend text')
    assert.equal(backendText(message), t(key) + ' (' + path + ')', code)
  }
})

test('Play: the first shader scan line is not shown as raw tool output', async () => {
  const sent = /println!\("(containers\s+scanning for shaders)"\)/.exec(read('../../apps/larp/src/translate/prepare.rs'))?.[1]
  assert.ok(sent, 'prepare.rs no longer prints this line')
  for (const code of [...languages, 'en']) {
    await setLanguage(code, null)
    assert.notEqual(backendText(sent), sent, code + ' shows the raw tool output')
    assert.equal(backendText(sent), t('Scanning game shader archives (~1–2 min on first pass)…'), code)
  }
})

test('Updater: a failed download is not shown as a download in progress', async () => {
  // main.rs formats the context chain as "outer: cause" in its IPC reply.
  const contexts = [...read('../src-tauri/src/updater.rs').matchAll(/\.context\("(Downloading [^"]+)"\)/g)].map(match => match[1])
  assert.ok(contexts.includes('Downloading SHA256SUMS.txt') && contexts.includes('Downloading vodka-win64.zip'))
  const cause = 'error sending request for url (https://example.invalid/file)'
  for (const code of languages) {
    await setLanguage(code, null)
    for (const context of contexts) {
      const message = context + ': ' + cause
      assert.equal(backendText(message), message, code)
      assert.equal(backendText(context), t('Downloading {0}', context.slice('Downloading '.length)), code)
    }
  }
})

test('key capture distinguishes numpad digits and respects layout letters', () => {
  const capture = statements.find(node => ts.isFunctionDeclaration(node) && node.name?.text === 'domKeyToToken')
  const token = runInNewContext(launcherScript(capture.getText() + '\ndomKeyToToken'))
  for (const [code, key, expected] of [
    ['Numpad8', '8', 'Num8'], ['Numpad2', '2', 'Num2'], ['Numpad8', 'ArrowUp', 'Num8'],
    ['Digit8', '8', '8'], ['Digit2', 'é', '2'], ['KeyQ', 'a', 'A'], ['KeyA', 'Q', 'Q'],
    ['KeyW', 'ц', 'W'], ['NumpadEnter', 'Enter', 'Enter'],
  ]) assert.equal(token({ code, key }), expected, code)
})

// The updater's progress lines reach the update banner as English text over IPC.
// Read them from the native source so a pattern here cannot drift from what is sent.
function updaterProgress() {
  const updater = read('../src-tauri/src/updater.rs')
  const lines = [...updater.matchAll(/emit_progress\(\s*app,\s*"(\w+)",\s*(?:format!\(\s*)?"([^"]+)"/g)]
    .map(([, stage, message]) => ({ stage, message }))
  assert.equal(lines.length, [...updater.matchAll(/emit_progress\(\s*app\s*,/g)].length, 'unrecognized updater progress line')
  for (const stage of ['checking', 'downloading', 'verifying', 'installing', 'restarting']) {
    assert.ok(lines.some(line => line.stage === stage), 'no ' + stage + ' line found in updater.rs')
  }
  return lines
}

test('every updater progress line is shown in the selected language', async () => {
  const lines = updaterProgress()
  const restart = lines.find(line => line.stage === 'restarting').message.replace('{}', '0.7.1')
  for (const code of languages) {
    await setLanguage(code, null)
    for (const { message } of lines) {
      const sent = message.replace('{}', '0.7.1')
      assert.notEqual(backendText(sent), sent, code + ' shows the English line: ' + sent)
    }
    assert.equal(backendText(restart), t('Updated to v{0} — restarting VODKA…', '0.7.1'), code)
  }
  await setLanguage('en', null)
})

test('updater lines without a version are translated whole, never as a file name', async () => {
  const fixed = updaterProgress().map(line => line.message).filter(message => !message.includes('{}'))
  assert.ok(fixed.includes('Verifying SHA-256 checksum…'))
  for (const code of languages) {
    const catalog = (await import('../src/locales/' + code + '.ts')).default
    await setLanguage(code, null)
    assert.equal(backendText('Verifying SDL3.dll'), t('Verifying {0}', 'SDL3.dll'), code)
    for (const message of fixed) {
      assert.ok(catalog[message]?.trim(), code + ' has no translation for: ' + message)
      assert.equal(backendText(message), catalog[message], code)
    }
  }
  await setLanguage('en', null)
})
