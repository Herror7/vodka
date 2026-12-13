import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { registerHooks } from 'node:module'
import test from 'node:test'
import { runInNewContext } from 'node:vm'
import ts from 'typescript'
import {
  launchFields, dualsenseFields, advancedEngineFields, graphicsTabFields, friendlyDescriptions, allowsNative, renderDimensions, segmentedTitleControls,
  advancedGroups, runtimeHighlights, keybindGroups, sprintModeOptions, promptStyleOptions, autoCenterOptions,
} from '../src/controls.ts'
import { getLanguage, LAUNCHER_LANGUAGES, setLanguage, systemLocale, t } from '../src/i18n.ts'
import { PALETTE_PRESETS } from '../src/palette.ts'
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
  const main = ts.createSourceFile('main.ts', read('../src/main.ts'), ts.ScriptTarget.Latest, true)
  const names = ['renderLaunchFieldRow', 'getFieldDimState', 'launchChoiceLabel', 'isLaunchModified',
    'handleLaunchInput', 'setLaunchOptionValue']
  const functions = main.statements.filter(node => ts.isFunctionDeclaration(node) && names.includes(node.name?.text))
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
  runInNewContext(ts.transpileModule(functions.map(node => node.getText()).join('\n'), {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None },
  }).outputText, state)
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
    assert.ok(catalog['Balanced requires a newer vodka.exe. Update or choose Fast or Full.']?.includes('vodka.exe'), code)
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
function titleChoiceLabels(main, settings) {
  const declarations = main.statements.filter(node =>
    (ts.isVariableStatement(node) && node.declarationList.declarations.some(d => d.name.getText() === 'TITLE_CASE')) ||
    (ts.isFunctionDeclaration(node) && node.name?.text === 'formatChoiceLabel'))
  const source = declarations.map(node => node.getText()).join('\n') + '\nformatChoiceLabel'
  const format = runInNewContext(ts.transpileModule(source, {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None },
  }).outputText, { t: text => text })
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
  for (const file of ['main', 'controls', 'ui', 'palette', 'backend-text', 'mods', 'shaderStats']) {
    const root = ts.createSourceFile(file + '.ts', read('../src/' + file + '.ts'), ts.ScriptTarget.Latest, true)
    if (file === 'main') for (const label of titleChoiceLabels(root, settings)) required.add(label)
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
        if (call || field || pathError || (file === 'backend-text' && ts.isArrayLiteralExpression(p))) required.add(node.text)
      }
      ts.forEachChild(node, scan)
    }
    scan(root)
  }
  for (const match of settings.matchAll(/(?:label: |untested\("[^"]+", )"([^"]+)"/g)) required.add(match[1])
  for (const match of read('../src-tauri/src/runtimes.rs').matchAll(/detail: "([^"]+)"/g)) required.add(match[1])
  // Native diagnostics and status messages that reach the UI without a frontend literal.
  const nativeSources = ['main', 'process', 'runtimes', 'pcsetup', 'save_import']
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
  const processSource = read('../src-tauri/src/process.rs')
  for (const [, message] of processSource.matchAll(/output\.message\("([^"]+)"\)/g)) required.add(message)
  // Completion notices also arrive over IPC, assembled from the process kind.
  const completion = processSource.match(/let message = if active\.cancelled\b(.*?)output\.note\(&message\)/s)[1]
  for (const [, message] of completion.matchAll(/"([^"]+)"\.into\(\)/g)) required.add(message)
  const finished = completion.match(/format!\("([^"]+)", kind\.label\(\)\)/)[1]
  const kindLabels = processSource.match(/fn label\(self\).*?match self \{([^}]+)}/s)[1]
  for (const [, label] of kindLabels.matchAll(/Self::\w+ => "([^"]+)"/g)) required.add(finished.replace('{}', label))
  const brands = /^(?:Xbox|PlayStation|DLSS|XeSS|FSR|RCAS|CAS|NVIDIA Reflex|VODKA|HDR10|Series [XS]|USB|LS\+RS|[LR][SBT]|[A-Z]|MB|GB|MiB|GiB|vodka\.exe)$/
  return [...required].filter(key => /[a-z]/i.test(key) && !brands.test(key))
}

test('startup recovery renders localized notices and opens only the relevant destination', async () => {
  const main = ts.createSourceFile('main.ts', read('../src/main.ts'), ts.ScriptTarget.Latest, true)
  const names = ['refineFailureNotice', 'setNotice', 'renderNotice', 'runAction', 'selectTab', 'refreshRuntimes', 'pickPath', 'wireEvents']
  const functions = main.statements.filter(node => ts.isFunctionDeclaration(node) && names.includes(node.name?.text))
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
    Element, capturedButton: null, drawSettingsTabContent() {}, settingsTab: "keybinds", refreshSetup() {},
    app: { addEventListener(type, handler) { handlers[type] = handler } },
    document: { addEventListener(type, handler) { capture[type] = handler } },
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
  runInNewContext(ts.transpileModule(functions.map(node => node.getText()).join('\n'), {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None },
  }).outputText, state)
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
  }
  assert.deepEqual(calls, [])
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
        assert.equal(state.tab, 'Runtimes')
        assert.deepEqual(calls.splice(0), ['runtime_status', 'tab-Runtimes', 'package-agility'])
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
    assert.deepEqual(calls.splice(0), action === 'notice-open-setup' ? ['tab-Setup'] : [])
  }
  state.selection = 'F:/supported'
  await state.runAction(show('gameBuild'))
  await state.runAction(state.notice.actions[1].action)
  assert.deepEqual(calls, ['picker', ['gameDir', 'F:/supported'], 'open_logs'])
  for (const message of ['Play ended with exit code 1', 'internal VODKA error: 0x887E0003', 'D3D12 XDXR Error:']) {
    const result = state.refineFailureNotice({ message, startupError: null })
    assert.equal(result.text, message)
    assert.ok(result.actions.every(a => !['notice-open-runtimes', 'notice-pick-game'].includes(a.action)))
  }
})

test('save import results and option changes render localized, escaped labels', async () => {
  const main = ts.createSourceFile('main.ts', read('../src/main.ts'), ts.ScriptTarget.Latest, true)
  const functions = main.statements.filter(node => ts.isFunctionDeclaration(node) &&
    ['renderSaves', 'setLaunchOptionValue', 'launchChoiceLabel'].includes(node.name?.text))
  const source = functions.map(node => node.getText()).join('\n') + '\n;({ renderSaves, setLaunchOptionValue })'
  const path = 'F:/Old & new'
  const setupResults = {}
  const config = { paths: { dataDir: 'F:/Current' }, launch: {} }
  let notice
  const { renderSaves, setLaunchOptionValue } = runInNewContext(ts.transpileModule(source, {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None },
  }).outputText, {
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
    for (const reason of ['Certificate verification failed.', 'DNS lookup failed.', 'Connection timed out.',
      'Network request failed.', 'Connection failed.', 'HTTP error 503.']) {
      const message = backendText('Could not download SDL3 3.4.20. ' + reason)
      assert.ok(message.includes('SDL3 3.4.20') && !message.includes(reason), code + ' ' + message)
      if (reason.startsWith('HTTP')) assert.ok(message.includes('503'))
    }
  }
})

test('key capture distinguishes numpad digits and respects layout letters', () => {
  const file = ts.createSourceFile('main.ts', read('../src/main.ts'), ts.ScriptTarget.Latest, true)
  const capture = file.statements.find(node => ts.isFunctionDeclaration(node) && node.name?.text === 'domKeyToToken')
  const token = runInNewContext(ts.transpileModule(capture.getText(file) + '\ndomKeyToToken', {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None },
  }).outputText)
  for (const [code, key, expected] of [
    ['Numpad8', '8', 'Num8'], ['Numpad2', '2', 'Num2'], ['Numpad8', 'ArrowUp', 'Num8'],
    ['Digit8', '8', '8'], ['Digit2', 'é', '2'], ['KeyQ', 'a', 'A'], ['KeyA', 'Q', 'Q'],
    ['KeyW', 'ц', 'W'], ['NumpadEnter', 'Enter', 'Enter'],
  ]) assert.equal(token({ code, key }), expected, code)
})
