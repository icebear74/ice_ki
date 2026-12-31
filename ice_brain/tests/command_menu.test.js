const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const html = fs.readFileSync(path.join(__dirname, '../web/index.html'), 'utf8');
const start = html.indexOf("  commandMenu.addEventListener('click'");
const end = html.indexOf('  /* ── Send ── */', start);
assert.ok(start >= 0 && end > start, 'command-menu script is present');

test('main-model review command is available in the reminders menu', () => {
  assert.match(html, /data-command="analysiere die letzten 2 Tage neu mit Hauptmodell"/);
  assert.match(html, /Erinnerungen mit Hauptmodell neu analysieren/);
});

test('review suggestions can be loaded and handled in the dialog', () => {
  for (const id of ['review-dialog', 'review-load-form', 'review-id', 'review-latest', 'review-status', 'review-list']) {
    assert.match(html, new RegExp(`id="${id}"`));
  }
  assert.match(html, /id="review-open">Vorschläge im Dialog prüfen/);
  assert.match(html, /Nicht übernehmen/);
  assert.match(html, /textContent = `Beleg:/);
  assert.match(html, /\/v1\/reviews\/latest/);
  assert.match(html, /\/candidates\/\$\{candidate\.id\}\/apply/);
  assert.match(html, /\/candidates\/\$\{candidate\.id\}`,\s*'DELETE'/);
});

test('settings save a separate system message per user for future requests', () => {
  const start = html.indexOf('  /* ── Local settings ── */');
  const end = html.indexOf('  /* ── Think-block toggle ── */', start);
  assert.ok(start >= 0 && end > start);
  assert.match(html, /id="settings-btn"[^>]*>Einstellungen/);
  const handlers = {};
  const elements = Object.fromEntries(
    ['settings-dialog', 'settings-form', 'system-message', 'settings-error', 'settings-btn', 'cancel-settings']
      .map(id => [id, {
        value: '', textContent: '', open: false,
        addEventListener(event, handler) { handlers[`${id}:${event}`] = handler; },
        showModal() { this.open = true; },
        close() { this.open = false; },
      }]),
  );
  const values = new Map();
  const context = {
    session: { user_id: 'alice', token: 'token' },
    document: { getElementById: id => elements[id] },
    localStorage: {
      getItem: key => values.get(key) ?? null,
      setItem: (key, value) => values.set(key, value),
      removeItem: key => values.delete(key),
    },
    showLogin() {}, alert(message) { throw new Error(message); },
  };
  vm.runInNewContext(html.slice(start, end), context);
  handlers['settings-btn:click']();
  assert.equal(elements['settings-dialog'].open, true);
  elements['system-message'].value = ' Bevorzuge ESP-IDF ';
  handlers['settings-form:submit']({ preventDefault() {} });
  assert.equal(values.get('ice_system_message_alice'), 'Bevorzuge ESP-IDF');
  assert.equal(elements['settings-dialog'].open, false);
  const messages = context.chatMessages(values.get('ice_system_message_alice'), [{ role: 'user', content: 'Hallo' }]);
  assert.equal(messages[0].role, 'system');
  assert.equal(messages[0].content, 'Bevorzuge ESP-IDF');
  assert.equal(messages[1].content, 'Hallo');
  context.session = { user_id: 'bob', token: 'token' };
  handlers['settings-btn:click']();
  assert.equal(elements['system-message'].value, '');
  elements['system-message'].value = 'Unverändert';
  handlers['cancel-settings:click']();
  assert.equal(values.has('ice_system_message_bob'), false);
  context.session = { user_id: 'alice', token: 'token' };
  handlers['settings-btn:click']();
  elements['system-message'].value = ' ';
  handlers['settings-form:submit']({ preventDefault() {} });
  assert.equal(values.has('ice_system_message_alice'), false);
});

function setup() {
  const handlers = {};
  const documentHandlers = {};
  let confirmed = true;
  let createCalls = 0;
  const summary = { focused: false, focus() { this.focused = true; } };
  const input = {
    value: '', focused: false,
    focus() { this.focused = true; },
    dispatchEvent() {},
    setSelectionRange(start, end) { this.selection = this.value.slice(start, end); },
  };
  const commandMenu = {
    open: true,
    addEventListener(name, callback) { handlers[name] = callback; },
    contains(target) { return target === this; },
    querySelector() { return summary; },
  };
  const context = {
    commandMenu, input,
    createUserBtn: { click() { createCalls++; } },
    document: { addEventListener(name, callback) { documentHandlers[name] = callback; } },
    confirm: () => confirmed,
    Event: class Event {},
  };
  vm.runInNewContext(html.slice(start, end), context);
  return {
    context, handlers, documentHandlers, commandMenu, input, summary,
    confirm(value) { confirmed = value; },
    createCalls() { return createCalls; },
    click(dataset) { handlers.click({ target: { closest: () => ({ dataset }) } }); },
  };
}

test('menu prepares commands, selects parameters and preserves unconfirmed drafts', () => {
  const ui = setup();
  ui.input.value = 'Entwurf';
  ui.confirm(false);
  ui.click({ command: 'hilfe' });
  assert.equal(ui.input.value, 'Entwurf');
  assert.equal(ui.commandMenu.open, true);

  ui.confirm(true);
  ui.click({ command: 'informiere dich über <Thema>', select: '<Thema>' });
  assert.equal(ui.input.value, 'informiere dich über <Thema>');
  assert.equal(ui.input.selection, '<Thema>');
  assert.equal(ui.input.focused, true);
  assert.equal(ui.commandMenu.open, false);

  ui.commandMenu.open = true;
  ui.click({ command: 'Analyse anwenden <Analyse-ID> <Vorschlag-ID>', select: '<Analyse-ID>' });
  assert.equal(ui.input.selection, '<Analyse-ID>');
  assert.equal(ui.input.value, 'Analyse anwenden <Analyse-ID> <Vorschlag-ID>');
});

test('unfinished commands are blocked without blocking complete commands', () => {
  const { context } = setup();
  for (const text of ['informiere dich über', 'informiere dich umfassend über <Thema>', 'Analyse anwenden', 'Analyse anwenden <ID>', 'Analyse anwenden 12', 'Analyse anwenden abc', 'Analyse Status <ID>']) {
    assert.equal(context.isIncompleteCommand(text), true, text);
  }
  for (const text of ['hilfe', 'Analyse Status', 'Analyse anwenden 12 34', 'informiere dich über Europa-Park']) {
    assert.equal(context.isIncompleteCommand(text), false, text);
  }
  assert.equal(context.isIncompleteCommand('Analysiere komplett neu um das Gedächtnis neu aufzubauen'), false);
});

test('admin action and closing the menu preserve the draft', () => {
  const ui = setup();
  ui.input.value = 'Entwurf';
  ui.click({ action: 'create-user' });
  assert.equal(ui.createCalls(), 1);
  assert.equal(ui.input.value, 'Entwurf');
  assert.equal(ui.commandMenu.open, false);
  ui.commandMenu.open = true;
  ui.handlers.keydown({ key: 'Escape' });
  assert.equal(ui.commandMenu.open, false);
  assert.equal(ui.summary.focused, true);
  ui.commandMenu.open = true;
  ui.documentHandlers.click({ target: {} });
  assert.equal(ui.commandMenu.open, false);
});
