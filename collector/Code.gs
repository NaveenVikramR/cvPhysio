/**
 * Receives guided tests from the cvPhysio web page and stores them in the Google Sheet
 * this script belongs to. Setup steps: docs/web_tests.md.
 *
 * The next line limits the script to this one Sheet; it can't open any other file.
 * @OnlyCurrentDoc
 */

var SHEET = 'tests';
var HEADER = ['id', 'received', 'participant', 'test', 'version', 'device', 'actual reps', 'counted live', 'problem', 'data...'];
var MAX_BODY = 3000000;    // characters; a 45 s test is about 0.2 million
var MAX_FRAMES = 6000;
var MAX_PER_DAY = 200;     // the address is public, so limit what a flood could do
var MAX_TOTAL = 1500;
var CHUNK = 45000;         // a cell holds at most 50,000 characters

/** Run this once by hand. Running it again shows the same keys. */
function setup() {
  var store = PropertiesService.getScriptProperties();
  ['TEAM_KEY', 'READ_KEY'].forEach(function (name) {
    if (!store.getProperty(name)) store.setProperty(name, (Utilities.getUuid() + Utilities.getUuid()).replace(/-/g, ''));
  });
  sheet_();
  console.log('Add this to the end of the page link for teammates:  #team=' + store.getProperty('TEAM_KEY'));
  console.log('Read key, only for the development PC, never share it:  ' + store.getProperty('READ_KEY'));
}

function doGet() { return reply_({ ok: true, message: 'cvPhysio collector is running' }); }

function doPost(e) {
  try {
    var text = e && e.postData ? e.postData.contents : '';
    if (!text || text.length > MAX_BODY) throw new Error('empty or too large');
    var body = JSON.parse(text);
    if (body.action === 'list') { check_(body, 'READ_KEY'); return reply_({ ok: true, ids: ids_() }); }
    if (body.action === 'get') { check_(body, 'READ_KEY'); return reply_({ ok: true, test: read_(body.id) }); }
    check_(body, 'TEAM_KEY');
    return reply_(save_(validate_(body)));
  } catch (error) {
    return reply_({ ok: false, error: String(error.message || error) });
  }
}

function check_(body, name) {
  var key = PropertiesService.getScriptProperties().getProperty(name);
  if (!key || body.key !== key) throw new Error('wrong link or key');
}

/** Returns a copy holding only known fields, so nothing unexpected (or the key) is stored. */
function validate_(b) {
  function need(ok, what) { if (!ok) throw new Error('bad ' + what); }
  need(b.schema === 1, 'schema');
  need(b.consent === true, 'consent');
  need(/^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$/.test(b.id), 'id');
  need(/^P\d\d$/.test(b.participant), 'participant code');
  need(/^[a-z_]{1,20}$/.test(b.test), 'test');
  need(/^[a-z_]{1,40}$/.test(b.exercise), 'exercise');
  need(/^\d{1,3} \([0-9a-z]{1,12}\)$/.test(b.version), 'version');
  need(Number.isInteger(b.actual_reps) && b.actual_reps >= 0 && b.actual_reps <= 99, 'rep count');
  need(typeof b.problem === 'boolean', 'problem flag');
  need(b.device && typeof b.device.browser === 'string' && b.device.browser.length < 500, 'device');
  need(b.go_t === null || Number.isFinite(b.go_t), 'go_t');
  need(Array.isArray(b.cues) && b.cues.length > 0 && b.cues.length <= 300, 'cues');
  need(b.live && Array.isArray(b.live.reps) && b.live.reps.length <= 300, 'live result');
  need(b.frames && Array.isArray(b.frames.t) && Array.isArray(b.frames.points), 'frames');
  need(b.frames.t.length > 0 && b.frames.t.length <= MAX_FRAMES && b.frames.t.length === b.frames.points.length, 'frame count');
  need(b.frames.t.every(Number.isInteger), 'frame times');
  need(b.frames.points.every(function (p) {
    return p === null || (Array.isArray(p) && p.length === 32 && p.every(Number.isInteger));
  }), 'frame points');
  var kept = {};
  ['schema', 'consent', 'id', 'participant', 'test', 'exercise', 'version', 'actual_reps', 'problem', 'device', 'go_t', 'cues', 'live']
    .forEach(function (name) { kept[name] = b[name]; });
  kept.frames = { t: b.frames.t, points: b.frames.points };
  return kept;
}

function save_(test) {
  var lock = LockService.getScriptLock();
  lock.waitLock(20000);
  try {
    var ids = ids_();
    if (ids.indexOf(test.id) >= 0) return { ok: true, duplicate: true }; // a repeated Send
    if (ids.length >= MAX_TOTAL) throw new Error('storage is full, tell the team');
    var store = PropertiesService.getScriptProperties();
    var now = new Date(), day = now.toISOString().slice(0, 10);
    var used = (store.getProperty('DAY') || '').split(' ');
    var today = used[0] === day ? Number(used[1]) : 0;
    if (today >= MAX_PER_DAY) throw new Error('daily limit reached, try tomorrow');

    test.received = now.toISOString();
    var packed = Utilities.base64Encode(Utilities.gzip(Utilities.newBlob(JSON.stringify(test))).getBytes());
    var browser = test.device.browser;
    var device = /iPhone|iPad/.test(browser) ? 'iPhone/iPad' : /Android/.test(browser) ? 'Android' : 'computer';
    var row = [test.id, test.received, test.participant, test.test, test.version, device, test.actual_reps, test.live.reps.length, test.problem];
    // The "z" stops a piece that starts with "+" from being read as a formula.
    for (var i = 0; i < packed.length; i += CHUNK) row.push('z' + packed.slice(i, i + CHUNK));
    var sheet = sheet_();
    if (sheet.getMaxColumns() < row.length) sheet.insertColumnsAfter(sheet.getMaxColumns(), row.length - sheet.getMaxColumns());
    sheet.appendRow(row);
    store.setProperty('DAY', day + ' ' + (today + 1));
    return { ok: true };
  } finally {
    lock.releaseLock();
  }
}

function read_(id) {
  var at = ids_().indexOf(id);
  if (at < 0) throw new Error('not found');
  var sheet = sheet_();
  var cells = sheet.getRange(at + 2, HEADER.length, 1, sheet.getLastColumn() - HEADER.length + 1).getValues()[0];
  var packed = cells.filter(String).map(function (c) { return String(c).slice(1); }).join('');
  return JSON.parse(Utilities.ungzip(Utilities.newBlob(Utilities.base64Decode(packed), 'application/x-gzip')).getDataAsString());
}

function ids_() {
  var sheet = sheet_(), rows = sheet.getLastRow() - 1;
  return rows < 1 ? [] : sheet.getRange(2, 1, rows, 1).getValues().map(function (r) { return String(r[0]); });
}

function sheet_() {
  var book = SpreadsheetApp.getActiveSpreadsheet();
  var sheet = book.getSheetByName(SHEET);
  if (!sheet) { sheet = book.insertSheet(SHEET); sheet.appendRow(HEADER); }
  return sheet;
}

function reply_(answer) {
  return ContentService.createTextOutput(JSON.stringify(answer)).setMimeType(ContentService.MimeType.JSON);
}
