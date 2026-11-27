// Run: node tests/js/test_listen.mjs   (no dependencies, no DOM). Pure helpers of static/js/listen.js
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const require = createRequire(import.meta.url);
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const L = require(path.join(root, 'static/js/listen.js'));
let n = 0;
const t = (name, fn) => { fn(); n++; console.log('ok -', name); };

t('normalizeKey ignores case, punctuation and spacing', () => {
  assert.equal(L.normalizeKey('  What is  the DEADLINE?! '), 'what is the deadline');
  assert.equal(L.normalizeKey(null), '');
  assert.equal(L.normalizeKey('क्या   समय है?'), 'क्या समय है');
});

t('isQuestionLike', () => {
  for (const q of ['Is this ready?', 'what about the budget', 'How do we ship', 'kya yeh sahi hai', 'kaise karein', 'Can we move it', 'He said "why?"'])
    assert.equal(L.isQuestionLike(q), true, q);
  for (const q of ['We will ship on Friday.', '', 'Island trip next week', 'Whatever happens', 'doing fine'])
    assert.equal(L.isQuestionLike(q), false, q);
});

t('shouldAnalyze: interval, question, nothing new', () => {
  const now = 100000;
  assert.equal(L.shouldAnalyze({ newChars: 0, lastAnalyzeAt: 0, questionPending: true }, now), '');
  assert.equal(L.shouldAnalyze({ newChars: 20, lastAnalyzeAt: now - 1000, questionPending: true }, now), 'question');
  assert.equal(L.shouldAnalyze({ newChars: 130, lastAnalyzeAt: now - 26000 }, now), 'interval');
  assert.equal(L.shouldAnalyze({ newChars: 130, lastAnalyzeAt: now - 10000 }, now), '');
  assert.equal(L.shouldAnalyze({ newChars: 50, lastAnalyzeAt: now - 60000 }, now), '');
});

t('mergeAnalysis adds, prepends and dedupes', () => {
  const s = L.newSession('s1', 1000);
  const a1 = { ok: true, summary: 'First.', questions: [{ text: 'What is the deadline?', why: 'unclear' }], responses: [{ topic: 'Auth', answer: 'Uses JWT.' }],
               actions: [{ text: 'Send the doc', owner: 'Ann' }], alert: 'Budget risk' };
  const r1 = L.mergeAnalysis(s, a1, 2000);
  assert.equal(r1.questions.length, 1); assert.equal(r1.alerts.length, 1); assert.equal(r1.checkpoint.text, 'First.');
  const a2 = { ok: true, summary: 'Second.', questions: [{ text: 'what is the deadline', why: '' }, { text: 'Who owns QA?', why: '' }], responses: [{ topic: 'Auth', answer: 'Uses JWT.' }],
               actions: [{ text: 'send the doc!', owner: '' }, { text: 'Book room', owner: '' }], alert: 'budget risk' };
  const r2 = L.mergeAnalysis(s, a2, 3000);
  assert.deepEqual(r2.questions.map(q => q.text), ['Who owns QA?']);
  assert.equal(r2.responses.length, 0); assert.equal(r2.actions.length, 1); assert.equal(r2.alerts.length, 0);
  assert.deepEqual(s.questions.map(q => q.text), ['Who owns QA?', 'What is the deadline?']);      // newest first
  assert.equal(s.checkpoints.length, 2); assert.equal(s.checkpoints[0].text, 'Second.'); assert.equal(s.summary, 'Second.');
  assert.equal(s.rounds.length, 2); assert.equal(s.rounds[0].counts.questions, 1);
  assert.equal(s.actions[0].done, false);
});

t('mergeAnalysis survives junk and caps lists', () => {
  const s = L.newSession('s2', 1);
  L.mergeAnalysis(s, null, 5);
  L.mergeAnalysis(s, { questions: 'x', responses: [null, 3, {}], actions: [{ text: '' }] }, 6);
  assert.equal(s.questions.length, 0); assert.equal(s.responses.length, 0); assert.equal(s.actions.length, 0);
  for (let i = 0; i < 260; i++) L.mergeAnalysis(s, { ok: true, summary: 'c' + i, questions: [{ text: 'q' + i }] }, 10 + i);
  assert.equal(s.questions.length, 200); assert.equal(s.checkpoints.length, 200); assert.equal(s.questions[0].text, 'q259');
});

t('mergeAnalysis keeps an unparsed answer as a response', () => {
  const s = L.newSession('s3', 1);
  const r = L.mergeAnalysis(s, { ok: false, summary: '', questions: [], responses: [{ topic: 'Assistant note', answer: 'plain text' }], actions: [], alert: '' }, 9);
  assert.equal(r.responses.length, 1); assert.equal(r.checkpoint, null); assert.equal(s.rounds[0].ok, false);
});

t('sessionToMarkdown', () => {
  const s = L.newSession('abc', Date.UTC(2026, 0, 2));
  s.repoLabel = 'My repo'; s.runner = 'gemini';
  L.mergeAnalysis(s, { ok: true, summary: 'Sum.', questions: [{ text: 'Q1?', why: 'w' }], responses: [{ topic: 'T', answer: 'A\nB' }], actions: [{ text: 'Do it', owner: 'Bo' }], alert: 'Heads up' }, 5000);
  s.actions[0].done = true; s.transcript.push({ ts: 5000, text: 'hello there' });
  const md = L.sessionToMarkdown(s);
  for (const part of ['# Listen session abc', 'Repository: My repo', '## Latest summary', 'Sum.', 'Q1?', '(why: w)', '**T**: A B', '- [x] Do it (owner: Bo)', 'Heads up', 'hello there'])
    assert.ok(md.includes(part), part);
  assert.ok(L.sessionToMarkdown({}).includes('_none_'));
});

t('errorToBanner maps statuses, kinds and named conditions', () => {
  const b = (s, body) => L.errorToBanner(s, body);
  assert.equal(b(0).id, 'server-unreachable');
  assert.deepEqual(b(400, { detail: "Unknown runner 'x'" }).actions, ['default_runner', 'change_runner']);
  assert.equal(b(400, { detail: 'Nothing to analyze' }).id, 'bad-request');
  assert.equal(b(401, { detail: 'bad key' }).id, 'auth');
  assert.equal(b(402, { detail: 'out of credits' }).actions[0], 'change_runner');
  assert.equal(b(404, { detail: 'Repo gone' }).actions[0], 'focus_repo');
  assert.equal(b(499).id, 'cancelled');
  assert.equal(b(503, {}).id, 'unavailable');
  assert.deepEqual(b(504, { detail: 'slow', kind: 'timeout' }).actions, ['retry', 'change_runner']);
  assert.equal(b(500, { detail: 'boom' }).id, 'server-error');
  assert.equal(b(undefined, { kind: 'quota' }).id, 'quota');
  assert.equal(b(504, { detail: 'slow' }).message, 'slow');
  for (const k of ['mic-denied', 'mic-lost', 'no-speech-api', 'sr-stuck', 'sr-network', 'offline', 'no-repo', 'runner-unconfigured', 'tab-hidden', 'fallback-browser', 'lists-failed']) {
    const x = b(k, {}); assert.equal(x.id, k); assert.ok(x.title && x.message);
  }
  assert.ok(b('sr-stuck').title.includes('keeps stopping'));
  assert.ok(b('no-repo').actions.includes('focus_repo'));
});

t('encodeWav writes a 16 kHz mono header', () => {
  const w = L.encodeWav(new Float32Array(48000).fill(0.5), 48000, 16000);
  const v = new DataView(w.buffer);
  assert.equal(String.fromCharCode(...w.slice(0, 4)), 'RIFF'); assert.equal(v.getUint32(24, true), 16000); assert.equal(v.getUint32(40, true), 16000 * 2);
});

console.log(`\n${n} passed`);
