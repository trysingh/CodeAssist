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
  const ins = b('insecure-origin', { detail: 'http://192.168.1.5:10001' });
  assert.equal(ins.id, 'insecure-origin'); assert.equal(ins.level, 'error');
  assert.ok(ins.message.includes('http://192.168.1.5:10001') && ins.message.includes('https'));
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

t('listMics: audioinput only, no pseudo ids, numbered fallback labels, deduped', () => {
  const m = L.listMics([
    { kind: 'audioinput', deviceId: 'default', label: 'Default - Headset' }, { kind: 'audioinput', deviceId: 'communications', label: 'Comms' },
    { kind: 'audioinput', deviceId: 'a1', label: 'USB Mic' }, { kind: 'audioinput', deviceId: 'a1', label: 'USB Mic' },
    { kind: 'videoinput', deviceId: 'v1', label: 'Cam' }, { kind: 'audiooutput', deviceId: 'o1', label: 'Speaker' },
    { kind: 'audioinput', deviceId: 'b2', label: '' }, null]);
  assert.deepEqual(m, [{ id: 'a1', label: 'USB Mic' }, { id: 'b2', label: 'Microphone 2' }]);
  assert.deepEqual(L.listMics(undefined), []);
});
t('resolveMic: default / id / label / missing', () => {
  const mics = [{ id: 'a1', label: 'USB Mic' }, { id: 'b2', label: 'Webcam Mic' }];
  assert.deepEqual(L.resolveMic(null, mics), { id: '', label: '', status: 'default' });
  assert.deepEqual(L.resolveMic({ id: '', label: '' }, mics), { id: '', label: '', status: 'default' });
  assert.deepEqual(L.resolveMic({ id: 'b2', label: 'old' }, mics), { id: 'b2', label: 'Webcam Mic', status: 'matched-id' });
  assert.deepEqual(L.resolveMic({ id: 'zz', label: 'USB Mic' }, mics), { id: 'a1', label: 'USB Mic', status: 'matched-label' });
  assert.deepEqual(L.resolveMic({ id: 'zz', label: 'Gone' }, mics), { id: '', label: 'Gone', status: 'missing' });
});
t('micConstraints: exact deviceId only when a mic is chosen', () => {
  assert.deepEqual(L.micConstraints(''), { echoCancellation: true, noiseSuppression: true });
  assert.deepEqual(L.micConstraints('a1'), { echoCancellation: true, noiseSuppression: true, deviceId: { exact: 'a1' } });
});

// ---- attention guard
const MIN = 60000;
t('shouldAnalyze honours a longer gap (off-topic)', () => {
  const now = 1e6;
  assert.equal(L.shouldAnalyze({ newChars: 130, lastAnalyzeAt: now - 26000, gapMs: 120000 }, now), '');
  assert.equal(L.shouldAnalyze({ newChars: 130, lastAnalyzeAt: now - 121000, gapMs: 120000 }, now), 'interval');
  assert.equal(L.shouldAnalyze({ newChars: 130, lastAnalyzeAt: now - 26000, gapMs: 0 }, now), 'interval');
});

t('attentionSettings: defaults, valid overrides, junk ignored, 0 = off', () => {
  const d = L.attentionSettings(null);
  assert.deepEqual([d.idleOnTopicMin, d.idleOffTopicMin, d.hiddenMin, d.sessionLimitMin, d.maxCallsPerHour, d.offTopicRounds, d.offTopicSensitivity], [15, 5, 2, 90, 60, 3, 'med']);
  const s = L.attentionSettings({ idleOnTopicMin: 0, hiddenMin: '5', sessionLimitMin: -1, maxCallsPerHour: 120, offTopicSensitivity: 'high', bogus: 1 });
  assert.equal(s.idleOnTopicMin, 0); assert.equal(s.hiddenMin, 2); assert.equal(s.sessionLimitMin, 90); assert.equal(s.maxCallsPerHour, 120); assert.equal(s.offTopicSensitivity, 'high'); assert.equal(s.bogus, undefined);
  assert.equal(L.attentionSettings({ offTopicSensitivity: 'nope' }).offTopicSensitivity, 'med');
});

t('attentionDue: idle on topic / off-topic, hidden, session limit, off switches', () => {
  const now = 10 * 60 * MIN, base = { listening: true, offTopic: false, lastInteraction: now, hiddenSince: 0, listenMs: 0 };
  const due = (o, set) => L.attentionDue(Object.assign({}, base, o), now, set);
  assert.equal(due({}), null);
  assert.equal(due({ lastInteraction: now - 14 * MIN }), null);
  assert.deepEqual(due({ lastInteraction: now - 15 * MIN }), { reason: 'idle', minutes: 15 });
  assert.equal(due({ lastInteraction: now - 6 * MIN }), null);
  assert.deepEqual(due({ lastInteraction: now - 5 * MIN, offTopic: true }), { reason: 'idle-offtopic', minutes: 5 });
  assert.equal(due({ lastInteraction: now - 4 * MIN, offTopic: true }), null);
  // hidden: needs BOTH hidden >= 2 min and no interaction for that long
  assert.equal(due({ hiddenSince: now - 3 * MIN, lastInteraction: now - 1 * MIN }), null);
  assert.equal(due({ hiddenSince: now - 1 * MIN, lastInteraction: now - 5 * MIN }), null);
  assert.deepEqual(due({ hiddenSince: now - 2 * MIN, lastInteraction: now - 2 * MIN }), { reason: 'hidden', minutes: 2 });
  assert.deepEqual(due({ listenMs: 90 * MIN }), { reason: 'session-limit', minutes: 90 });
  assert.equal(due({ listenMs: 89 * MIN }), null);
  // not listening -> never
  assert.equal(due({ listening: false, lastInteraction: 0, listenMs: 999 * MIN }), null);
  // off (0) disables a rule; custom values apply
  assert.equal(due({ lastInteraction: now - 60 * MIN }, { idleOnTopicMin: 0 }), null);
  assert.equal(due({ listenMs: 500 * MIN }, { sessionLimitMin: 0 }), null);
  assert.equal(due({ hiddenSince: now - 30 * MIN, lastInteraction: 0 }, { hiddenMin: 0, idleOnTopicMin: 0 }), null);
  assert.equal(due({ lastInteraction: now - 10 * MIN }, { idleOnTopicMin: 10 }).reason, 'idle');
  assert.equal(due({ lastInteraction: now - 2 * MIN, offTopic: true }, { idleOffTopicMin: 2 }).reason, 'idle-offtopic');
});

t('attentionLabel', () => {
  const now = 100 * MIN, s = { listening: true, lastInteraction: now, hiddenSince: 0 };
  assert.equal(L.attentionLabel(s, now), 'active');
  assert.equal(L.attentionLabel(Object.assign({}, s, { lastInteraction: now - 3.5 * MIN }), now), 'idle 3m');
  assert.equal(L.attentionLabel(Object.assign({}, s, { hiddenSince: now - 1.2 * MIN, lastInteraction: now - 1.2 * MIN }), now), 'hidden 1m');
  assert.equal(L.attentionLabel({ listening: false }, now), 'off');
  assert.equal(L.attentionLabel({ listening: false, paused: true }, now), 'paused');
});

t('isLowContent: fillers and short chatter are skipped, real content is not', () => {
  assert.equal(L.isLowContent(''), true); assert.equal(L.isLowContent(null), true);
  assert.equal(L.isLowContent('um uh ok yeah hmm haan accha theek hai ji ok ok yeah um uh hmm accha'), true);
  assert.equal(L.isLowContent('We should ship the payment service on Friday'), true);                    // 8 words
  assert.equal(L.isLowContent('Okay so um we should ship the payment service on Friday after the QA team signs off on it'), false);
  assert.equal(L.isLowContent('one two three four five six seven eight nine ten eleven'), true);        // 11
  assert.equal(L.isLowContent('one two three four five six seven eight nine ten eleven twelve'), false);  // 12
  assert.equal(L.isLowContent('ok ok ok ' + 'word '.repeat(11)), true); assert.equal(L.isLowContent('ok ok ok ' + 'word '.repeat(12)), false);
  assert.equal(L.isLowContent('यह एक परीक्षा है और हम इसे कल सुबह तक पूरा करेंगे ताकि सब ठीक रहे आज'), false);
});

t('updateTopicState: enter after 3 off rounds, exit after 1 on-topic round, gap', () => {
  const set = { offTopicRounds: 3, offTopicSensitivity: 'med', offTopicGapMs: 120000 };
  let st = { offTopic: false, streak: 0 };
  const off = { ok: true, on_topic: false, relevance: 0.1 }, on = { ok: true, on_topic: true, relevance: 0.9 };
  st = L.updateTopicState(st, off, set); assert.deepEqual([st.offTopic, st.streak, st.changed, st.muted, st.gapMs], [false, 1, '', false, 25000]);
  st = L.updateTopicState(st, off, set); assert.equal(st.offTopic, false);
  st = L.updateTopicState(st, on, set); assert.equal(st.streak, 0);                                     // an on-topic round resets the streak
  for (let i = 0; i < 2; i++) st = L.updateTopicState(st, off, set);
  assert.equal(st.offTopic, false);
  st = L.updateTopicState(st, off, set); assert.deepEqual([st.offTopic, st.changed, st.muted, st.gapMs], [true, 'entered', true, 120000]);
  st = L.updateTopicState(st, off, set); assert.deepEqual([st.offTopic, st.changed, st.muted], [true, '', true]);
  st = L.updateTopicState(st, on, set); assert.deepEqual([st.offTopic, st.changed, st.muted, st.streak, st.gapMs], [false, 'exited', false, 0, 25000]);
});

t('updateTopicState: relevance threshold by sensitivity, defaults, unparsed rounds', () => {
  const r = (rel, sens) => L.updateTopicState({ offTopic: false, streak: 2 }, { ok: true, on_topic: true, relevance: rel }, { offTopicRounds: 3, offTopicSensitivity: sens }).offTopic;
  assert.equal(r(0.3, 'med'), true); assert.equal(r(0.4, 'med'), false);
  assert.equal(r(0.3, 'low'), false); assert.equal(r(0.15, 'low'), true);
  assert.equal(r(0.45, 'high'), true); assert.equal(r(0.55, 'high'), false);
  const plain = { offTopicRounds: 3, offTopicThreshold: 0.6 };
  assert.equal(L.updateTopicState({ streak: 2 }, { relevance: 0.5 }, plain).offTopic, true);
  assert.equal(L.updateTopicState({ streak: 2 }, {}, plain).offTopic, false);                               // missing fields = on topic
  assert.equal(L.updateTopicState({ streak: 2 }, null, null).offTopic, false);
  const kept = L.updateTopicState({ offTopic: true, streak: 3 }, { ok: false, summary: '' }, {});
  assert.deepEqual([kept.offTopic, kept.changed, kept.muted, kept.gapMs], [true, '', false, 120000]);      // unparsed answer: no change
  assert.equal(L.updateTopicState({ streak: 0 }, { ok: true, on_topic: false }, { offTopicRounds: 1 }).changed, 'entered');
});

t('callBudget: rolling hour, 80 % warn, 100 % reached, no limit', () => {
  const now = 10 * 3600000, ts = n => Array.from({ length: n }, (_, i) => now - i * 1000);
  assert.deepEqual(L.callBudget(ts(10), now, 60), { count: 10, max: 60, state: 'ok' });
  assert.equal(L.callBudget(ts(47), now, 60).state, 'ok'); assert.equal(L.callBudget(ts(48), now, 60).state, 'warn');
  assert.equal(L.callBudget(ts(59), now, 60).state, 'warn'); assert.equal(L.callBudget(ts(60), now, 60).state, 'reached');
  const old = ts(60).map(t => t - 3500000);                                                               // 58 min old: still counted
  assert.equal(L.callBudget(old, now, 60).state, 'reached');
  assert.equal(L.callBudget(old.map(t => t - 200000), now, 60).count, 0);                                  // older than an hour: dropped
  assert.equal(L.callBudget([now + 5000, 'x', null], now, 60).count, 0);
  assert.deepEqual(L.callBudget(ts(500), now, 0), { count: 500, max: 0, state: 'ok' });
  assert.equal(L.callBudget(undefined, now, 60).count, 0);
});

t('isStalled: lost recognition / ended track / silent while hidden', () => {
  const now = 1e6, ok = { listening: true, mode: 'browser', hasRecog: true, trackLive: true, hiddenSince: 0, lastAlive: now };
  const st = o => L.isStalled(Object.assign({}, ok, o), now);
  assert.equal(st({}), false); assert.equal(st({ listening: false, hasRecog: false }), false);
  assert.equal(st({ hasRecog: false }), true); assert.equal(st({ mode: 'server', hasRecog: false }), false);
  assert.equal(st({ trackLive: false }), true); assert.equal(st({ trackLive: undefined }), false);
  assert.equal(st({ hiddenSince: now - 20000, lastAlive: now - 20000 }), false);                         // hidden only 20 s
  assert.equal(st({ hiddenSince: now - 60000, lastAlive: now - 40000 }), true);                          // nothing for 40 s
  assert.equal(st({ hiddenSince: now - 60000, lastAlive: now - 5000 }), false);                          // still alive
});

t('errorToBanner: attention guard banners', () => {
  const s = L.errorToBanner('stalled', { detail: '10:00–10:05' });
  assert.equal(s.id, 'stalled'); assert.deepEqual(s.actions, ['resume_listening']); assert.ok(s.message.includes('10:00–10:05') && /screen was off/.test(s.message)); assert.equal(s.level, 'error');
  const w = L.errorToBanner('calls-warn', { detail: '48 of 60' });
  assert.equal(w.level, 'warn'); assert.ok(w.message.includes('48 of 60'));
  const l = L.errorToBanner('calls-limit', { detail: '60 of 60' });
  assert.equal(l.title, 'Hourly analysis limit reached'); assert.deepEqual(l.actions, ['raise_limit', 'analyze_now']);
});

t('sessions carry a topic', () => {
  assert.equal(L.newSession('x', 1).topic, '');
});

console.log(`\n${n} passed`);
