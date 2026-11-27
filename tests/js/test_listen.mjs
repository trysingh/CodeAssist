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

t('mergeAnalysis: no blank history rounds, no duplicate checkpoints', () => {
  const s = L.newSession('sb', 1);
  L.mergeAnalysis(s, { ok: true, summary: 'Plan agreed.', questions: [{ text: 'Who signs off?' }] }, 10);
  assert.equal(s.rounds.length, 1); assert.equal(s.checkpoints.length, 1);
  // same summary + duplicate question only -> nothing new -> no round, no checkpoint
  L.mergeAnalysis(s, { ok: true, summary: 'plan agreed', questions: [{ text: 'who signs off' }] }, 20);
  assert.equal(s.rounds.length, 1); assert.equal(s.checkpoints.length, 1);
  // empty / junk / off-topic-muted analyses -> no round
  L.mergeAnalysis(s, null, 30); L.mergeAnalysis(s, {}, 31); L.mergeAnalysis(s, { ok: false, summary: '  ', responses: [] }, 32);
  L.mergeAnalysis(s, { ok: true, summary: '', questions: [], responses: [], actions: [], alert: '' }, 33);
  assert.equal(s.rounds.length, 1);
  // new summary alone counts; round summary is only set when the checkpoint is new
  L.mergeAnalysis(s, { ok: true, summary: 'Moved to rollout.' }, 40);
  assert.equal(s.rounds.length, 2); assert.equal(s.rounds[0].summary, 'Moved to rollout.');
  L.mergeAnalysis(s, { ok: true, summary: 'Moved to rollout.', actions: [{ text: 'Book CAB slot' }] }, 50);
  assert.equal(s.rounds.length, 3); assert.equal(s.rounds[0].summary, ''); assert.equal(s.rounds[0].counts.actions, 1);
  assert.ok(s.rounds.every(r => r.summary || Object.values(r.counts).some(Boolean)));
});

t('isEmptySession', () => {
  assert.equal(L.isEmptySession(null), true);
  assert.equal(L.isEmptySession(L.newSession('e', 1)), true);
  const s = L.newSession('e2', 1); s.transcript.push({ text: 'hello', ts: 2 });
  assert.equal(L.isEmptySession(s), false);
  const t2 = L.newSession('e3', 1); t2.summary = 'x'; assert.equal(L.isEmptySession(t2), false);
  assert.equal(L.isEmptySession({ id: 'junk' }), true);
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

/* ---- read aloud: spoken text, chunks, queue, echo, voice */
const S = L.toSpeakable;
t('toSpeakable: markdown link speaks the label only', () => {
  assert.equal(S('See [the docs](https://docs.python.org/3/library/re.html?x=1#a) for details.'), 'See the docs for details.');
});
t('toSpeakable: bare URL with trailing ")." keeps the punctuation, never reads the path', () => {
  const s = S('Details (see https://developer.mozilla.org/en-US/docs/Web/API?q=1#top).');
  assert.equal(s, 'Details (see link to MDN).'); assert.ok(!/https|docs\/|q=1/.test(s));
});
t('toSpeakable: GitHub repo URL', () => {
  assert.equal(S('Code: https://github.com/anthropics/claude-code/issues/12'), 'Code: link to GitHub, claude code.');
  assert.equal(S('https://github.com/anthropics'), 'link to GitHub.');
});
t('toSpeakable: friendly host names', () => {
  assert.equal(S('https://www.stackoverflow.com/q/1'), 'link to Stack Overflow.');
  assert.equal(S('https://learn.microsoft.com/en-us/x'), 'link to Microsoft Learn.');
  assert.equal(S('https://en.wikipedia.org/wiki/X'), 'link to Wikipedia.');
  assert.equal(S('https://www.youtube.com/watch?v=abc'), 'link to YouTube.');
  assert.equal(S('https://docs.python.org/3/'), 'link to Python docs.');
  assert.equal(S('www.example.org/a/b'), 'link to example.org.');
});
t('toSpeakable: several links in a row', () => {
  assert.equal(S('Try https://github.com/a/b and https://developer.mozilla.org/x'), 'Try links to GitHub, b and MDN.');
  assert.equal(S('https://a.com/1, https://b.com/2, https://c.com/3'), '3 links.');
  assert.equal(S('https://a.com/1 https://a.com/2'), '2 links.');
});
t('toSpeakable: localhost and IP are a local link', () => {
  assert.equal(S('Open http://localhost:8766/listen now'), 'Open a local link now.');
  assert.equal(S('Open http://192.168.1.5:8000/x now'), 'Open a local link now.');
});
t('toSpeakable: email', () => {
  assert.equal(S('Write to priya.k@corp.co.in today'), 'Write to email to corp today.');
  assert.equal(S('me@gmail.com'), 'email to gmail.');
});
t('toSpeakable: fenced code is omitted (also unterminated)', () => {
  const s = S('Run this:\n```bash\nnpm install\nrm -rf x\n```\nThen restart.');
  assert.equal(s, 'Run this: (code block omitted, see screen). Then restart.');
  assert.ok(S('Try:\n```js\nlet a = 1;').includes('code block omitted'));
});
t('toSpeakable: inline code identifiers and file names', () => {
  assert.equal(S('Call `getUserId()` then `parse_json_data`.'), 'Call get User Id then parse json data.');
  assert.equal(S('Edit `listen.js` and `package.json`'), 'Edit listen J S file and package JSON file.');
  assert.equal(S('Use `os.path.join`'), 'Use os dot path dot join.');
  assert.equal(S('The `my-cool-flag` option'), 'The my cool flag option.');
});
t('toSpeakable: long hashes and UUIDs become "an ID"', () => {
  assert.equal(S('Commit 3f2a9c1d8e7b6a5f4c3d2e1f broke it'), 'Commit an ID broke it.');
  assert.equal(S('id 123e4567-e89b-12d3-a456-426614174000.'), 'id an ID.');
  assert.equal(S('Use `a1b2c3d4e5f6a7b8c9`'), 'Use an ID.');
  assert.equal(S('internationalization is fine'), 'internationalization is fine.');
});
t('toSpeakable: Windows and unix paths', () => {
  assert.equal(S('Open C:\\Users\\me\\src\\app.py now'), 'Open app Python file now.');
  assert.equal(S('Edit static/js/listen.js.'), 'Edit listen J S file.');
  assert.equal(S('Look in /usr/local/bin please'), 'Look in a file path please.');
  assert.equal(S('Use `/etc/app.log`'), 'Use app log file.');
  assert.equal(S('input/output and TCP/IP'), 'input/output and TCP/IP.');
});
t('toSpeakable: abbreviations and symbols', () => {
  assert.equal(S('Use API & SQL, e.g. JSON, i.e. text, etc.'), 'Use API and SQL, for example JSON, that is text, et cetera.');
  assert.equal(S('a -> b, c => d, x >= 3, y <= 4'), 'a to b, c to d, x at least 3, y at most 4.');
  assert.equal(S('about ~5 items, 50% done, 2x faster, x3 cost'), 'about about 5 items, 50 percent done, 2 times faster, 3 times cost.');
  assert.equal(S('Released v1.2.3 and v2'), 'Released version 1.2.3 and version 2.');
  assert.equal(S('x86 and 0x2F stay'), 'x86 and 0x2F stay.');
  assert.equal(S('Issue #42 in C# and SSO/KYC for PFM'), 'Issue number 42 in C sharp and SSO/KYC for PFM.');
});
t('toSpeakable: ISO dates, times, currency', () => {
  assert.equal(S('Due 2026-11-27 at 13:48'), 'Due 27 November 2026 at 13:48.');
  assert.equal(S('Id 2026-13-45 is not a date'), 'Id 2026-13-45 is not a date.');
  assert.equal(S('Budget ₹1,20,000, or $5, or $2.5M, or €30 and Rs. 500.'), 'Budget 1,20,000 rupees, or 5 dollars, or 2.5 million dollars, or 30 euros and 500 rupees.');
});
t('toSpeakable: markdown, lists, tables and emoji are flattened to sentences', () => {
  const s = S('## Plan\n- first **bold** item\n- second `x`\n1. third\n> quoted line\n| a | b |\n|---|---|\n| 1 | 2 |\n🚀 Done ✓');
  assert.equal(s, 'Plan. first bold item. second x. third. quoted line. a, b. 1, 2. Done.');
  assert.equal(S('wrapped\nacross two lines\n\nnew paragraph'), 'wrapped across two lines. new paragraph.');
});
t('toSpeakable: kind prefixes', () => {
  assert.equal(S('Why now?', { kind: 'questions' }), 'Question to ask: Why now?');
  assert.equal(S('Disk is full', { kind: 'alerts' }), 'Alert: Disk is full.');
  assert.equal(S('Send the deck', { kind: 'actions', owner: 'Priya' }), 'Action for Priya: Send the deck.');
  assert.equal(S('Send the deck', { kind: 'actions' }), 'Action: Send the deck.');
  assert.equal(S('Answer text', { kind: 'responses', topic: 'Cloud **costs**' }), 'Prepared response on Cloud costs: Answer text.');
  assert.equal(S('', { kind: 'alerts' }), '');
});
t('toSpeakable: never throws on weird input', () => {
  for (const v of [null, undefined, 12, {}, [], NaN, '\u0000\u0001\u0002', '`', '```', '[](', 'https://', 'a'.repeat(50000), '(((' + 'https://x.com/'.repeat(300)])
    assert.equal(typeof S(v, { kind: 'responses', topic: v }), 'string');
  assert.equal(S({ toString() { throw new Error('boom'); } }), '');
  assert.equal(S(Object.create(null)), '');
});

t('splitForSpeech: sentence boundaries and sizes', () => {
  assert.deepEqual(L.splitForSpeech('One. Two! Three?'), ['One. Two! Three?']);
  const text = Array.from({ length: 12 }, (_, i) => 'This is sentence number ' + i + ' of the answer.').join(' ');
  const parts = L.splitForSpeech(text);
  assert.ok(parts.length > 1 && parts.every(p => p.length <= 200), parts.map(p => p.length).join());
  assert.ok(parts.every(p => /[.!?]$/.test(p)));
  assert.equal(parts.join(' '), text);
  assert.deepEqual(L.splitForSpeech(''), []); assert.deepEqual(L.splitForSpeech(null), []);
});
t('splitForSpeech: long sentence breaks at clauses, then spaces, then mid-word', () => {
  const clause = 'alpha beta gamma delta, '.repeat(20).trim();
  const a = L.splitForSpeech(clause, 100);
  assert.ok(a.length >= 5 && a.every(p => p.length <= 100));
  const b = L.splitForSpeech('word '.repeat(100).trim(), 50);
  assert.ok(b.every(p => p.length <= 50) && b.join(' ') === 'word '.repeat(100).trim());
  const c = L.splitForSpeech('x'.repeat(450));
  assert.deepEqual(c.map(p => p.length), [200, 200, 50]);
  assert.deepEqual(L.splitForSpeech('3.5 percent is fine. Next'), ['3.5 percent is fine. Next']);
});
t('capSpeech: cuts a long text and says the rest is on screen', () => {
  assert.equal(L.capSpeech('short'), 'short');
  const long = 'A sentence that goes on. '.repeat(300), c = L.capSpeech(long);
  assert.ok(c.length <= 3000 + 30 && c.endsWith('\u2026and more on screen.'), c.length);
  assert.ok(c.startsWith('A sentence that goes on.'));
  assert.ok(L.capSpeech('x'.repeat(5000)).endsWith('\u2026and more on screen.'));
});
t('enqueueSpeech: alerts go ahead of questions (in arrival order), duplicates are dropped', () => {
  const q = [];
  L.enqueueSpeech(q, { kind: 'questions', text: 'Q one?' });
  L.enqueueSpeech(q, { kind: 'questions', text: 'Q two?' });
  L.enqueueSpeech(q, { kind: 'alerts', text: 'Alert A' });
  L.enqueueSpeech(q, { kind: 'alerts', text: 'Alert B' });
  L.enqueueSpeech(q, { kind: 'questions', text: 'q one' });          // same words as the pending "Q one?"
  L.enqueueSpeech(q, { kind: 'alerts', text: '  ' }); L.enqueueSpeech(q, null);
  assert.deepEqual(q.map(x => x.text), ['Alert A', 'Alert B', 'Q one?', 'Q two?']);
  assert.deepEqual(L.enqueueSpeech(null, { kind: 'alerts', text: 'x' }).map(x => x.text), ['x']);
});
t('isEcho: our own voice vs a real person', () => {
  const said = 'Question to ask: what is the rollout date for the Pune data centre?';
  assert.equal(L.isEcho('what is the rollout date for the', said), true);
  assert.equal(L.isEcho('rollout date for the pune data centre', said), true);
  assert.equal(L.isEcho('can we move the budget review to friday', said), false);
  assert.equal(L.isEcho('rollout', said), false);                      // one word: not enough to call it an echo
  assert.equal(L.isEcho('', said), false); assert.equal(L.isEcho('what is the date', ''), false);
  assert.equal(L.isEcho('rollout date budget friday', said), false);   // 2 of 4 words
});
t('pickVoice and voiceSettings', () => {
  const v = [{ name: 'Online US', lang: 'en-US', localService: false }, { name: 'Local US', lang: 'en-US', localService: true }, { name: 'Local GB', lang: 'en_GB', localService: true },
             { name: 'Hindi', lang: 'hi-IN', localService: true }, { name: 'Local IN', lang: 'en-IN', localService: true }];
  assert.equal(L.pickVoice(v, '').name, 'Local IN');
  assert.equal(L.pickVoice(v.slice(0, 3), '').name, 'Local GB');
  assert.equal(L.pickVoice(v, 'Hindi').name, 'Hindi');
  assert.equal(L.pickVoice(v, 'Gone').name, 'Local IN');
  assert.equal(L.pickVoice([{ name: 'Online US', lang: 'en-US', localService: false }, { name: 'Hindi', lang: 'hi-IN', localService: true }], '').name, 'Online US');
  assert.equal(L.pickVoice([{ name: 'Hindi', lang: 'hi-IN' }], ''), null); assert.equal(L.pickVoice(null, ''), null);
  assert.deepEqual(L.voiceSettings(null), { name: '', rate: 1 });
  assert.deepEqual(L.voiceSettings({ name: 'X', rate: 5 }), { name: 'X', rate: 1.4 });
  assert.deepEqual(L.voiceSettings({ name: 7, rate: 0.1 }), { name: '', rate: 0.8 });
  assert.deepEqual(L.voiceSettings({ rate: 'fast' }), { name: '', rate: 1 });
  assert.equal(L.voiceSettings({ rate: '1.2' }).rate, 1.2);
});

/* ---- markdown (parseMarkdown) */
const md = x => L.parseMarkdown(x), inl = x => md(x)[0].c, txt = ns => ns.map(x => x.v != null ? x.v : txt(x.c || [])).join('');
const LLAMA = "…check Meta's download page for access. [Meta Llama models repository](https://github.com/meta-llama/llama-models) [Meta Llama downloads](https://ai.meta.com/resources/models-and-libraries/llama-downloads/)";

t('markdown: the Llama answer is a paragraph with text and two links', () => {
  const b = md(LLAMA); assert.equal(b.length, 1); assert.equal(b[0].t, 'p');
  const links = b[0].c.filter(x => x.t === 'link');
  assert.equal(b[0].c[0].t, 'text'); assert.equal(links.length, 2);
  assert.equal(links[0].href, 'https://github.com/meta-llama/llama-models'); assert.equal(txt(links[0].c), 'Meta Llama models repository'); assert.equal(links[0].host, 'github.com');
  assert.equal(links[1].href, 'https://ai.meta.com/resources/models-and-libraries/llama-downloads/'); assert.equal(txt(links[1].c), 'Meta Llama downloads'); assert.equal(links[1].host, 'ai.meta.com');
});
t('markdown: bare URL drops trailing ")." and shows host + path', () => {
  const c = inl('See (https://github.com/meta-llama/llama-models).'), l = c.find(x => x.t === 'link');
  assert.equal(l.href, 'https://github.com/meta-llama/llama-models'); assert.equal(txt(l.c), 'github.com/meta-llama/llama-models'); assert.equal(l.bare, true);
  assert.equal(c[c.length - 1].v, ').');
  assert.equal(inl('Go to https://example.com/a, then https://example.com/b!').filter(x => x.t === 'link').map(x => x.href).join(' '), 'https://example.com/a https://example.com/b');
});
t('markdown: balanced parentheses stay inside a bare URL (wikipedia)', () => {
  const l = inl('Read https://en.wikipedia.org/wiki/Llama_(disambiguation).').find(x => x.t === 'link');
  assert.equal(l.href, 'https://en.wikipedia.org/wiki/Llama_(disambiguation)');
  const m = inl('[w](https://en.wikipedia.org/wiki/Llama_(animal)) and more').find(x => x.t === 'link');
  assert.equal(m.href, 'https://en.wikipedia.org/wiki/Llama_(animal)');
});
t('markdown: javascript:, data:, vbscript:, file: and relative links become plain text', () => {
  for (const u of ['javascript:alert(1)', 'JaVaScRiPt:alert(1)', 'data:text/html,<b>x</b>', 'vbscript:msgbox(1)', 'file:///etc/passwd', '/relative/path', '//evil.com/x', '  javascript:alert(1)', 'java\tscript:alert(1)']) {
    const c = inl('a [click me](' + (/\s/.test(u) ? '<' + u + '>' : u) + ') b');
    assert.equal(c.some(x => x.t === 'link'), false, u); assert.equal(txt(c), 'a click me b', u);
  }
  assert.equal(L.safeHref('javascript:alert(1)'), ''); assert.equal(L.safeHref('mailto:a@b.co'), 'mailto:a@b.co'); assert.equal(L.safeHref('HTTPS://A.B/x y'), 'HTTPS://A.B/x%20y');
});
t('markdown: autolinks <https://..> and <mailto>', () => {
  const l = inl('x <https://example.com/a?b=1> y <me@example.com> z <javascript:alert(1)>');
  const ls = l.filter(x => x.t === 'link');
  assert.deepEqual(ls.map(x => x.href), ['https://example.com/a?b=1', 'mailto:me@example.com']);
  assert.ok(txt(l).includes('<javascript:alert(1)>'));
});
t('markdown: nested emphasis, strong, strike', () => {
  const c = inl('**bold and *italic* inside** and ~~gone~~ and __also__ and _it_');
  assert.equal(c[0].t, 'b'); assert.deepEqual(c[0].c.map(x => x.t), ['text', 'i', 'text']); assert.equal(txt(c[0].c[1].c), 'italic');
  assert.equal(c.find(x => x.t === 's').c[0].v, 'gone'); assert.equal(c.filter(x => x.t === 'b').length, 2); assert.equal(c.filter(x => x.t === 'i').length, 1);
});
t('markdown: snake_case, 2*3*4 and lone markers stay literal', () => {
  assert.deepEqual(inl('use snake_case_name and my_var_2 here'), [{ t: 'text', v: 'use snake_case_name and my_var_2 here' }]);
  assert.deepEqual(inl('2*3*4 = 24 and 5 * 6 * 7'), [{ t: 'text', v: '2*3*4 = 24 and 5 * 6 * 7' }]);
  assert.deepEqual(inl('use *args and **kwargs'), [{ t: 'text', v: 'use *args and **kwargs' }]);
});
t('markdown: inline code keeps markers and backslash escapes work', () => {
  const c = inl('run `a*b*c` and ``x ` y`` ok'); const codes = c.filter(x => x.t === 'code');
  assert.deepEqual(codes.map(x => x.v), ['a*b*c', 'x ` y']); assert.equal(c.some(x => x.t === 'i'), false);
  assert.deepEqual(inl('\\*not italic\\* and \\[x\\](nope) \\_'), [{ t: 'text', v: '*not italic* and [x](nope) _' }]);
});
t('markdown: HTML in model text stays literal text', () => {
  const b = md('hi <img src=x onerror=alert(1)> <script>alert(1)</script> <b>bold</b>');
  assert.equal(b.length, 1); assert.equal(b[0].t, 'p'); assert.deepEqual(b[0].c, [{ t: 'text', v: 'hi <img src=x onerror=alert(1)> <script>alert(1)</script> <b>bold</b>' }]);
});
t('markdown: fenced code block with language', () => {
  const b = md('Before\n```js\nconst a = 1;\n\nif (a) { *x* }\n```\nAfter');
  assert.deepEqual(b.map(x => x.t), ['p', 'code', 'p']); assert.equal(b[1].lang, 'js'); assert.equal(b[1].text, 'const a = 1;\n\nif (a) { *x* }');
});
t('markdown: unclosed fence runs to the end; tilde fence; no language', () => {
  const b = md('```\nline1\nline2'); assert.equal(b.length, 1); assert.equal(b[0].t, 'code'); assert.equal(b[0].lang, ''); assert.equal(b[0].text, 'line1\nline2');
  assert.equal(md('~~~py\nx\n~~~')[0].lang, 'py');
});
t('markdown: ordered list with a nested bullet list', () => {
  const b = md('1. First\n   - sub a\n   - sub b\n2. Second\n3. Third'); assert.equal(b.length, 1); assert.equal(b[0].t, 'ol'); assert.equal(b[0].items.length, 3);
  assert.equal(txt(b[0].items[0].c), 'First'); assert.equal(b[0].items[0].blocks[0].t, 'ul'); assert.equal(b[0].items[0].blocks[0].items.length, 2);
  assert.equal(md('3. a\n4. b')[0].start, 3);
});
t('markdown: bullet lists with -, * and +, and two-space nesting', () => {
  for (const m of ['-', '*', '+']) { const b = md(m + ' one\n' + m + ' two'); assert.equal(b[0].t, 'ul'); assert.equal(b[0].items.length, 2); }
  const b = md('- a\n  - b\n    - c\n- d'); assert.equal(b[0].items.length, 2); assert.equal(b[0].items[0].blocks[0].items[0].blocks[0].t, 'ul');
  assert.equal(md('**Title** is bold')[0].t, 'p'); assert.equal(md('1.5 million users')[0].t, 'p');
});
t('markdown: list directly after a paragraph line', () => {
  const b = md('Steps:\n1. a\n2. b'); assert.deepEqual(b.map(x => x.t), ['p', 'ol']);
});
t('markdown: GitHub table with alignment', () => {
  const b = md('| Name | Qty |\n| :--- | ---: |\n| a | 1 |\n| b | **2** |'); assert.equal(b.length, 1); assert.equal(b[0].t, 'table');
  assert.deepEqual(b[0].align, ['l', 'r']); assert.equal(txt(b[0].head[1]), 'Qty'); assert.equal(b[0].rows.length, 2); assert.equal(b[0].rows[1][1][0].t, 'b');
});
t('markdown: malformed tables fall back to a paragraph', () => {
  for (const s of ['| a | b |\n| 1 | 2 |', '| a | b |\n|---|\n| 1 | 2 |', 'a | b\nnot a separator']) { const b = md(s); assert.equal(b.length, 1, s); assert.equal(b[0].t, 'p', s); assert.ok(txt(b[0].c).includes('|'), s); }
});
t('markdown: blockquote, heading levels and horizontal rule', () => {
  const b = md('> quoted **text**\n> more\n\n## Title ##\n\n###### small\n\n---\n\n***\n\n#nothash');
  assert.deepEqual(b.map(x => x.t), ['quote', 'h', 'h', 'hr', 'hr', 'p']); assert.equal(b[0].c[0].t, 'p'); assert.equal(b[1].level, 2); assert.equal(txt(b[1].c), 'Title'); assert.equal(b[2].level, 6);
});
t('markdown: single line breaks and paragraphs', () => {
  const b = md('one\ntwo\n\nthree'); assert.equal(b.length, 2); assert.deepEqual(b[0].c.map(x => x.t), ['text', 'br', 'text']);
});
t('markdown: CRLF, empty, null and huge input never throw; input capped', () => {
  assert.deepEqual(md(''), []); assert.deepEqual(md(null), []); assert.equal(md('a\r\nb')[0].c.length, 3);
  const big = md('word '.repeat(10000)); assert.ok(txt(big[0].c).length <= 20000);
  assert.doesNotThrow(() => md({ toString() { throw new Error('x'); } }) );
});
t('markdown: adversarial input stays fast (20k chars under 200 ms each)', () => {
  const cases = ['*', '[', '(', '*[(', '[](', '**__~~', '*a ', '[*', '](', '`', '<', 'http://', '>', '- ', '| a |\n', '[a](http://x.com/('].map(g => g.repeat(Math.ceil(20000 / g.length)).slice(0, 20000));
  cases.push('*a* '.repeat(5000), '[a](b'.repeat(4000), '- a\n  '.repeat(3000), '_x_ '.repeat(5000), '**a *b '.repeat(2800), '*[(]'.repeat(5000), ' '.repeat(19990) + 'x');
  for (const c of cases) { const t0 = Date.now(); assert.doesNotThrow(() => md(c)); assert.ok(Date.now() - t0 < 200, 'slow: ' + JSON.stringify(c.slice(0, 12)) + ' ' + (Date.now() - t0) + ' ms'); }
});
t('markdown: shortUrl and link host', () => {
  assert.equal(L.shortUrl('https://github.com/meta-llama/llama-models'), 'github.com/meta-llama/llama-models'); assert.equal(L.shortUrl('https://example.com/'), 'example.com');
  assert.ok(L.shortUrl('https://example.com/' + 'a'.repeat(100)).length <= 50);
});

t('uiState: setup / ready / listening / active / paused / error', () => {
  const u = L.uiState;
  assert.equal(u({}), 'setup'); assert.equal(u(), 'setup'); assert.equal(u({ repo: '', listening: true, itemCount: 3 }), 'setup');
  assert.equal(u({ repo: 'r' }), 'ready'); assert.equal(u({ repo: '__general__', itemCount: 4 }), 'ready');
  assert.equal(u({ repo: 'r', listening: true }), 'listening'); assert.equal(u({ repo: 'r', listening: true, itemCount: 0 }), 'listening');
  assert.equal(u({ repo: 'r', listening: true, itemCount: 1 }), 'active');
  assert.equal(u({ repo: 'r', paused: true }), 'paused'); assert.equal(u({ repo: 'r', paused: true, itemCount: 2, blockingError: true }), 'paused');
  assert.equal(u({ repo: 'r', blockingError: true }), 'error'); assert.equal(u({ repo: 'r', listening: true, blockingError: true }), 'listening');
  assert.equal(u({ repo: 'r', listening: true, paused: true }), 'listening');
});

t('tokenModeFor: depth wins; auto is normal on local runners and on request, lean for automatic checkpoints on remote ones', () => {
  const f = L.tokenModeFor;
  for (const r of ['interval', 'question', 'manual', 'typed']) for (const remote of [true, false]) { assert.equal(f('lean', r, remote), 'lean'); assert.equal(f('normal', r, remote), 'normal'); }
  for (const r of ['interval', 'question', 'manual', 'typed', 'stop', 'retry', undefined]) assert.equal(f('auto', r, false), 'normal');
  assert.equal(f('auto', 'interval', true), 'lean'); assert.equal(f('auto', 'question', true), 'lean'); assert.equal(f('auto', 'stop', true), 'lean');
  assert.equal(f('auto', 'manual', true), 'normal'); assert.equal(f('auto', 'typed', true), 'normal');
  assert.equal(f('', 'interval', true), 'lean'); assert.equal(f('bogus', 'manual', true), 'normal');
});
t('mergeAnalysis stores the effective mode on responses and rounds only when given', () => {
  const a = { summary: 's', responses: [{ topic: 't', answer: 'a' }] };
  const s1 = L.newSession('x', 1000); L.mergeAnalysis(s1, a, 2000, 'lean');
  assert.equal(s1.responses[0].mode, 'lean'); assert.equal(s1.rounds[0].mode, 'lean');
  const s2 = L.newSession('y', 1000); L.mergeAnalysis(s2, a, 2000);
  assert.ok(!('mode' in s2.responses[0]) && !('mode' in s2.rounds[0]));
  const s3 = L.newSession('z', 1000); L.mergeAnalysis(s3, a, 2000, 'bogus'); assert.ok(!('mode' in s3.responses[0]));
});

// ------------------------------------------------------------------ network resilience
const samp = (now, list) => list.map(([ago, ms, ok]) => ({ ts: now - ago, ms, ok }));
t('connQuality: good, slow, unstable, offline', () => {
  const now = 1000000, q = (l, online) => L.connQuality(samp(now, l), now, online);
  assert.equal(q([]), 'good');
  assert.equal(q([[50000, 200, true], [30000, 300, true], [10000, 250, true]]), 'good');
  assert.equal(q([[50000, 1500, true], [30000, 1800, true], [10000, 900, true]]), 'slow');                 // median 1500
  assert.equal(q([[50000, 200, true], [30000, 8500, true], [10000, 250, true]]), 'slow');                  // one request over 8 s
  assert.equal(q([[50000, 200, true], [30000, 100, false], [10000, 250, false], [5000, 100, true]]), 'unstable');   // 2 failures
  assert.equal(q([[50000, 200, true], [40000, 200, true], [30000, 200, true], [20000, 100, false], [10000, 100, true]]), 'good');   // 1 failure of 5 = 20 %
  assert.equal(q([[50000, 200, true], [40000, 200, true], [30000, 200, false]]), 'unstable');              // 33 %
  assert.equal(q([[10000, 200, true], [8000, 100, false], [6000, 100, false], [4000, 100, false]]), 'offline');   // last 3 failed
  assert.equal(q([[10000, 200, true]], false), 'offline');                                                 // navigator.onLine false
  assert.equal(q([[90000, 9000, false], [80000, 9000, false], [70000, 9000, false], [5000, 100, true]]), 'good');   // older than 60 s: ignored
  assert.equal(q([[3000, 100, false]]), 'good');                                                           // a single failure is not yet "unstable"
  assert.equal(q([[3000, 9000, false]]), 'slow');                                                          // ... but a 9 s timeout is slow
  assert.equal(q([[20000, null, true], [10000, null, true]]), 'good');                                     // transcribe samples carry no latency
  assert.equal(L.connQuality(null, now), 'good'); assert.equal(L.connQuality([null, {}], now), 'good');
  const c = L.connSummary(samp(now, [[3000, 400, true], [2000, 200, true], [1000, 50, false]]), now);
  assert.deepEqual([c.total, c.fails, c.medianMs, c.maxMs], [3, 1, 300, 400]);
});

t('backoffMs and the poll schedule', () => {
  assert.deepEqual([0, 1, 2, 3, 4, 9].map(i => L.backoffMs(i, 2000, 30000)), [2000, 4000, 8000, 16000, 30000, 30000]);
  assert.equal(L.backoffMs(-3, 1000, 10000), 1000); assert.equal(L.backoffMs('x', 1000, 10000), 1000); assert.equal(L.backoffMs(1e9, 1, 50), 50);
  assert.deepEqual([0, 1, 2, 3, 4, 5, 6, 40].map(i => L.pollDelayMs(i, 0)), [1500, 2000, 2500, 3000, 3500, 4000, 4000, 4000]);     // 1.5 s growing to 4 s
  assert.deepEqual([1, 2, 3, 4, 5, 9].map(f => L.pollDelayMs(7, f)), [2000, 4000, 8000, 15000, 15000, 15000]);                          // failing polls back off
  assert.equal(L.pollDelayMs(undefined, undefined), 1500);
});

t('transcribeOutcome: only the server saying "no STT" switches modes', () => {
  const f = L.transcribeOutcome;
  assert.equal(f(200, { ok: true, text: 'hi' }), 'ok'); assert.equal(f(200, { ok: true, text: '', empty: true }), 'ok');
  assert.equal(f(200, { ok: false, fallback: 'browser', errors: ['x'] }), 'unavailable'); assert.equal(f(404, { detail: 'Voice input is disabled' }), 'unavailable');
  for (const st of [0, 408, 429, 500, 502, 503, 504]) assert.equal(f(st, null), 'retry', String(st));
  assert.equal(f(200, null), 'retry');                       // a captive portal / proxy page that is not JSON
  assert.equal(f(413, null), 'skip'); assert.equal(f(400, {}), 'skip'); assert.equal(f(undefined, null), 'retry');
});

t('speech clip queue: capture order, caps drop the oldest', () => {
  const seg = (ts, seq, size) => ({ ts, seq, size: size || 100 });
  let q = [];
  for (const s of [seg(30, 3), seg(10, 1), seg(20, 2), seg(20, 5), seg(20, 4)]) q = L.queueInsert(q, s);
  assert.deepEqual(q.map(s => s.seq), [1, 2, 4, 5, 3]);     // by ts, then seq
  const orig = [seg(1, 1)]; L.queueInsert(orig, seg(0, 2)); assert.equal(orig.length, 1);      // does not mutate
  const t1 = L.queueTrim(q, 3, 1e9);
  assert.deepEqual(t1.queue.map(s => s.seq), [4, 5, 3]); assert.deepEqual(t1.dropped.map(s => s.seq), [1, 2]);
  const t2 = L.queueTrim([seg(1, 1, 400), seg(2, 2, 400), seg(3, 3, 400)], 60, 900);
  assert.deepEqual(t2.queue.map(s => s.seq), [2, 3]); assert.equal(t2.dropped.length, 1);
  assert.equal(L.queueTrim(q, 60, 1e9).dropped.length, 0); assert.equal(L.queueBytes(q), 500);
  let big = []; for (let i = 0; i < 70; i++) big = L.queueInsert(big, seg(i, i, 1000));
  const t3 = L.queueTrim(big, L.SEG_MAX_COUNT, L.SEG_MAX_BYTES);
  assert.equal(L.SEG_MAX_COUNT, 60); assert.equal(L.SEG_MAX_BYTES, 30 * 1024 * 1024);
  assert.equal(t3.queue.length, 60); assert.equal(t3.queue[0].seq, 10); assert.equal(t3.dropped.length, 10);
  assert.equal(L.segSeconds(44 + 32000 * 3), 3); assert.equal(L.segSeconds(10), 0); assert.equal(L.OFFLINE_BUFFER_MAX_MS, 120000);
});

t('segmentTag and insertByTime: queued clips land at their capture time', () => {
  const now = 100000;
  assert.equal(L.segmentTag({ origin: 'offline', ts: now }, now), 'recovered'); assert.equal(L.segmentTag({ origin: 'live', ts: now - 1000, tries: 0 }, now), '');
  assert.equal(L.segmentTag({ origin: 'live', ts: now - 1000, tries: 2 }, now), 'delayed'); assert.equal(L.segmentTag({ origin: 'live', ts: now - 46000 }, now), 'delayed');
  const list = [{ ts: 10, text: 'a' }, { ts: 30, text: 'c' }];
  L.insertByTime(list, { ts: 20, text: 'b', tag: 'delayed' }); L.insertByTime(list, { ts: 30, text: 'd' }); L.insertByTime(list, { ts: 5, text: '0' }); L.insertByTime(list, { ts: 99, text: 'z' });
  assert.deepEqual(list.map(x => x.text), ['0', 'a', 'b', 'c', 'd', 'z']); assert.equal(list[2].tag, 'delayed');
  const md = L.sessionToMarkdown(Object.assign(L.newSession('x', 1000), { transcript: [{ ts: 1000, text: 'hello', tag: 'delayed' }, { ts: 2000, text: 'bye' }] }));
  assert.ok(md.includes('hello (delayed)') && md.includes('] bye\n'));
});

t('jobResumeDecision and shouldResumeSession', () => {
  const now = 10 * 3600000, job = { job_id: 'abc123', client_job_id: 'j-client-0001', sent: 'some words', startedAt: now - 60000, req: { repo_id: 'r' } };
  const d = (j, n) => L.jobResumeDecision(j, n === undefined ? now : n);
  assert.equal(d(null), 'none'); assert.equal(d(undefined), 'none'); assert.equal(d('x'), 'none');
  assert.equal(d(job), 'poll'); assert.equal(d(Object.assign({}, job, { job_id: '' })), 'create');
  assert.equal(d(Object.assign({}, job, { job_id: '', req: null })), 'restore');
  assert.equal(d(job, job.startedAt + 44 * 60000), 'poll'); assert.equal(d(job, job.startedAt + 46 * 60000), 'restore');     // the server keeps results 30 min after they finish
  assert.equal(d(Object.assign({}, job, { client_job_id: 'bad id' })), 'drop'); assert.equal(d(Object.assign({}, job, { sent: '  ' })), 'drop');
  assert.equal(d({}), 'drop');
  const s = Object.assign(L.newSession('x', now - 5000), { transcript: [{ ts: now - 4000, text: 'hi' }] });
  assert.equal(L.shouldResumeSession(s, now), false);                                            // nothing unanalysed
  assert.equal(L.shouldResumeSession(Object.assign({}, s, { pending: 'words\n' }), now), true);
  assert.equal(L.shouldResumeSession(Object.assign({}, s, { pending: '  \n' }), now), false);
  assert.equal(L.shouldResumeSession(Object.assign({}, s, { job }), now), true);
  assert.equal(L.shouldResumeSession(Object.assign({}, s, { pending: 'w' }), now + 13 * 3600000), false);     // too old
  assert.equal(L.shouldResumeSession(null, now), false);
});

t('offline banners: warn without server STT, info while buffering', () => {
  const a = L.errorToBanner('offline-no-stt'), b = L.errorToBanner('offline-buffer');
  assert.equal(a.level, 'warn'); assert.ok(a.message.includes("speech during the outage can't be captured (no server speech-to-text configured)"));
  assert.equal(b.level, 'info'); assert.ok(/transcribed/.test(b.message));
});

console.log(`\n${n} passed`);
