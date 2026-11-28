/* ==========================================================================
   Listen Mode: a silent meeting assistant. Vanilla, no dependencies. Page: templates/listen.html. Server: views/listen_routes.py + services/listen.py.
   Exposed as window.CodeAssistListen (and module.exports so tests/js/test_listen.mjs can test the pure helpers).

   Flow: Start -> mic (browser SpeechRecognition, or server mode: 16 kHz wav segments -> /api/v1/voice/transcribe) -> final lines accumulate ->
   checkpoint (POST /api/v1/listen/analyze) every ~25 s of new speech, at once when a question is heard, or on demand -> questions / responses /
   actions / alerts are merged into the dashboard. Every interruption shows a prominent banner with a corrective button.
   All model / transcript text is rendered with textContent / createElement only (never innerHTML); model markdown goes through parseMarkdown -> DOM nodes. Everything DOM-related is wrapped so it can never stop listening.
   ========================================================================== */
(function (root, factory) {
    const api = factory(root);
    if (typeof module !== 'undefined' && module.exports) module.exports = api;
    root.CodeAssistListen = api;
})(typeof globalThis !== 'undefined' ? globalThis : this, function (root) {
    'use strict';

    const warn = (...a) => { try { console.warn('[listen]', ...a); } catch (_) { /* no console */ } };

    const ANALYZE_GAP_MS = 25000, ANALYZE_MIN_CHARS = 120, ITEM_CAP = 200, SESSION_CAP = 20, TRANSCRIPT_CAP = 500, OVERLAP_CHARS = 200;
    const QUESTION_WORDS = ['who', 'what', 'why', 'how', 'when', 'where', 'can', 'could', 'should', 'is', 'are', 'do', 'does', 'kya', 'kaise', 'kyun'];
    /* attention guard: off = 0 minutes / calls. Sensitivity -> relevance threshold (below it a round counts as off-topic). */
    const OFFTOPIC_GAP_MS = 120000, MIN_CONTENT_WORDS = 12, HOUR_MS = 3600000, STALL_MS = 30000;
    const SENSITIVITY = { low: 0.2, med: 0.35, high: 0.5 };
    const ATTENTION_DEFAULTS = { idleOnTopicMin: 15, idleOffTopicMin: 5, hiddenMin: 2, sessionLimitMin: 90, offTopicSensitivity: 'med', maxCallsPerHour: 60,
                                 offTopicRounds: 3, offTopicThreshold: 0.35, offTopicGapMs: OFFTOPIC_GAP_MS, confirmSec: 60 };
    const FILLERS = new Set(['um', 'umm', 'uh', 'uhh', 'er', 'erm', 'hmm', 'hm', 'mm', 'mmm', 'mhm', 'ah', 'oh', 'ok', 'okay', 'yeah', 'yep', 'yes', 'yup', 'nope',
                             'haan', 'han', 'hanji', 'ji', 'accha', 'acha', 'achha', 'theek', 'thik', 'bas']);

    /* ------------------------------------------------------------------ pure helpers */
    function normalizeKey(text) {
        return String(text == null ? '' : text).normalize('NFKC').toLowerCase().replace(/[^\p{L}\p{M}\p{N}]+/gu, ' ').trim();
    }

    function isQuestionLike(text) {
        const t = String(text || '').trim();
        if (!t) return false;
        if (/\?\s*["')\]]*$/.test(t)) return true;
        const first = (t.toLowerCase().match(/^[\p{L}\p{M}]+/u) || [''])[0];
        return QUESTION_WORDS.indexOf(first) !== -1;
    }

    /** state: {newChars, lastAnalyzeAt, questionPending, gapMs (optional, default ANALYZE_GAP_MS)}. '' = not yet, else the reason ('question' | 'interval'). The caller handles "one in flight". */
    function shouldAnalyze(state, nowMs) {
        const s = state || {};
        if (!(s.newChars > 0)) return '';
        if (s.questionPending) return 'question';
        if (nowMs - (s.lastAnalyzeAt || 0) >= (s.gapMs > 0 ? s.gapMs : ANALYZE_GAP_MS) && s.newChars >= ANALYZE_MIN_CHARS) return 'interval';
        return '';
    }

    /* ---- attention guard (pure) */
    /** saved JSON (or anything) -> full settings; invalid / unknown values fall back to the defaults. A value of 0 means "off" for that rule. */
    function attentionSettings(saved) {
        const s = Object.assign({}, ATTENTION_DEFAULTS), v = (saved && typeof saved === 'object') ? saved : {};
        ['idleOnTopicMin', 'idleOffTopicMin', 'hiddenMin', 'sessionLimitMin', 'maxCallsPerHour', 'offTopicRounds', 'offTopicGapMs', 'confirmSec'].forEach(k => {
            if (typeof v[k] === 'number' && isFinite(v[k]) && v[k] >= 0) s[k] = v[k];
        });
        if (typeof v.offTopicThreshold === 'number' && v.offTopicThreshold > 0 && v.offTopicThreshold <= 1) s.offTopicThreshold = v.offTopicThreshold;
        if (SENSITIVITY[v.offTopicSensitivity]) s.offTopicSensitivity = v.offTopicSensitivity;
        return s;
    }

    /** state: {listening, offTopic, lastInteraction, hiddenSince (0 = visible), listenMs (listening time since the last confirmation)}.
        null = all fine, else {reason: 'session-limit' | 'hidden' | 'idle-offtopic' | 'idle', minutes} (the limit that was hit). */
    function attentionDue(state, nowMs, settings) {
        const s = state || {}, c = attentionSettings(settings);
        if (!s.listening) return null;
        const mins = ms => ms / 60000, idle = mins(nowMs - (s.lastInteraction || 0));
        if (c.sessionLimitMin > 0 && mins(s.listenMs || 0) >= c.sessionLimitMin) return { reason: 'session-limit', minutes: c.sessionLimitMin };
        if (c.hiddenMin > 0 && s.hiddenSince && mins(nowMs - s.hiddenSince) >= c.hiddenMin && idle >= c.hiddenMin) return { reason: 'hidden', minutes: c.hiddenMin };
        const lim = s.offTopic ? c.idleOffTopicMin : c.idleOnTopicMin;
        if (lim > 0 && idle >= lim) return { reason: s.offTopic ? 'idle-offtopic' : 'idle', minutes: lim };
        return null;
    }

    /** status-strip text: paused | off | hidden Nm | idle Nm | active */
    function attentionLabel(state, nowMs) {
        const s = state || {};
        if (s.paused) return 'paused';
        if (!s.listening) return 'off';
        const hid = s.hiddenSince ? Math.floor((nowMs - s.hiddenSince) / 60000) : 0, idle = Math.floor((nowMs - (s.lastInteraction || 0)) / 60000);
        return hid >= 1 ? 'hidden ' + hid + 'm' : idle >= 1 ? 'idle ' + idle + 'm' : 'active';
    }

    /** true when the new text has fewer than 12 meaningful words once fillers (um, uh, ok, yeah, hmm, haan, accha, theek, ...) are removed */
    function isLowContent(text) {
        const words = String(text == null ? '' : text).normalize('NFKC').toLowerCase().match(/[\p{L}\p{M}\p{N}']+/gu) || [];
        return words.filter(w => !FILLERS.has(w)).length < MIN_CONTENT_WORDS;
    }

    /** state: {offTopic, streak}; analysis: parsed round (on_topic / relevance optional); settings: {offTopicRounds, offTopicSensitivity | offTopicThreshold, offTopicGapMs}.
        -> {offTopic, streak, changed: '' | 'entered' | 'exited', muted (this round is off-topic chatter while in the off-topic state), gapMs}. An unparsed round changes nothing. */
    function updateTopicState(state, analysis, settings) {
        const st = state || {}, a = analysis || {}, c = settings || {};
        const th = SENSITIVITY[c.offTopicSensitivity] || (c.offTopicThreshold > 0 ? c.offTopicThreshold : SENSITIVITY.med);
        const need = c.offTopicRounds >= 1 ? Math.floor(c.offTopicRounds) : ATTENTION_DEFAULTS.offTopicRounds;
        const offGap = c.offTopicGapMs > 0 ? c.offTopicGapMs : OFFTOPIC_GAP_MS;
        let offTopic = !!st.offTopic, streak = st.streak > 0 ? st.streak : 0, changed = '';
        const out = () => ({ offTopic, streak, changed, muted: false, gapMs: offTopic ? offGap : ANALYZE_GAP_MS });
        if (a.ok === false) return out();
        const offRound = a.on_topic === false || (typeof a.relevance === 'number' && a.relevance < th);
        if (offTopic) { if (!offRound) { offTopic = false; streak = 0; changed = 'exited'; } }
        else { streak = offRound ? streak + 1 : 0; if (streak >= need) { offTopic = true; changed = 'entered'; } }
        return Object.assign(out(), { muted: offTopic && offRound });
    }

    /** timestamps of recent model calls -> {count (last hour), max (0 = no limit), state: 'ok' | 'warn' (>= 80 %) | 'reached' (>= 100 %)} */
    function callBudget(timestamps, nowMs, max) {
        const count = (Array.isArray(timestamps) ? timestamps : []).filter(t => typeof t === 'number' && nowMs - t >= 0 && nowMs - t < HOUR_MS).length;
        const lim = max > 0 ? max : 0;
        return { count, max: lim, state: lim && count >= lim ? 'reached' : (lim && count >= lim * 0.8 ? 'warn' : 'ok') };
    }

    /** Did listening silently stop (screen lock / app in the background)? state: {listening, mode, hasRecog, trackLive (undefined = unknown), hiddenSince, lastAlive}. */
    function isStalled(state, nowMs) {
        const s = state || {};
        if (!s.listening) return false;
        if (s.trackLive === false) return true;
        if (s.mode === 'browser' && !s.hasRecog) return true;
        return !!s.hiddenSince && nowMs - s.hiddenSince > STALL_MS && nowMs - (s.lastAlive || 0) > STALL_MS;
    }

    /** What the page shows. s: {repo (chosen, '' = none), listening, paused, itemCount (questions + responses + actions + alerts), blockingError (mic / speech problem while off)}.
        setup = nothing chosen | paused | listening (nothing yet) | active (listening and items) | error (off because something blocks the mic) | ready. */
    function uiState(s) {
        const v = s || {};
        if (!v.repo) return 'setup';
        if (v.paused && !v.listening) return 'paused';
        if (v.listening) return v.itemCount > 0 ? 'active' : 'listening';
        return v.blockingError ? 'error' : 'ready';
    }

    let seq = 0;
    const uid = (nowMs) => (nowMs || Date.now()).toString(36) + (++seq).toString(36);

    function newSession(id, nowMs) {
        return { id, startedAt: nowMs || Date.now(), repo: '', repoLabel: '', runner: '', summary: '', transcript: [],
                 questions: [], responses: [], actions: [], alerts: [], checkpoints: [], rounds: [], topic: '' };
    }

    /** True when nothing was heard, typed or produced in the session (such sessions are not kept in History). */
    function isEmptySession(s) {
        if (!s) return true;
        return !['transcript', 'questions', 'responses', 'actions', 'alerts', 'checkpoints', 'rounds'].some(k => Array.isArray(s[k]) && s[k].length) && !(typeof s.summary === 'string' && s.summary.trim());
    }

    function ensureSession(s) {
        ['transcript', 'questions', 'responses', 'actions', 'alerts', 'checkpoints', 'rounds'].forEach(k => { if (!Array.isArray(s[k])) s[k] = []; });
        if (typeof s.summary !== 'string') s.summary = '';
        if (typeof s.topic !== 'string') s.topic = '';
        return s;
    }

    /** Merge one parsed analysis into the session (newest first, deduplicated, capped). Returns what was new: {questions, responses, actions, alerts, checkpoint}. */
    function mergeAnalysis(session, analysis, nowMs, mode) {
        ensureSession(session);
        const a = analysis || {}, now = nowMs || Date.now();
        const added = { questions: [], responses: [], actions: [], alerts: [], checkpoint: null };
        const eff = mode === 'lean' || mode === 'normal' ? { mode } : {};      // effective token mode of this call; older items have none
        const str = v => (typeof v === 'string' ? v.trim() : '');
        if (str(a.summary) && normalizeKey(str(a.summary)) !== normalizeKey(session.summary)) {
            session.summary = str(a.summary);
            added.checkpoint = { id: uid(now), ts: now, text: session.summary };
            session.checkpoints.unshift(added.checkpoint);
        }
        const push = (list, key, item) => {
            if (!key || list.some(x => x.key === key)) return false;
            item.key = key; list.unshift(item); return true;
        };
        (Array.isArray(a.questions) ? a.questions : []).forEach(q => {
            const text = str(q && q.text); if (!text) return;
            const it = { id: uid(now), ts: now, text, why: str(q.why) };
            if (push(session.questions, normalizeKey(text), it)) added.questions.push(it);
        });
        (Array.isArray(a.responses) ? a.responses : []).forEach(r => {
            const answer = str(r && r.answer); if (!answer) return;
            const topic = str(r.topic) || 'Response';
            const it = Object.assign({ id: uid(now), ts: now, topic, answer }, eff);
            if (push(session.responses, normalizeKey(topic + ' ' + answer.slice(0, 120)), it)) added.responses.push(it);
        });
        (Array.isArray(a.actions) ? a.actions : []).forEach(x => {
            const text = str(x && x.text); if (!text) return;
            const it = { id: uid(now), ts: now, text, owner: str(x.owner), done: false };
            if (push(session.actions, normalizeKey(text), it)) added.actions.push(it);
        });
        if (str(a.alert)) {
            const it = { id: uid(now), ts: now, text: str(a.alert), kind: 'alert' };
            if (push(session.alerts, normalizeKey(it.text), it)) added.alerts.push(it);
        }
        const counts = { questions: added.questions.length, responses: added.responses.length, actions: added.actions.length, alerts: added.alerts.length };
        if (added.checkpoint || counts.questions || counts.responses || counts.actions || counts.alerts)   // no blank history rounds
            session.rounds.unshift(Object.assign({ id: uid(now), ts: now, ok: a.ok !== false, summary: added.checkpoint ? added.checkpoint.text : '', counts }, eff));
        ['questions', 'responses', 'actions', 'alerts', 'checkpoints', 'rounds'].forEach(k => { if (session[k].length > ITEM_CAP) session[k].length = ITEM_CAP; });
        return added;
    }

    const pad = n => String(n).padStart(2, '0');
    function fmtTime(ts) { const d = new Date(ts); return pad(d.getHours()) + ':' + pad(d.getMinutes()) + ':' + pad(d.getSeconds()); }

    function sessionToMarkdown(session) {
        const s = ensureSession(session || {});
        const L = [];
        const when = s.startedAt ? new Date(s.startedAt).toISOString() : '';
        L.push('# Listen session ' + (s.id || ''), '');
        L.push('- Started: ' + when, '- Repository: ' + (s.repoLabel || s.repo || 'none'), '- Runner: ' + (s.runner || 'default'), '');
        if (s.summary) L.push('## Latest summary', '', s.summary, '');
        L.push('## Questions to ask', '');
        s.questions.forEach(q => L.push('- [' + fmtTime(q.ts) + '] ' + q.text + (q.why ? ' (why: ' + q.why + ')' : '')));
        if (!s.questions.length) L.push('_none_');
        L.push('', '## Prepared responses', '');
        s.responses.forEach(r => L.push('- [' + fmtTime(r.ts) + '] **' + r.topic + '**: ' + String(r.answer).replace(/\n+/g, ' ')));
        if (!s.responses.length) L.push('_none_');
        L.push('', '## Pending actions', '');
        s.actions.forEach(x => L.push('- [' + (x.done ? 'x' : ' ') + '] ' + x.text + (x.owner ? ' (owner: ' + x.owner + ')' : '')));
        if (!s.actions.length) L.push('_none_');
        L.push('', '## Alerts / issues', '');
        s.alerts.forEach(x => L.push('- [' + fmtTime(x.ts) + '] ' + x.text));
        if (!s.alerts.length) L.push('_none_');
        L.push('', '## Checkpoints (newest first)', '');
        s.checkpoints.forEach(c => L.push('- [' + fmtTime(c.ts) + '] ' + c.text));
        if (!s.checkpoints.length) L.push('_none_');
        L.push('', '## Transcript', '');
        s.transcript.forEach(t => L.push('[' + fmtTime(t.ts) + '] ' + t.text + (t.tag ? ' (' + t.tag + ')' : '')));
        return L.join('\n') + '\n';
    }

    /** HTTP status (or a named condition) + parsed JSON body -> {id, level, title, message, actions: [ids]}. Action ids are wired in the page. */
    function errorToBanner(status, body) {
        const b = (body && typeof body === 'object') ? body : {};
        const detail = (typeof b.detail === 'string' ? b.detail : (b.detail ? JSON.stringify(b.detail) : (b.message || ''))).slice(0, 300);
        const kind = String(b.kind || '');
        const mk = (id, title, message, actions, level) => ({ id, level: level || 'error', title, message, actions });
        const named = {
            'mic-denied': () => mk('mic-denied', 'Microphone blocked', 'The browser did not give access to the microphone. Allow it for this site (lock icon in the address bar > Site settings > Microphone), then retry.', ['retry_mic']),
            'insecure-origin': () => mk('insecure-origin', 'Microphone unavailable: page opened over http', 'Browsers only allow the microphone on https or localhost' + (detail ? ' (this page: ' + detail + ')' : '') + '. App permission is not the problem. Open CodeAssist over https (certs/ with mkcert, or Tailscale serve; see docs/LISTEN_MODE.md "Phones and other devices"). Quick test on Android Chrome: chrome://flags > "Insecure origins treated as secure" > add this address > Relaunch.', ['copy_https']),
            'mic-lost': () => mk('mic-lost', 'Microphone lost', 'The microphone stopped or was unplugged. Nothing is being heard right now.' + (detail ? ' ' + detail : ''), ['pick_mic', 'retry_mic']),
            'no-speech-api': () => mk('no-speech-api', 'No speech recognition in this browser', 'Use Chrome or Edge, or set up server speech-to-text (STT_PROVIDER, see docs/VOICE_SETUP.md) and use server mode.', ['use_server_mode']),
            'sr-stuck': () => mk('sr-stuck', 'Speech recognition keeps stopping', 'The browser keeps ending speech recognition, so listening was switched off. Click Restart.', ['restart_listening', 'use_server_mode']),
            'sr-network': () => mk('sr-network', 'Speech recognition lost its network', 'The browser speech service is unreachable. Check the connection and restart.', ['restart_listening', 'use_server_mode']),
            'offline': () => mk('offline', 'You are offline', 'No network. Listening continues locally and analysis resumes automatically when the connection returns.', ['retry'], 'warn'),
            'offline-buffer': () => mk('offline-buffer', 'Offline: recording speech locally', 'Speech is saved on this device and transcribed by the server when the connection returns.', [], 'info'),
            'offline-no-stt': () => mk('offline-no-stt', 'Offline: speech is not captured', "Offline: speech during the outage can't be captured (no server speech-to-text configured).", [], 'warn'),
            'no-repo': () => mk('no-repo', 'Choose a repository first', 'Pick a repository, or General (web), so answers can be grounded.', ['focus_repo']),
            'runner-unconfigured': () => mk('runner-unconfigured', 'Runner is not set up', (detail || 'The chosen runner is not configured on the server.') + ' Switch to the default runner.', ['default_runner', 'change_runner']),
            'tab-hidden': () => mk('tab-hidden', 'This tab has been in the background', 'Some browsers pause speech recognition in hidden tabs. Return to this tab to keep listening reliably.', ['restart_listening'], 'warn'),
            'fallback-browser': () => mk('fallback-browser', 'Switched to browser speech', 'Server speech-to-text failed' + (detail ? ' (' + detail + ')' : '') + '; using the browser speech recognition instead.', [], 'info'),
            'lists-failed': () => mk('lists-failed', 'Could not load repositories or runners', 'The server did not answer.' + (detail ? ' ' + detail : ''), ['reload_lists']),
            'stalled': () => mk('stalled', 'Listening was interrupted', 'It stopped while the screen was off or the app was in the background' + (detail ? ' (' + detail + ')' : '') + ', so speech in that time was not heard.', ['resume_listening']),
            'calls-warn': () => mk('calls-warn', 'Nearly at the hourly analysis limit', 'Used ' + (detail || 'most of the allowed') + ' analyses in the last hour. Automatic analysis stops at the limit; Analyze now keeps working.', ['raise_limit'], 'warn'),
            'calls-limit': () => mk('calls-limit', 'Hourly analysis limit reached', 'Used ' + (detail || 'all the allowed') + ' analyses in the last hour. Automatic analysis is stopped (listening continues) and resumes as older calls age out.', ['raise_limit', 'analyze_now']),
        };
        if (typeof status === 'string' && named[status]) return named[status]();
        let st = Number(status) || 0;
        if (!st) st = ({ quota: 402, auth: 401, timeout: 504, unavailable: 503 })[kind] || 0;
        if (st === 0) return mk('server-unreachable', 'Cannot reach the server', 'The request did not complete (network or server down). Your transcript is kept; analysis retries automatically.', ['retry']);
        if (st === 400) {
            if (/runner|token/i.test(detail)) return mk('runner', 'Runner problem', detail, ['default_runner', 'change_runner']);
            return mk('bad-request', 'Request rejected', detail || 'The server rejected the request.', ['retry']);
        }
        if (st === 401 || st === 403) return mk('auth', 'Model sign-in problem', detail || 'The model provider rejected the credentials.', ['change_runner', 'retry']);
        if (st === 402) return mk('quota', 'Model quota exhausted', detail || 'The model provider is out of credits or quota.', ['change_runner', 'retry']);
        if (st === 404) return mk('repo-missing', 'Repository not found', detail || 'The selected repository is not available.', ['focus_repo']);
        if (st === 499) return mk('cancelled', 'Analysis was cancelled', 'The request was stopped on the server.', ['retry'], 'warn');
        if (st === 503) return mk('unavailable', 'Model endpoint unreachable', detail || 'The model endpoint cannot be reached.', ['retry', 'change_runner']);
        if (st === 504) return mk('timeout', 'Model timed out', detail || 'The model took too long to answer.', ['retry', 'change_runner']);
        return mk('server-error', 'Server error (' + st + ')', detail || 'Something went wrong on the server.', ['retry']);
    }

    /** Float32 mono at `inRate` -> 16 kHz mono 16-bit PCM wav (Uint8Array). Same as voice.js encodeWav (duplicated so this page needs no other script). */
    function encodeWav(samples, inRate, outRate) {
        outRate = outRate || 16000;
        let pcm;
        if (!inRate || inRate <= outRate) { pcm = samples; outRate = inRate || outRate; }
        else {
            const ratio = inRate / outRate, n = Math.floor(samples.length / ratio);
            pcm = new Float32Array(n);
            for (let i = 0; i < n; i++) {
                const a = Math.floor(i * ratio), b = Math.min(samples.length, Math.max(a + 1, Math.floor((i + 1) * ratio)));
                let sum = 0;
                for (let j = a; j < b; j++) sum += samples[j];
                pcm[i] = sum / (b - a);
            }
        }
        const buf = new ArrayBuffer(44 + pcm.length * 2), v = new DataView(buf);
        const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
        str(0, 'RIFF'); v.setUint32(4, 36 + pcm.length * 2, true); str(8, 'WAVE'); str(12, 'fmt ');
        v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
        v.setUint32(24, outRate, true); v.setUint32(28, outRate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
        str(36, 'data'); v.setUint32(40, pcm.length * 2, true);
        for (let i = 0; i < pcm.length; i++) {
            const s = Math.max(-1, Math.min(1, pcm[i]));
            v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
        }
        return new Uint8Array(buf);
    }

    const rms = (buf) => { let s = 0; for (let i = 0; i < buf.length; i++) s += buf[i] * buf[i]; return Math.sqrt(s / (buf.length || 1)); };

    /* ---- microphone helpers (pure) */
    const PSEUDO_MIC_IDS = ['default', 'communications'];
    /** enumerateDevices() result -> [{id, label}] of real audio inputs. 'default' / 'communications' pseudo entries are left out (the "System default" option covers them);
        empty labels (before permission) become "Microphone N". */
    function listMics(devices) {
        const out = [], seen = new Set();
        (Array.isArray(devices) ? devices : []).forEach(d => {
            if (!d || d.kind !== 'audioinput') return;
            const id = String(d.deviceId == null ? '' : d.deviceId);
            if (PSEUDO_MIC_IDS.indexOf(id) !== -1) return;
            if (id) { if (seen.has(id)) return; seen.add(id); }
            const label = String(d.label || '').trim();
            out.push({ id, label: label || ('Microphone ' + (out.length + 1)) });
        });
        return out;
    }
    /** saved {id,label} + current mics -> {id, label, status}; ids rotate, so fall back to the exact label. 'missing' keeps the saved label for the message. */
    function resolveMic(saved, mics) {
        const list = Array.isArray(mics) ? mics : [];
        const id = saved && typeof saved.id === 'string' ? saved.id : '', label = saved && typeof saved.label === 'string' ? saved.label : '';
        if (!id && !label) return { id: '', label: '', status: 'default' };
        const byId = id ? list.find(m => m.id === id) : null;
        if (byId) return { id: byId.id, label: byId.label, status: 'matched-id' };
        const byLabel = label ? list.find(m => m.id && m.label === label) : null;
        if (byLabel) return { id: byLabel.id, label: byLabel.label, status: 'matched-label' };
        return { id: '', label, status: 'missing' };
    }
    /** audio constraints for getUserMedia: echo cancellation + noise suppression always, an exact deviceId when a mic is chosen. */
    function micConstraints(id) {
        const a = { echoCancellation: true, noiseSuppression: true };
        if (id) a.deviceId = { exact: String(id) };
        return a;
    }

    /* ---- spoken text (pure): the voice says a tidied copy of the card text (links, code, paths, markdown and symbols made speakable); the screen text never changes */
    const SITE_NAMES = { 'github.com': 'GitHub', 'docs.python.org': 'Python docs', 'stackoverflow.com': 'Stack Overflow', 'learn.microsoft.com': 'Microsoft Learn',
                         'developer.mozilla.org': 'MDN', 'en.wikipedia.org': 'Wikipedia', 'youtube.com': 'YouTube' };
    const EXT_SPOKEN = { js: 'J S', mjs: 'M J S', ts: 'T S', py: 'Python', md: 'markdown', html: 'H T M L', css: 'C S S', json: 'JSON', yaml: 'YAML', yml: 'YAML', txt: 'text',
                         sql: 'S Q L', sh: 'shell', toml: 'TOML', csv: 'C S V', xml: 'XML', pdf: 'P D F', ini: 'I N I', cfg: 'config', log: 'log' };
    const EXT_RE = Object.keys(EXT_SPOKEN).join('|');
    const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
    const CURRENCY = { '₹': 'rupees', '$': 'dollars', '€': 'euros', '£': 'pounds' }, MAGNITUDE = { k: 'thousand', m: 'million', bn: 'billion', cr: 'crore' };
    const SPEECH_PREFIX = { questions: 'Question to ask: ', alerts: 'Alert: ', checkpoints: 'Checkpoint: ' };
    const URL_RE = /\b(?:https?:\/\/|www\.)[^\s<>"'`]+/gi, PH_RE = /\u0001(\d+)\u0002/g;
    const BULLET = /^\s*(?:[-*+\u2022\u25AA\u25E6]|\d{1,3}[.)])\s+/;
    const isIdLike = t => /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(t) || (/^[A-Za-z0-9]{16,}$/.test(t) && /\d/.test(t));

    /** getUserId / user_id / user-id -> "get User Id" */
    function readable(id) { return String(id).replace(/\(\)$/, '').replace(/([a-z0-9])([A-Z])/g, '$1 $2').replace(/([A-Z]+)([A-Z][a-z])/g, '$1 $2').replace(/[_\-]+/g, ' ').trim(); }
    /** "listen.js" -> "listen J S file"; '' when it is not a file name with a known extension */
    function fileSpoken(name) {
        const m = /^([\w-]+)\.([A-Za-z0-9]{1,5})$/.exec(name), ext = m && m[2].toLowerCase();
        if (!m || !EXT_SPOKEN[ext]) return '';
        if (ext === 'js' && /^(node|next|nuxt|vue|react|express|three|d3|chart|alpine|ember|backbone|socket|p5|nest)$/i.test(m[1])) return m[1] + ' J S';     // Node.js, Vue.js: a library, not a file
        return readable(m[1]) + ' ' + EXT_SPOKEN[ext] + ' file';
    }
    const pathSpoken = p => { const last = String(p).split(/[\\/]/).filter(Boolean).pop() || ''; return fileSpoken(last) || 'a file path'; };
    /** hostname without www. as a friendly name; github.com/owner/repo -> "GitHub, repo"; '' = a local address. Paths, queries and fragments are never spoken. */
    function siteOf(url) {
        const parts = url.replace(/^[a-z][a-z0-9+.-]*:\/\//i, '').split(/[?#]/)[0].split('/');
        const host = parts[0].replace(/^.*@/, '').replace(/:\d*$/, '').toLowerCase().replace(/^www\./, '');
        if (!host || host === 'localhost' || /^\d{1,3}(?:\.\d{1,3}){3}$/.test(host) || /^\[.*\]$/.test(host) || /\.(?:local|localhost|internal|lan)$/.test(host)) return '';
        if (host === 'github.com' && parts[1] && parts[2]) return 'GitHub, ' + readable(parts[2].replace(/\.git$/, ''));
        return SITE_NAMES[host] || host;
    }
    /** names of a run of consecutive links ('' = local) -> "link to GitHub" / "links to GitHub and MDN" / "3 links" */
    function linkPhrase(names) {
        if (names.length === 1) return names[0] ? 'link to ' + names[0] : 'a local link';
        const uniq = names.filter((n, i) => names.indexOf(n) === i);
        return names.length === 2 && uniq.length === 2 && uniq.every(Boolean) ? 'links to ' + uniq.join(' and ') : names.length + ' links';
    }
    function codeSpoken(c) {
        c = c.trim();
        if (isIdLike(c)) return 'an ID';
        if (/^[A-Za-z]:\\/.test(c) || (/[\\/]/.test(c) && !/\s/.test(c))) return pathSpoken(c);
        if (/^[\w.()-]+$/.test(c)) return fileSpoken(c) || readable(c).replace(/\./g, ' dot ').replace(/\s+/g, ' ');
        return c;
    }
    /** one line ends with a stop so the voice pauses */
    const endStop = x => (/[.!?…:;]["')\]]*$/.test(x) ? x : x + '.');
    function tidySpeech(text) {
        const urls = [];
        let s = String(text == null ? '' : text).slice(0, 20000).replace(/\r\n?/g, '\n');
        s = s.replace(/```[\s\S]*?(?:```|$)/g, '\n(code block omitted, see screen).\n');
        s = s.replace(/!?\[([^\]]*)\]\(([^)\s]*)\)/g, (m, label, url) => (label.trim() ? label : url));
        s = s.replace(URL_RE, m => {
            let tail = '';
            while (m) {
                const last = m.slice(-1);
                if (/[.,;:!?'"\]}]/.test(last) || (last === ')' && m.split(')').length > m.split('(').length)) { tail = last + tail; m = m.slice(0, -1); } else break;
            }
            urls.push(siteOf(m)); return '\u0001' + (urls.length - 1) + '\u0002' + tail;
        });
        s = s.replace(/\u0001\d+\u0002(?:\s*[,;]?\s*(?:(?:and|or)\s+)?\u0001\d+\u0002)*/g, run => linkPhrase((run.match(PH_RE) || []).map(p => urls[+p.slice(1, -1)])));
        s = s.replace(/\b[\w.+-]+@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)\b/g, (m, d) => {
            const labels = d.split('.'); labels.pop();
            while (labels.length > 1 && /^(?:co|com|org|net|gov|ac|edu)$/i.test(labels[labels.length - 1])) labels.pop();
            return 'email to ' + labels[labels.length - 1];
        });
        s = s.replace(/`([^`\n]+)`/g, (m, c) => codeSpoken(c));
        s = s.replace(/\b[A-Za-z]:\\[^\s"'<>|*?]+/g, m => { const t = (/[.,;:!?)]+$/.exec(m) || [''])[0]; return pathSpoken(t ? m.slice(0, -t.length) : m) + t; });
        s = s.replace(/(^|[\s(])((?:\.{1,2}|~)?\/[\w@+.-]+(?:\/[\w@+.-]+)+\/?)/gm, (m, pre, p) => { const t = (/[.,;:!?)]+$/.exec(p) || [''])[0]; return pre + pathSpoken(t ? p.slice(0, -t.length) : p) + t; });
        s = s.replace(new RegExp('(^|[\\s(])([\\w@.-]+(?:\\/[\\w@.-]+)*\\/[\\w-]+\\.(?:' + EXT_RE + '))\\b', 'gim'), (m, pre, p) => pre + pathSpoken(p));
        s = s.replace(new RegExp('\\b[\\w-]+\\.(?:' + EXT_RE + ')\\b', 'gi'), m => fileSpoken(m) || m);
        s = s.replace(/\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b/gi, 'an ID').replace(/\b[A-Za-z0-9]{16,}\b/g, m => (isIdLike(m) ? 'an ID' : m));
        const out = []; let para = [];
        const flush = () => { if (para.length) { out.push(para.join(' ')); para = []; } };
        s.split('\n').forEach(line => {
            if (/^\s*[-*_=]{3,}\s*$/.test(line) || (/-/.test(line) && /^\s*\|?[\s:|-]+\|?\s*$/.test(line))) { flush(); return; }     // rules and table separators
            let l = line.replace(/^\s*>+\s?/, '');
            const heading = /^\s{0,3}#{1,6}\s+/.test(l), bullet = BULLET.test(l), table = /^\s*\|.*\|\s*$/.test(l);
            l = l.replace(/^\s{0,3}#{1,6}\s+/, '').replace(BULLET, '').replace(/^\s*\|/, '').replace(/\|\s*$/, '').replace(/\s*\|\s*/g, ', ').replace(/(\*\*|__|~~)/g, '').replace(/\*+/g, '').trim();
            if (!l) { flush(); return; }
            if (heading || bullet || table) { flush(); out.push(l); } else para.push(l);
        });
        flush();
        s = out.map(endStop).join(' ');
        s = s.replace(/&amp;/g, '&').replace(/&/g, ' and ')
            .replace(/\b(\d{4})-(\d{2})-(\d{2})\b/g, (m, y, mo, d) => (+mo >= 1 && +mo <= 12 && +d >= 1 && +d <= 31 ? +d + ' ' + MONTHS[+mo - 1] + ' ' + y : m))
            .replace(/([₹$€£])\s?(\d(?:[\d,]*\d)?(?:\.\d+)?)(?:\s?(k|m|bn|cr|million|billion|thousand|crore|lakh)\b)?/gi,
                     (m, c, n, mag) => n + (mag ? ' ' + (MAGNITUDE[mag.toLowerCase()] || mag.toLowerCase()) : '') + ' ' + CURRENCY[c])
            .replace(/\bRs\.?\s?(\d(?:[\d,]*\d)?(?:\.\d+)?)/g, '$1 rupees')
            .replace(/\be\.g\b\.?/gi, 'for example').replace(/\bi\.e\b\.?/gi, 'that is').replace(/\b[eE]tc\.(?=\s+[A-Z]|\s*$)/g, 'et cetera.').replace(/\betc\b\.?/gi, 'et cetera').replace(/\bvs\b\.?/gi, 'versus')
            .replace(/>=|≥/g, ' at least ').replace(/<=|≤/g, ' at most ').replace(/->|=>|→|⇒|➜|➔/g, ' to ')
            .replace(/~(?=\s?\d)/g, 'about ').replace(/~/g, ' ').replace(/(\d)\s?%/g, '$1 percent').replace(/%/g, ' percent ')
            .replace(/\b(\d+)x\b/g, '$1 times').replace(/\bx(?!86\b|64\b)(\d{1,2})\b/g, '$1 times')
            .replace(/\bv(\d+(?:\.\d+)*)\b/g, 'version $1').replace(/\b([CF])#/g, '$1 sharp').replace(/#(\d+)/g, 'number $1').replace(/\s=\s/g, ' equals ')
            .replace(/[\p{Extended_Pictographic}️‍✓✗]/gu, '').replace(/[`#*{}[\]^\\]/g, ' ');
        return s.replace(/\s+/g, ' ').replace(/\s+([.,;:!?])/g, '$1').replace(/([.,;:!?])\1+/g, '$1').replace(/[,;:]+([.!?])/g, '$1').trim();
    }
    /** text -> what the voice should say. opts: {kind: 'questions'|'alerts'|'responses'|'actions'|'checkpoints', topic, owner}. Never throws: on any error the text is returned without its URLs. */
    function toSpeakable(text, opts) {
        try {
            const o = opts || {}, body = tidySpeech(text);
            if (!body) return '';
            let prefix = SPEECH_PREFIX[o.kind] || '';
            if (o.kind === 'responses') { const t = tidySpeech(o.topic).replace(/[.!?:;]+$/, ''); prefix = 'Prepared response' + (t ? ' on ' + t : '') + ': '; }
            else if (o.kind === 'actions') { const w = tidySpeech(o.owner).replace(/[.!?:;]+$/, ''); prefix = 'Action' + (w ? ' for ' + w : '') + ': '; }
            return prefix + body;
        } catch (_) {
            try { return String(text == null ? '' : text).replace(URL_RE, '').replace(/\s+/g, ' ').trim(); } catch (__) { return ''; }
        }
    }
    /** sentence chunks of at most `max` (default 200) characters, packed greedily; long sentences break at clauses, then spaces, then mid-word */
    function splitForSpeech(text, max) {
        const lim = max > 20 ? max : 200, out = [];
        let cur = '';
        const push = piece => { if (cur && (cur + ' ' + piece).length > lim) { out.push(cur); cur = piece; } else cur = cur ? cur + ' ' + piece : piece; };
        String(text == null ? '' : text).split(/(?<=[.!?…])\s+/).forEach(sent => {
            sent = sent.trim();
            if (!sent) return;
            if (sent.length <= lim) { push(sent); return; }
            sent.split(/(?<=[,;:])\s+/).forEach(cl => {
                while (cl.length > lim) { const at = cl.lastIndexOf(' ', lim); const cut = at > 0 ? at : lim; push(cl.slice(0, cut).trim()); cl = cl.slice(cut).trim(); }
                if (cl) push(cl);
            });
        });
        if (cur) out.push(cur);
        return out;
    }
    /** at most `max` characters (default 3000) are spoken; a cut ends at a sentence or word and says the rest is on screen */
    function capSpeech(text, max) {
        const s = String(text == null ? '' : text), lim = max > 50 ? max : 3000;
        if (s.length <= lim) return s;
        const head = s.slice(0, lim), stop = Math.max(head.lastIndexOf('. '), head.lastIndexOf('! '), head.lastIndexOf('? ')), sp = head.lastIndexOf(' ');
        return (stop >= lim * 0.6 ? head.slice(0, stop + 1) : head.slice(0, sp > 0 ? sp : lim)).trim() + ' …and more on screen.';
    }
    /** adds {kind, text} to the speech queue: alerts go before the first non-alert (in arrival order), identical pending text is dropped. Mutates and returns the queue. */
    function enqueueSpeech(queue, item) {
        const q = Array.isArray(queue) ? queue : [];
        if (!item || !String(item.text || '').trim()) return q;
        const key = normalizeKey(item.text);
        if (q.some(x => normalizeKey(x.text) === key)) return q;
        if (item.kind === 'alerts') { let i = 0; while (i < q.length && q[i].kind === 'alerts') i++; q.splice(i, 0, item); } else q.push(item);
        return q;
    }
    /** true when what the microphone heard is (mostly) our own voice: at least 2 words, 60 % of them found in the spoken text */
    function isEcho(heard, spoken) {
        const words = normalizeKey(heard).split(' ').filter(Boolean), said = new Set(normalizeKey(spoken).split(' ').filter(Boolean));
        return words.length >= 2 && said.size > 0 && words.filter(w => said.has(w)).length / words.length >= 0.6;
    }
    /** saved voice name when present, else a local en-IN, en-GB, en-US voice (in that order), else null (the browser default) */
    function pickVoice(voices, name) {
        const list = Array.isArray(voices) ? voices.filter(v => v && v.name) : [];
        const named = name ? list.find(v => v.name === name) : null;
        if (named) return named;
        let best = null, top = 0;
        list.forEach(v => {
            const i = ['en-in', 'en-gb', 'en-us'].indexOf(String(v.lang || '').toLowerCase().replace('_', '-'));
            const score = i < 0 ? 0 : (v.localService ? 10 : 0) + 3 - i;
            if (score > top) { best = v; top = score; }
        });
        return best;
    }
    /** saved {name, rate} -> valid settings (rate 0.8 to 1.4, default 1) */
    function voiceSettings(saved) {
        const v = (saved && typeof saved === 'object') ? saved : {}, r = Number(v.rate);
        return { name: typeof v.name === 'string' ? v.name.slice(0, 200) : '', rate: isFinite(r) && r > 0 ? Math.round(Math.min(1.4, Math.max(0.8, r)) * 100) / 100 : 1 };
    }

    /* ---- markdown (pure parser + DOM builder). Model text becomes a small AST, then DOM built with createElement/textContent only (never innerHTML).
       Links: only http(s)/mailto become anchors. Limits keep it linear: 20k chars, nesting caps, bounded URL scans, delimiter lists with no re-scans. */
    const MD_MAX = 20000, MD_DEPTH = 5, MD_INLINE_DEPTH = 6, MD_URL_MAX = 2000, MD_DEST_MAX = 1000;
    const MD_PUNCT = /[\p{P}\p{S}]/u, MD_WORD = /[\p{L}\p{N}]/u, MD_ESCAPABLE = /[!-\/:-@\[-`{-~]/;

    /** a link target allowed to become an anchor (http, https, mailto), cleaned; '' otherwise (javascript:, data:, file:, relative ...) */
    function safeHref(url) {
        const u = String(url == null ? '' : url).trim();
        if (!/^(?:https?:\/\/[^\s\/?#\\]+|mailto:[^\s@]+@[^\s@]+)/i.test(u)) return '';
        return u.replace(/[\u0000- \u007f"<>`]/g, c => encodeURIComponent(c));
    }
    function linkHost(href) {
        try { const u = new URL(href); return u.protocol === 'mailto:' ? '' : u.hostname; }
        catch (_) { const m = /^https?:\/\/([^\/?#:\\]+)/i.exec(href); return m ? m[1].toLowerCase() : ''; }
    }
    /** short display text for a bare URL: host + path (+ query), no scheme, cut at 50 chars */
    function shortUrl(href) {
        let s;
        if (/^mailto:/i.test(href)) s = href.slice(7).split('?')[0];
        else { try { const u = new URL(href); s = u.hostname + (u.pathname === '/' ? '' : u.pathname) + u.search; } catch (_) { s = href.replace(/^https?:\/\//i, ''); } }
        return s.length > 50 ? s.slice(0, 49) + '…' : s;
    }
    const mdLink = (href, kids, title, bare) => ({ t: 'link', href, title: title || '', host: linkHost(href), bare: !!bare, c: kids });

    /** "(dest "title")" starting at src[p] === '(' -> {url, title, end} or null (scans at most MD_URL_MAX chars) */
    function parseDest(src, p) {
        const n = src.length, lim = Math.min(n, p + MD_DEST_MAX);
        let i = p + 1, url = '', title = '';
        while (i < lim && (src[i] === ' ' || src[i] === '\t')) i++;
        if (src[i] === '<') {
            const e = src.indexOf('>', i);
            if (e < 0 || e > lim || src.slice(i, e).indexOf('\n') >= 0) return null;
            url = src.slice(i + 1, e); i = e + 1;
        } else {
            const st = i; let depth = 0;
            while (i < lim) {
                const c = src[i];
                if (c === ' ' || c === '\t' || c === '\n') break;
                if (c === '\\' && i + 1 < lim) { i += 2; continue; }
                if (c === '(') depth++;
                else if (c === ')') { if (!depth) break; depth--; }
                i++;
            }
            url = src.slice(st, i).replace(/\\([!-\/:-@\[-`{-~])/g, '$1');
        }
        while (i < lim && (src[i] === ' ' || src[i] === '\t')) i++;
        const q = src[i];
        if (q === '"' || q === "'" || q === '(') {
            const e = src.indexOf(q === '(' ? ')' : q, i + 1);
            if (e < 0 || e > lim) return null;
            title = src.slice(i + 1, e); i = e + 1;
            while (i < lim && (src[i] === ' ' || src[i] === '\t')) i++;
        }
        return src[i] === ')' ? { url, title, end: i + 1 } : null;
    }

    const MD_AUTO = /<((?:https?:\/\/|mailto:)[^\s<>]{1,2000})>/iy, MD_MAIL = /<([^\s@<>]{1,100}@[^\s@<>]{1,200}\.[^\s<>]{1,100})>/y;
    /** inline markdown -> nodes: {t:'text',v} {t:'br'} {t:'code',v} {t:'b'|'i'|'s',c} {t:'link',href,title,host,bare,c}. One pass over a node list and a delimiter list (no backtracking). */
    function parseInline(input) {
        const src = String(input == null ? '' : input).slice(0, MD_MAX), n = src.length;
        const head = { t: 'text', v: '' }, dHead = {};
        let tail = head, dTail = dHead, buf = '', i = 0, ticks = null;
        const brackets = [];
        const push = nd => { nd.prev = tail; nd.next = null; tail.next = nd; tail = nd; return nd; };
        const flush = () => { if (buf) { push({ t: 'text', v: buf }); buf = ''; } };
        const unNode = nd => { nd.prev.next = nd.next; if (nd.next) nd.next.prev = nd.prev; else tail = nd.prev; };
        const unDelim = d => { d.dprev.dnext = d.dnext; if (d.dnext) d.dnext.dprev = d.dprev; else dTail = d.dprev; };
        const nextTicks = (from, k) => {      // start of the next backtick run of exactly k at or after `from`; each length keeps a forward-only cursor
            if (!ticks) { ticks = {}; const re = /`+/g; let m; while ((m = re.exec(src))) (ticks[m[0].length] = ticks[m[0].length] || { p: [], at: 0 }).p.push(m.index); }
            const q = ticks[k]; if (!q) return -1;
            while (q.at < q.p.length && q.p[q.at] < from) q.at++;
            return q.at < q.p.length ? q.p[q.at] : -1;
        };
        const stripLinks = list => { const out = []; list.forEach(x => { if (x.t === 'link') stripLinks(x.c).forEach(y => out.push(y)); else { if (x.c) x.c = stripLinks(x.c); out.push(x); } }); return out; };
        const depthOf = list => list.reduce((m, x) => Math.max(m, x.dep || 0), 0);
        const plain = list => list.map(x => x.c ? plain(x.c) : (x.v || '')).join('');
        const processEmphasis = bottom => {
            const stopAt = {};
            let c = bottom.dnext;
            while (c) {
                if (!c.close) { const nx = c.dnext; if (!c.open) unDelim(c); c = nx; continue; }
                let o = c.dprev, use = 0;
                const stop = stopAt[c.ch];
                while (o && o !== bottom && o !== stop) {
                    if (o.ch === c.ch && o.open) { use = (o.n >= 2 && c.n >= 2) ? 2 : (c.ch === '~' ? 0 : 1); if (use) break; }
                    o = o.dprev;
                }
                if (!use || !o || o === bottom || o === stop) { stopAt[c.ch] = c.dprev; const nx = c.dnext; c.close = false; if (!c.open) unDelim(c); c = nx; continue; }
                const kids = []; for (let x = o.next; x !== c; x = x.next) kids.push(x);
                const dep = depthOf(kids) + 1;
                if (dep > MD_INLINE_DEPTH) { o.open = false; if (!o.close) unDelim(o); continue; }       // too deeply nested: leave those markers literal
                const wrap = { t: use === 2 ? (c.ch === '~' ? 's' : 'b') : 'i', c: kids, dep, prev: o, next: c };
                o.next = wrap; c.prev = wrap; o.dnext = c; c.dprev = o;
                o.n -= use; c.n -= use; o.v = o.ch.repeat(o.n); c.v = c.ch.repeat(c.n);
                if (!o.n) { unNode(o); unDelim(o); }
                if (!c.n) { const nx = c.dnext; unNode(c); unDelim(c); c = nx; }
            }
            dTail = bottom; bottom.dnext = null;
        };
        while (i < n) {
            const ch = src[i];
            if (ch === '\\') {
                const nx = src[i + 1];
                if (nx === '\n') { flush(); push({ t: 'br' }); i += 2; }
                else if (nx && MD_ESCAPABLE.test(nx)) { buf += nx; i += 2; }
                else { buf += ch; i++; }
            } else if (ch === '\n') {
                buf = buf.trimEnd(); flush(); push({ t: 'br' }); i++;
                while (src[i] === ' ' || src[i] === '\t') i++;
            } else if (ch === '`') {
                let k = 1; while (src[i + k] === '`') k++;
                const j = nextTicks(i + k, k);
                if (j < 0) { buf += src.slice(i, i + k); i += k; continue; }
                let code = src.slice(i + k, j).replace(/\n/g, ' ');
                if (code.length > 2 && code[0] === ' ' && code[code.length - 1] === ' ' && code.trim()) code = code.slice(1, -1);
                flush(); push({ t: 'code', v: code }); i = j + k;
            } else if (ch === '<') {
                MD_AUTO.lastIndex = i; let m = MD_AUTO.exec(src), url = m && m[1];
                if (!m) { MD_MAIL.lastIndex = i; m = MD_MAIL.exec(src); url = m && 'mailto:' + m[1]; }
                const href = m ? safeHref(url) : '';
                if (href) { flush(); push(mdLink(href, [{ t: 'text', v: shortUrl(href) }], '', true)); i += m[0].length; } else { buf += ch; i++; }
            } else if ((ch === 'h' || ch === 'H') && !(i && MD_WORD.test(src[i - 1])) && /^https?:\/\//i.test(src.slice(i, i + 8))) {
                let e = i + 8; const inLabel = brackets.length > 0;
                while (e < n && e - i < MD_URL_MAX && !/[\s<>"`]/.test(src[e]) && !(inLabel && src[e] === ']')) e++;
                let url = src.slice(i, e), open = 0, close = 0;
                for (let q = 0; q < url.length; q++) { if (url[q] === '(') open++; else if (url[q] === ')') close++; }
                for (;;) {      // trailing punctuation is not part of the URL; a closing ) is kept only when balanced (wikipedia)
                    const last = url[url.length - 1];
                    if (last && '.,;:!?\'*_~'.indexOf(last) >= 0) url = url.slice(0, -1);
                    else if (last === ')' && close > open) { url = url.slice(0, -1); close--; }
                    else break;
                }
                const href = safeHref(url);
                if (href && url.length > 8) { flush(); push(mdLink(href, [{ t: 'text', v: shortUrl(href) }], '', true)); i += url.length; } else { buf += ch; i++; }
            } else if (ch === '*' || ch === '_' || ch === '~') {
                let k = 1; while (src[i + k] === ch) k++;
                const pv = i ? src[i - 1] : '', nx = i + k < n ? src[i + k] : '';
                const ws = c => !c || /\s/.test(c), pu = c => !!c && MD_PUNCT.test(c);
                const left = !ws(nx) && (!pu(nx) || ws(pv) || pu(pv)), right = !ws(pv) && (!pu(pv) || ws(nx) || pu(nx));
                let canOpen = ch === '_' ? left && (!right || pu(pv)) : left, canClose = ch === '_' ? right && (!left || pu(nx)) : right;
                if (pv && nx && MD_WORD.test(pv) && MD_WORD.test(nx)) canOpen = canClose = false;      // snake_case, 2*3*4
                if (ch === '~' && k !== 2) canOpen = canClose = false;
                if (!canOpen && !canClose) { buf += src.slice(i, i + k); i += k; continue; }
                flush();
                const d = push({ t: 'text', v: src.slice(i, i + k), ch, n: k, open: canOpen, close: canClose, dprev: dTail, dnext: null });
                dTail.dnext = d; dTail = d; i += k;
            } else if (ch === '[') {
                const img = buf.endsWith('!');
                if (img) buf = buf.slice(0, -1);
                flush();
                brackets.push({ node: push({ t: 'text', v: img ? '![' : '[' }), img, d: dTail }); i++;
            } else if (ch === ']') {
                const op = brackets.pop(), dest = op && src[i + 1] === '(' ? parseDest(src, i + 1) : null;
                if (!dest) { buf += ch; i++; continue; }
                flush(); processEmphasis(op.d);
                const kids = []; for (let x = op.node.next; x; x = x.next) kids.push(x);
                tail = op.node.prev; tail.next = null;
                const href = safeHref(dest.url);
                let label = stripLinks(kids);
                if (depthOf(label) + 1 > MD_INLINE_DEPTH) label = [{ t: 'text', v: plain(label) }];
                if (href) { const a = mdLink(href, label.length ? label : [{ t: 'text', v: shortUrl(href) }], dest.title, !label.length); a.dep = depthOf(label) + 1; push(a); }
                else label.forEach(x => push(x));         // unsafe target: the label stays as plain text
                i = dest.end;
            } else { buf += ch; i++; }
        }
        flush(); processEmphasis(dHead);
        const clean = list => {
            const out = [];
            list.forEach(x => {
                if (x.t === 'text') { if (!x.v) return; const last = out[out.length - 1]; if (last && last.t === 'text') last.v += x.v; else out.push({ t: 'text', v: x.v }); }
                else if (x.t === 'br') out.push({ t: 'br' });
                else if (x.t === 'code') out.push({ t: 'code', v: x.v });
                else if (x.t === 'link') out.push({ t: 'link', href: x.href, title: x.title, host: x.host, bare: x.bare, c: clean(x.c) });
                else out.push({ t: x.t, c: clean(x.c) });
            });
            return out;
        };
        const top = []; for (let x = head.next; x; x = x.next) top.push(x);
        return clean(top);
    }

    /* block level */
    const indentOf = l => { let k = 0; while (k < l.length && (l[k] === ' ' || l[k] === '\t')) k += l[k] === '\t' ? 4 : 1; return k; };
    const stripIndent = (l, k) => { let j = 0, w = 0; while (j < l.length && w < k && (l[j] === ' ' || l[j] === '\t')) { w += l[j] === '\t' ? 4 : 1; j++; } return l.slice(j); };
    function fenceOpen(l) {
        const ind = indentOf(l); if (ind > 3) return null;
        const s = l.slice(stripIndentLen(l)), ch = s[0];
        if (ch !== '`' && ch !== '~') return null;
        let k = 1; while (s[k] === ch) k++;
        if (k < 3) return null;
        const info = s.slice(k).trim();
        if (ch === '`' && info.indexOf('`') >= 0) return null;
        const lang = (info.split(/\s/)[0] || '').replace(/[^\w+#.\-]/g, '').slice(0, 20);
        return { ch, len: k, ind, lang };
    }
    const stripIndentLen = l => { let j = 0; while (j < l.length && (l[j] === ' ' || l[j] === '\t')) j++; return j; };
    function fenceClose(l, f) {
        if (indentOf(l) > 3) return false;
        const s = l.trim(); if (s.length < f.len) return false;
        for (let k = 0; k < s.length; k++) if (s[k] !== f.ch) return false;
        return true;
    }
    function headingOf(l) {
        if (indentOf(l) > 3) return null;
        const s = l.trim(); let k = 0; while (s[k] === '#') k++;
        if (k < 1 || k > 6 || (s.length > k && s[k] !== ' ' && s[k] !== '\t')) return null;
        let text = s.slice(k).trim(), e = text.length;
        while (e > 0 && text[e - 1] === '#') e--;
        if (e < text.length && (e === 0 || text[e - 1] === ' ' || text[e - 1] === '\t')) text = text.slice(0, e).trim();
        return text ? { level: k, text } : null;
    }
    function isHr(l) {
        if (indentOf(l) > 3) return false;
        const s = l.trim(), f = s[0]; if (f !== '-' && f !== '*' && f !== '_') return false;
        let c = 0; for (let k = 0; k < s.length; k++) { if (s[k] === f) c++; else if (s[k] !== ' ' && s[k] !== '\t') return false; }
        return c >= 3;
    }
    const isQuote = l => indentOf(l) <= 3 && l.trimStart()[0] === '>';
    function listItem(l) {
        const ind = indentOf(l), s = l.slice(stripIndentLen(l));
        let k = 0, ord = false, num = 1;
        if ('-*+'.indexOf(s[0]) >= 0 && s[0]) k = 1;
        else { while (k < s.length && k < 10 && s[k] >= '0' && s[k] <= '9') k++; if (!k || k > 9 || (s[k] !== '.' && s[k] !== ')')) return null; ord = true; num = parseInt(s.slice(0, k), 10); k++; }
        if (s[k] !== ' ' && s[k] !== '\t') return null;
        let sp = 0; while (s[k + sp] === ' ' || s[k + sp] === '\t') sp++;
        const rest = s.slice(k + sp);
        return rest.trim() ? { ind, ord, num, rest, mlen: k + (sp > 4 ? 1 : sp) } : null;
    }
    const splitRow = line => {
        let s = line.trim(); if (s[0] === '|') s = s.slice(1);
        if (s.endsWith('|') && !s.endsWith('\\|')) s = s.slice(0, -1);
        const cells = []; let cur = '';
        for (let k = 0; k < s.length; k++) {
            const c = s[k];
            if (c === '\\' && s[k + 1] === '|') { cur += '\\|'; k++; } else if (c === '|') { cells.push(cur.trim()); cur = ''; } else cur += c;
        }
        cells.push(cur.trim()); return cells;
    };
    /** header line + separator line -> {cols, align} or null (a header without a matching separator is just text) */
    function tableAt(lines, i) {
        const h = lines[i], s = lines[i + 1];
        if (s === undefined || h.indexOf('|') < 0 || s.indexOf('-') < 0 || indentOf(h) > 3) return null;
        const hc = splitRow(h), sc = splitRow(s);
        if (hc.length !== sc.length || hc.length > 20 || !sc.every(c => /^:?-+:?$/.test(c))) return null;
        return { cols: hc.length, head: hc, align: sc.map(c => (c[0] === ':' ? (c[c.length - 1] === ':' ? 'c' : 'l') : (c[c.length - 1] === ':' ? 'r' : ''))) };
    }
    const startsBlock = (lines, i) => {
        const l = lines[i], li = listItem(l);
        return !!(fenceOpen(l) || headingOf(l) || isHr(l) || isQuote(l) || (li && (!li.ord || li.num === 1)) || (l.indexOf('|') >= 0 && tableAt(lines, i)));
    };

    function parseList(lines, i, depth) {
        const first = listItem(lines[i]), n = lines.length, items = [];
        while (i < n) {
            const it = listItem(lines[i]);
            if (!it || it.ord !== first.ord || it.ind > first.ind + 1) break;
            const content = [it.rest], off = it.ind + it.mlen; i++;
            while (i < n) {
                const l = lines[i];
                if (!l.trim()) {      // a blank line stays in the item only when the next text is indented under it
                    let j = i + 1; while (j < n && !lines[j].trim()) j++;
                    if (j < n && indentOf(lines[j]) >= it.ind + 2) { for (; i < j; i++) content.push(''); continue; }
                    break;
                }
                const ind = indentOf(l);
                if (ind >= it.ind + 2) { content.push(stripIndent(l, Math.min(ind, off))); i++; }
                else if (content[content.length - 1].trim() && !listItem(l) && !startsBlock(lines, i)) { content.push(l.trim()); i++; }      // lazy continuation
                else break;
            }
            const blocks = parseBlocks(content, depth + 1), c = blocks.length && blocks[0].t === 'p' ? blocks.shift().c : [];
            items.push({ c, blocks });
        }
        return { node: { t: first.ord ? 'ol' : 'ul', start: first.ord ? first.num : 1, items }, next: i };
    }

    /** lines -> block nodes: {t:'p',c} {t:'h',level,c} {t:'code',lang,text} {t:'ul'|'ol',start,items:[{c,blocks}]} {t:'quote',c:blocks} {t:'hr'} {t:'table',align,head,rows} */
    function parseBlocks(lines, depth) {
        if (depth > MD_DEPTH) return [{ t: 'p', c: parseInline(lines.join('\n')) }];
        const out = [], n = lines.length;
        let i = 0;
        while (i < n) {
            const line = lines[i];
            if (!line.trim()) { i++; continue; }
            const fo = fenceOpen(line);
            if (fo) {
                const body = []; i++;
                while (i < n && !fenceClose(lines[i], fo)) { body.push(stripIndent(lines[i], fo.ind)); i++; }
                if (i < n) i++; else while (body.length && !body[body.length - 1].trim()) body.pop();      // an unclosed fence runs to the end
                out.push({ t: 'code', lang: fo.lang, text: body.join('\n') }); continue;
            }
            const h = headingOf(line);
            if (h) { out.push({ t: 'h', level: h.level, c: parseInline(h.text) }); i++; continue; }
            if (isHr(line)) { out.push({ t: 'hr' }); i++; continue; }
            if (isQuote(line)) {
                const inner = [];
                while (i < n && isQuote(lines[i])) { const s = lines[i].trimStart().slice(1); inner.push(s[0] === ' ' ? s.slice(1) : s); i++; }
                out.push({ t: 'quote', c: parseBlocks(inner, depth + 1) }); continue;
            }
            if (listItem(line)) { const r = parseList(lines, i, depth); out.push(r.node); i = r.next; continue; }
            const tb = line.indexOf('|') >= 0 ? tableAt(lines, i) : null;
            if (tb) {
                const rows = []; i += 2;
                while (i < n && lines[i].trim() && lines[i].indexOf('|') >= 0 && rows.length < 200) {
                    const cells = splitRow(lines[i]); while (cells.length < tb.cols) cells.push('');
                    rows.push(cells.slice(0, tb.cols).map(parseInline)); i++;
                }
                out.push({ t: 'table', align: tb.align, head: tb.head.map(parseInline), rows }); continue;
            }
            const para = [line.trim()]; i++;
            while (i < n && lines[i].trim() && !startsBlock(lines, i)) { para.push(lines[i].trim()); i++; }
            out.push({ t: 'p', c: parseInline(para.join('\n')) });
        }
        return out;
    }
    /** model markdown -> block AST. Never throws (falls back to one plain paragraph); input is capped at 20k chars. */
    function parseMarkdown(text) {
        let raw = '';
        try { raw = String(text == null ? '' : text).replace(/\r\n?/g, '\n').slice(0, MD_MAX); return parseBlocks(raw.split('\n'), 0); }
        catch (e) { warn('markdown', e); return raw.trim() ? [{ t: 'p', c: [{ t: 'text', v: raw }] }] : []; }
    }

    /* DOM builder: createElement / createTextNode / setAttribute only. opts: { onInteract(), copy(text) } */
    function mdEl(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
    function mdLinkEl(nd, opts) {
        const a = mdEl('a', 'ls-link');
        a.setAttribute('href', nd.href); a.setAttribute('target', '_blank'); a.setAttribute('rel', 'noopener noreferrer nofollow'); a.setAttribute('title', nd.href);
        mdInline(a, nd.c, opts);
        a.appendChild(mdEl('span', 'ls-host', (nd.bare || !nd.host ? '' : nd.host + ' ') + '↗'));
        a.addEventListener('click', ev => { try { ev.stopPropagation(); if (opts && opts.onInteract) opts.onInteract(); } catch (e) { warn('md-link', e); } });
        return a;
    }
    function mdInline(parent, nodes, opts) {
        nodes.forEach(nd => {
            if (nd.t === 'text') parent.appendChild(document.createTextNode(nd.v));
            else if (nd.t === 'br') parent.appendChild(mdEl('br'));
            else if (nd.t === 'code') parent.appendChild(mdEl('code', 'ls-md-ic', nd.v));
            else if (nd.t === 'link') parent.appendChild(mdLinkEl(nd, opts));
            else { const e = mdEl(nd.t === 'b' ? 'strong' : nd.t === 'i' ? 'em' : 'del'); mdInline(e, nd.c, opts); parent.appendChild(e); }
        });
    }
    function mdCodeEl(b, opts) {
        const box = mdEl('div', 'ls-md-code'), bar = mdEl('div', 'ls-md-code-bar'), cp = mdEl('button', 'ls-md-copy', 'Copy'), pre = mdEl('pre'), code = mdEl('code', '', b.text);
        cp.type = 'button'; cp.setAttribute('aria-label', 'Copy code');
        cp.addEventListener('click', ev => {
            try {
                ev.stopPropagation(); if (opts && opts.onInteract) opts.onInteract();
                if (opts && opts.copy) opts.copy(b.text); else navigator.clipboard.writeText(b.text);
                cp.textContent = 'Copied'; setTimeout(() => { cp.textContent = 'Copy'; }, 1500);
            } catch (e) { warn('md-copy', e); }
        });
        pre.tabIndex = 0; pre.appendChild(code);
        bar.appendChild(mdEl('span', 'ls-md-lang', b.lang || 'code')); bar.appendChild(cp);
        box.appendChild(bar); box.appendChild(pre);
        return box;
    }
    function mdBlocks(parent, blocks, opts) {
        blocks.forEach(b => {
            if (b.t === 'p') { const e = mdEl('p'); mdInline(e, b.c, opts); parent.appendChild(e); }
            else if (b.t === 'h') { const e = mdEl('div', 'ls-md-h ls-md-h' + b.level); e.setAttribute('role', 'heading'); e.setAttribute('aria-level', String(Math.min(6, b.level + 2))); mdInline(e, b.c, opts); parent.appendChild(e); }
            else if (b.t === 'code') parent.appendChild(mdCodeEl(b, opts));
            else if (b.t === 'hr') parent.appendChild(mdEl('hr'));
            else if (b.t === 'quote') { const e = mdEl('blockquote'); mdBlocks(e, b.c, opts); parent.appendChild(e); }
            else if (b.t === 'ul' || b.t === 'ol') {
                const e = mdEl(b.t); if (b.t === 'ol' && b.start !== 1) e.setAttribute('start', String(b.start));
                b.items.forEach(it => { const li = mdEl('li'); mdInline(li, it.c, opts); mdBlocks(li, it.blocks, opts); e.appendChild(li); });
                parent.appendChild(e);
            } else if (b.t === 'table') {
                const wrap = mdEl('div', 'ls-md-table'), tb = mdEl('table'), hd = mdEl('thead'), bd = mdEl('tbody');
                const row = (cells, tag, host) => { const tr = mdEl('tr'); cells.forEach((c, k) => { const td = mdEl(tag, b.align[k] ? 'ls-al-' + b.align[k] : ''); mdInline(td, c, opts); tr.appendChild(td); }); host.appendChild(tr); };
                row(b.head, 'th', hd); b.rows.forEach(r => row(r, 'td', bd));
                wrap.tabIndex = 0; tb.appendChild(hd); tb.appendChild(bd); wrap.appendChild(tb); parent.appendChild(wrap);
            }
        });
    }
    /** replace the children of `container` with the rendered markdown of `text`; never throws (plain text on any failure) */
    function renderMarkdownInto(container, text, opts) {
        const raw = String(text == null ? '' : text);
        try {
            const frag = document.createDocumentFragment();
            mdBlocks(frag, parseMarkdown(raw), opts);
            container.textContent = ''; container.classList.add('ls-md'); container.appendChild(frag);
        } catch (e) { warn('markdown', e); container.textContent = raw; }
    }
    /** inline-only variant (bold, italic, code, links) for one-line titles */
    function renderInlineInto(container, text, opts) {
        const raw = String(text == null ? '' : text);
        try {
            const frag = document.createDocumentFragment();
            mdInline(frag, parseInline(raw.replace(/\s*\n\s*/g, ' ')), opts);
            container.textContent = ''; container.classList.add('ls-md'); container.appendChild(frag);
        } catch (e) { warn('markdown', e); container.textContent = raw; }
    }

    /** Answer depth -> the token_mode sent with one analyze call. depth: 'lean' | 'normal' | 'auto' (anything else = auto);
     *  reason: why the call runs ('manual' = Analyze now, 'typed' = typed question, else automatic); runnerRemote: the runner is remote / paid. */
    function tokenModeFor(depth, reason, runnerRemote) {
        if (depth === 'lean' || depth === 'normal') return depth;
        if (!runnerRemote) return 'normal';
        return reason === 'manual' || reason === 'typed' ? 'normal' : 'lean';
    }

    /* ---- network resilience (pure): connection quality, backoff, the speech-clip queue, job / session resume */
    const CONN_WINDOW_MS = 60000, JOB_MAX_AGE_MS = 45 * 60000, SESSION_RESUME_MS = 12 * 3600000;
    const SEG_MAX_COUNT = 60, SEG_MAX_BYTES = 30 * 1024 * 1024, OFFLINE_BUFFER_MAX_MS = 120000, CLIENT_JOB_RE = /^[A-Za-z0-9_-]{8,64}$/;

    /** samples: [{ts, ms, ok}] of listen requests. The last 60 s -> {samples (sorted), total, fails, medianMs, maxMs}. ms may be null (a transcribe: STT time is not network time); the median uses answered requests only. */
    function connSummary(samples, nowMs) {
        const w = (Array.isArray(samples) ? samples : []).filter(s => s && typeof s.ts === 'number' && nowMs - s.ts >= 0 && nowMs - s.ts <= CONN_WINDOW_MS).sort((a, b) => a.ts - b.ts);
        const okMs = w.filter(s => s.ok && typeof s.ms === 'number').map(s => s.ms).sort((a, b) => a - b), n = okMs.length;
        const all = w.filter(s => typeof s.ms === 'number').map(s => s.ms);
        return { samples: w, total: w.length, fails: w.filter(s => !s.ok).length, medianMs: n ? (n % 2 ? okMs[(n - 1) / 2] : (okMs[n / 2 - 1] + okMs[n / 2]) / 2) : 0, maxMs: all.length ? Math.max.apply(null, all) : 0 };
    }
    /** 'offline' (the browser says so, or the last 3 requests failed) > 'unstable' (2+ failures, or 30 %+ with at least 3 requests) > 'slow' (median 1.5 s+, or any request over 8 s) > 'good'. online: navigator.onLine (default true). */
    function connQuality(samples, nowMs, online) {
        const c = connSummary(samples, nowMs);
        if (online === false || (c.total >= 3 && c.samples.slice(-3).every(s => !s.ok))) return 'offline';
        if (c.fails >= 2 || (c.total >= 3 && c.fails / c.total >= 0.3)) return 'unstable';
        if (c.medianMs >= 1500 || c.maxMs > 8000) return 'slow';
        return 'good';
    }
    /** attempt (0-based) -> min(cap, base * 2^attempt) */
    function backoffMs(attempt, baseMs, capMs) { return Math.min(capMs, baseMs * Math.pow(2, Math.min(20, Math.max(0, Math.floor(Number(attempt) || 0))))); }
    /** wait before the next job poll: 1.5 s growing by 0.5 s to 4 s while answers arrive; 2 s doubling to 15 s while polls fail */
    function pollDelayMs(pollIdx, fails) { return fails > 0 ? backoffMs(fails - 1, 2000, 15000) : Math.min(4000, 1500 + 500 * Math.max(0, Math.floor(Number(pollIdx) || 0))); }
    /** one /voice/transcribe answer -> 'ok' | 'retry' (network, timeout, 5xx, 429, a non-JSON 200) | 'unavailable' (the server says no STT: ok false, 404, 401, 403) | 'skip' (413 and other 4xx: this clip can never work) */
    function transcribeOutcome(status, data) {
        const st = Number(status) || 0;
        if (st === 200) return data && data.ok === true ? 'ok' : (data && data.ok === false ? 'unavailable' : 'retry');
        if (st === 0 || st === 408 || st === 429 || st >= 500) return 'retry';
        if (st === 401 || st === 403 || st === 404) return 'unavailable';
        return 'skip';
    }
    /** clips are kept in capture order (ts, then seq); the queue is a new array */
    function queueInsert(queue, seg) {
        const q = Array.isArray(queue) ? queue.slice() : [];
        let i = q.length;
        while (i > 0 && (q[i - 1].ts > seg.ts || (q[i - 1].ts === seg.ts && (q[i - 1].seq || 0) > (seg.seq || 0)))) i--;
        q.splice(i, 0, seg);
        return q;
    }
    const queueBytes = queue => (Array.isArray(queue) ? queue : []).reduce((n, s) => n + (Number(s && s.size) || 0), 0);
    /** drop the OLDEST clips until at most maxCount clips / maxBytes remain -> {queue, dropped} */
    function queueTrim(queue, maxCount, maxBytes) {
        const q = Array.isArray(queue) ? queue.slice() : [], dropped = [];
        let bytes = queueBytes(q);
        while (q.length && (q.length > maxCount || bytes > maxBytes)) { const d = q.shift(); bytes -= Number(d.size) || 0; dropped.push(d); }
        return { queue: q, dropped };
    }
    /** seconds of 16 kHz mono 16-bit audio in a wav of `size` bytes */
    const segSeconds = size => Math.max(0, ((Number(size) || 0) - 44) / 32000);
    /** the marker shown next to a transcript line: 'recovered' (offline buffer), 'delayed' (retried, or transcribed 45 s+ after capture), else '' */
    function segmentTag(seg, nowMs) {
        const s = seg || {};
        return s.origin === 'offline' ? 'recovered' : ((s.tries > 0 || nowMs - (s.ts || nowMs) > 45000) ? 'delayed' : '');
    }
    /** puts a transcript line at its capture time (after lines with the same or an earlier ts); mutates and returns the list */
    function insertByTime(list, item) {
        let i = list.length;
        while (i > 0 && list[i - 1].ts > item.ts) i--;
        list.splice(i, 0, item);
        return list;
    }
    /** the in-flight job saved with the session ({job_id, client_job_id, sent, startedAt, req}) -> 'none' | 'drop' (unusable) | 'restore' (older than the server keeps results: put the text back) | 'poll' | 'create' (killed before the create answered: re-send it, same client_job_id) */
    function jobResumeDecision(job, nowMs) {
        if (!job || typeof job !== 'object') return 'none';
        if (!CLIENT_JOB_RE.test(String(job.client_job_id || '')) || typeof job.sent !== 'string' || !job.sent.trim()) return 'drop';
        if (!(nowMs - (Number(job.startedAt) || 0) < JOB_MAX_AGE_MS)) return 'restore';
        if (job.job_id) return 'poll';
        return job.req && typeof job.req === 'object' ? 'create' : 'restore';
    }
    /** a stored session continues after a reload when it still has unanalysed text or a running job and was active in the last 12 h */
    function shouldResumeSession(s, nowMs) {
        if (!s || typeof s !== 'object') return false;
        const job = s.job && typeof s.job === 'object' ? s.job : null;
        if (!(job && job.client_job_id) && !(typeof s.pending === 'string' && s.pending.trim())) return false;
        const tr = Array.isArray(s.transcript) && s.transcript.length ? s.transcript[s.transcript.length - 1].ts : 0;
        return nowMs - Math.max(Number(s.startedAt) || 0, Number(tr) || 0, job ? Number(job.startedAt) || 0 : 0) < SESSION_RESUME_MS;
    }

    const pure = { normalizeKey, isQuestionLike, shouldAnalyze, mergeAnalysis, sessionToMarkdown, errorToBanner, newSession, encodeWav, rms, listMics, resolveMic, micConstraints,
                   attentionSettings, attentionDue, attentionLabel, isLowContent, updateTopicState, callBudget, isStalled, uiState, ATTENTION_DEFAULTS, ANALYZE_GAP_MS, ANALYZE_MIN_CHARS,
                   toSpeakable, splitForSpeech, capSpeech, enqueueSpeech, isEcho, pickVoice, voiceSettings, isEmptySession,
                   parseMarkdown, parseInline, renderMarkdownInto, renderInlineInto, safeHref, shortUrl, tokenModeFor,
                   connSummary, connQuality, backoffMs, pollDelayMs, transcribeOutcome, queueInsert, queueTrim, queueBytes, segSeconds, segmentTag, insertByTime, jobResumeDecision, shouldResumeSession,
                   SEG_MAX_COUNT, SEG_MAX_BYTES, OFFLINE_BUFFER_MAX_MS };

    /* ================================================================== page (skipped when there is no DOM, e.g. in node tests) */
    if (typeof document === 'undefined' || !document.getElementById('toggle-btn')) return pure;

    const $ = id => document.getElementById(id);
    const safe = (name, fn) => (...args) => { try { return fn(...args); } catch (e) { warn(name, e); } };
    const icons = () => { try { if (root.lucide) root.lucide.createIcons(); } catch (_) { /* icons are decoration */ } };

    /* ---- persistence: localStorage (crag.* JSON, like the main page) with the crag_listen_prefs cookie as a fallback */
    const PREF_KEYS = ['runner', 'tokenMode', 'listen.repo', 'listen.web', 'listen.theme', 'listen.tts', 'listen.sound', 'listen.mic', 'listen.attention', 'listen.voice', 'listen.ui'];
    const cookiePrefs = () => { try { const m = document.cookie.match(/(?:^|; )crag_listen_prefs=([^;]*)/); return m ? JSON.parse(decodeURIComponent(m[1])) || {} : {}; } catch (_) { return {}; } };
    const LS = {
        get(k, d) {
            try { const v = localStorage.getItem('crag.' + k); if (v !== null) return JSON.parse(v); } catch (_) { /* fall through to the cookie */ }
            if (PREF_KEYS.indexOf(k) !== -1) { const c = cookiePrefs(); if (c[k] !== undefined) return c[k]; }
            return d;
        },
        set(k, v) {
            try { localStorage.setItem('crag.' + k, JSON.stringify(v)); } catch (_) { /* storage unavailable: the cookie below still holds the preference */ }
            if (PREF_KEYS.indexOf(k) !== -1) {
                try { const c = cookiePrefs(); c[k] = v; document.cookie = 'crag_listen_prefs=' + encodeURIComponent(JSON.stringify(c)) + '; Max-Age=' + (180 * 86400) + '; Path=/; SameSite=Lax'; } catch (_) { /* cookies off */ }
            }
        }
    };

    const GENERAL = '__general__';
    const L = {
        listening: false, mode: 'browser', cfg: {}, repos: [], runners: [], defaultRunner: '', serverTokenMode: '', depth: LS.get('tokenMode', ''), lastMode: '', runner: LS.get('runner', ''), repo: LS.get('listen.repo', ''), web: LS.get('listen.web', 'auto'),
        session: null, pending: '', overlap: '', lastAnalyzeAt: 0, questionPending: false, inFlight: false, queued: false, fails: 0, retryAt: 0, startedAt: 0,
        choosing: false, recog: null, recogStart: 0, quickFails: 0, stream: null, ctx: null, proc: null, node: null, meterTimer: null, level: 0, hiddenTimer: null,
        banners: {}, interim: '', spoken: new Set(),
        net: [], connText: 'online', wake: {}, reconnecting: false, job: null, q: [], qBusy: false, qFails: 0, sttDown: false, netDown: false, netUpAt: 0, flaps: 0, probe: null,
        offBuf: false, offBufMs: 0, offFull: false, offOpened: false, backlogFullAt: 0,
        mic: { id: '', label: '' }, mics: [], micPerm: false, micRestored: false, micOp: Promise.resolve(), micBrowserNoted: false, lostBusy: false,
        attn: attentionSettings(LS.get('listen.attention', null)), ot: { offTopic: false, streak: 0 }, calls: (() => { const v = LS.get('listen.calls', []), now = Date.now(); return Array.isArray(v) ? v.filter(t => typeof t === 'number' && now - t >= 0 && now - t < HOUR_MS) : []; })(),
        att: { lastInteraction: Date.now(), lastTouch: 0, hiddenSince: document.hidden ? Date.now() : 0, listenMs: 0, lastTick: Date.now(), lastAlive: 0, overlay: null, overlayUntil: 0, notif: null, paused: false, pause: null, budget: 'ok' },
    };
    const SR = root.SpeechRecognition || root.webkitSpeechRecognition || null;

    /* ---- session storage */
    function loadSessions() { const v = LS.get('listen.sessions', []); return Array.isArray(v) ? v.filter(s => s && typeof s === 'object').map(ensureSession).filter(s => !isEmptySession(s)) : []; }
    /** what survives a reload besides the session itself: unanalysed text and the in-flight analysis job */
    function syncSession() { const s = L.session; if (!s) return; s.pending = L.pending; s.overlap = L.overlap; s.questionPending = !!L.questionPending; s.job = L.job || null; }
    function storeSession(all) {
        syncSession();
        all = all.filter(s => s.id !== L.session.id);
        if (!isEmptySession(L.session)) all.unshift(L.session);
        all.length = Math.min(all.length, SESSION_CAP);
        LS.set('listen.sessions', all);
    }
    let saveTimer = null;
    function saveSoon() {
        if (saveTimer) return;
        saveTimer = setTimeout(() => {
            saveTimer = null;
            try {
                storeSession(loadSessions());
            } catch (e) { warn('save', e); }
        }, 400);
    }
    function flushSave() {
        if (saveTimer) { clearTimeout(saveTimer); saveTimer = null; }
        try { storeSession(loadSessions()); } catch (e) { warn('save', e); }
    }
    /** reload / tab kill: carry on with the stored session: unanalysed text, and the analysis job that was running (polled again, its result applied) */
    function resumeSession(s) {
        L.session = s; L.pending = typeof s.pending === 'string' ? s.pending : ''; L.overlap = typeof s.overlap === 'string' ? s.overlap : ''; L.questionPending = !!s.questionPending;
        L.lastAnalyzeAt = Date.now(); L.interim = ''; L.ot = { offTopic: false, streak: 0 };
        const job = s.job, d = jobResumeDecision(job, Date.now());
        s.job = null; L.job = null;
        if (d === 'restore') { L.pending = job.sent + L.pending; if (job.wasQuestion) L.questionPending = true; }
        else if (d === 'poll' || d === 'create') { L.job = job; L.inFlight = true; analyzeStart = job.startedAt; setTimeout(() => runJob(job, true).catch(e => warn('resume', e)), 0); }
        renderAll(); setOffTopicUI(); updateAnalyzing(); saveSoon();
        toast('c', 'Resumed your last session.', 3000);
    }
    function startSession() {
        stopReading();
        const id = 's' + Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
        L.session = newSession(id, Date.now());
        L.session.repo = L.repo; L.session.repoLabel = repoLabel(); L.session.runner = runnerLabel();
        L.pending = ''; L.overlap = ''; L.lastAnalyzeAt = 0; L.questionPending = false; L.interim = ''; L.job = null;
        L.session.topic = String(LS.get('listen.topic', '') || '').slice(0, 200); L.ot = { offTopic: false, streak: 0 };
        renderAll(); setOffTopicUI(); saveSoon();
    }

    /* ---- small DOM helpers (textContent only) */
    function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
    /* text/emoji fallback sits inside the <i>; lucide replaces the whole element, so it only shows when the icon CDN is unreachable */
    const ICON_FB = { 'arrow-left': '\u2190', ear: '\u{1F442}', history: '\u{1F550}', settings: '\u2699', 'sun-moon': '\u263E', mic: '\u{1F3A4}', square: '\u25A0', sparkles: '\u2726', send: '\u27A4',
        info: '\u24D8', x: '\u2715', 'folder-git-2': '\u{1F4C1}', 'triangle-alert': '\u26A0', 'help-circle': '?', 'message-square-reply': '\u2713', 'clipboard-list': '\u2630', flag: '\u2691',
        loader: '\u25CC', 'volume-2': '\u{1F50A}', bell: '\u{1F514}', download: '\u2193', 'file-plus': '+', captions: '\u25A4', 'chevron-down': '\u25BE', 'message-circle-off': '\u2715',
        'wifi-off': '\u2301', 'mic-off': '\u{1F507}', gauge: '\u25D4', 'signal-low': '\u2582', activity: '\u223F', upload: '\u2191' };
    function icon(name, cls) {
        const i = document.createElement('i'); i.setAttribute('data-lucide', name); i.className = 'ls-ico' + (cls ? ' ' + cls : ''); i.setAttribute('aria-hidden', 'true');
        i.appendChild(el('span', '', ICON_FB[name] || '\u2022')); return i;
    }
    const MD = { onInteract: () => touch(true), copy: t => copyText(t) };      // links and code Copy buttons count as presence
    function mdBox(cls, text) { const b = el('div', cls); renderMarkdownInto(b, text, MD); return b; }
    function btn(label, onClick, cls) { const b = el('button', cls || 'ls-btn', label); b.type = 'button'; b.addEventListener('click', safe('click', onClick)); return b; }

    const repoLabel = () => (L.repo === GENERAL ? 'General (web)' : ((L.repos.find(r => String(r.repo_id) === String(L.repo)) || {}).title || L.repo || ''));
    const runnerLabel = () => L.runner ? ((L.runners.find(r => r.name === L.runner) || {}).label || L.runner) : ('default' + (L.defaultRunner ? ' (' + L.defaultRunner + ')' : ''));

    /* Answer depth: crag.tokenMode is shared with the chat page ('' = the server's TOKEN_MODE; auto | lean | normal) */
    const DEPTH = { auto: 'Auto', lean: 'Quick', normal: 'Thorough' };
    const depthNow = () => (DEPTH[L.depth] ? L.depth : (DEPTH[L.serverTokenMode] ? L.serverTokenMode : 'auto'));
    const runnerRemote = () => !!(L.runners.find(r => r.name === (L.runner || L.defaultRunner)) || {}).remote;
    function updateDepth() {
        const d = depthNow(), sel = $('depth-select'); if (sel) sel.value = d;
        const note = $('depth-note'); if (note) note.classList.toggle('hidden', !(d === 'normal' && runnerRemote()));
        const m = d === 'auto' ? L.lastMode : d;
        $('st-depth').textContent = (m ? (m === 'lean' ? 'Quick' : 'Thorough') + (d === 'auto' ? ' (Auto)' : '') : 'Auto');
    }
    function updateStrip() {
        updateDepth();
        $('st-repo').textContent = L.repo ? repoLabel() + (L.repo === GENERAL ? '' : ' (' + L.repo + ')') : 'none selected';
        $('st-runner').textContent = runnerLabel();
        $('st-mic').textContent = (L.mode === 'server' ? 'server speech-to-text' : (SR ? 'browser speech' : 'unavailable')) + (L.listening ? ' (on)' : '')
            + ' · input: ' + (L.mic.id ? L.mic.label + (effMode() === 'browser' ? ' (meter only)' : '') : 'system default');
        updateMicNote();
        const cp = L.session && L.session.checkpoints.find(c => c.kind !== 'event');
        $('st-checkpoint').textContent = (cp ? fmtTime(cp.ts) : 'none yet') + (L.lastAnalyzeAt && (!cp || L.lastAnalyzeAt - cp.ts > 1000) ? ' · checked ' + fmtTime(L.lastAnalyzeAt) : '');
        $('repo-select').classList.toggle('ls-need', !L.repo);
        const rc = $('repo-chip-text'); if (rc) rc.textContent = L.repo ? repoLabel() : 'Choose';
        updateGroupValues(); updateAttnStrip(); applyUiState();
    }
    const CONN_CHIP = { slow: ['signal-low', 'Slow connection'], unstable: ['activity', 'Unstable connection'], offline: ['wifi-off', 'No connection'] };      // icon + text: never colour alone
    const connLevel = () => connQuality(L.net, Date.now(), navigator.onLine !== false);
    function renderConn() {
        const e = $('st-conn'); if (!e) return;
        const c = connSummary(L.net, Date.now());
        e.textContent = L.connText + (c.total ? ' · ' + connLevel() + ' (' + (c.medianMs ? Math.round(c.medianMs) + ' ms median, ' : '') + c.fails + '/' + c.total + ' failed)' : '');
    }
    function updateConn() { renderConn(); updateWarnings(); }
    function setConn(text) { L.connText = text; renderConn(); updateWarnings(); }

    /* ---- state-driven layout: ONE attribute on <body> (data-state) decides what is visible; CSS does the rest (see listen.css) */
    const BLOCKING = ['mic-denied', 'mic-lost', 'insecure-origin', 'no-speech-api', 'sr-stuck', 'sr-network', 'runner-unconfigured'];
    const MIC_PROBLEMS = ['mic-denied', 'mic-lost', 'insecure-origin', 'no-speech-api', 'sr-stuck', 'sr-network'];
    const itemCount = () => (L.session ? ['questions', 'responses', 'actions', 'alerts'].reduce((n, k) => n + (L.session[k] || []).length, 0) : 0);
    const uiNow = () => uiState({ repo: L.choosing ? '' : L.repo, listening: L.listening, paused: L.att.paused, itemCount: itemCount(), blockingError: BLOCKING.some(id => !!L.banners[id]) });
    function announce(text) { const e = $('sr-status'); if (!e) return; e.textContent = ''; setTimeout(() => { e.textContent = text; }, 60); }
    function updatePill() {
        const pill = $('status-pill'), txt = $('status-text'); if (!pill || !txt) return;
        const st = document.body.dataset.state, secs = Math.max(0, Math.floor((Date.now() - analyzeStart) / 1000));
        let mode = L.listening ? 'listening' : (st === 'paused' ? 'paused' : (st === 'error' ? 'error' : 'off')), label = { listening: 'LISTENING', paused: 'PAUSED', error: 'OFF', off: 'OFF' }[mode];
        if (L.inFlight) { mode = 'analyzing'; label = 'ANALYZING\u2026 ' + secs + 's'; }
        else if (L.finishing) { mode = 'analyzing'; label = 'FINISHING\u2026'; }
        pill.dataset.mode = mode; txt.textContent = label;
    }
    function applyUiState() {
        try {
            const st = uiNow(), d = document.body.dataset, n = itemCount();
            d.state = st; d.offtopic = L.ot.offTopic ? '1' : '0'; d.reading = (S && S.cur) ? '1' : '0'; d.analyzing = L.inFlight ? '1' : '0'; d.items = n ? '1' : '0'; d.choosing = L.choosing ? '1' : '0';
            updatePill(); updateWarnings();
        } catch (e) { warn('ui-state', e); }
    }
    /* warning-level problems surface as chips next to the status pill (offline, hourly cap, mic not available); off-topic is the static #offtopic-chip */
    let warnSig = '';
    function updateWarnings() {
        const host = $('warn-chips'); if (!host) return;
        const list = [], b = callBudget(L.calls, Date.now(), L.attn.maxCallsPerHour);
        if (navigator.onLine === false) list.push(['offline', 'wifi-off', 'Offline']);
        else { const q = connLevel(); if (CONN_CHIP[q]) list.push(['conn', CONN_CHIP[q][0], CONN_CHIP[q][1]]); }
        const waiting = L.qFails > 0 || L.q.length > 2 ? L.q.length : 0;
        if (waiting) list.push(['queue', 'upload', waiting + ' speech clip' + (waiting === 1 ? '' : 's') + ' waiting']);
        if (L.offBuf && L.offFull) list.push(['offbuf', 'mic', 'Offline buffer full']);
        if (Date.now() - L.backlogFullAt < 60000) list.push(['backlog', 'triangle-alert', 'Audio backlog full \u2014 oldest speech dropped']);
        if (b.state === 'warn') list.push(['calls', 'gauge', 'Analyses ' + b.count + '/' + b.max]);
        else if (b.state === 'reached') list.push(['calls-max', 'gauge', 'Analysis limit reached']);
        if (MIC_PROBLEMS.some(id => !!L.banners[id])) list.push(['mic', 'mic-off', 'Microphone not available']);
        const sig = list.map(x => x[0] + ':' + x[2]).join('|');
        if (sig !== warnSig) {
            warnSig = sig;
            host.querySelectorAll('.ls-dyn').forEach(e => e.remove());
            const anchor = $('offtopic-chip');
            list.forEach(([, ico, text]) => { const c = el('span', 'ls-chip ls-chip-warn ls-dyn'); c.appendChild(icon(ico)); c.appendChild(el('span', '', text)); host.insertBefore(c, anchor); });
            icons();
        }
        document.body.dataset.warn = (list.length || L.ot.offTopic) ? '1' : '0';
    }
    function updateGroupValues() {
        const set = (id, t) => { const e = $(id); if (e) e.textContent = t; };
        set('gv-answer', L.repo ? repoLabel() : 'Not chosen'); set('gv-engine', runnerLabel()); set('gv-web', L.web === 'on' ? 'On' : (L.web === 'off' ? 'Off' : 'Auto'));
        set('gv-mic', micLabel()); set('gv-sound', soundOn() ? 'On' : 'Off'); set('gv-tts', $('tts-toggle') && $('tts-toggle').checked ? 'On' : 'Off');
        set('gv-theme', document.documentElement.classList.contains('dark') ? 'Dark' : 'Light');
    }

    /* ---- audible cues (Web Audio tones; no files, no network). A distinct pattern per kind so it is recognisable without looking:
       q = two rising notes, r = one soft note, a = two equal notes, x / error banner = three urgent falling notes, on = rising sweep, off = falling sweep.
       Toggle "Sounds" (crag.listen.sound, default ON). Short tones are not transcribed as speech; use headphones in a meeting room. */
    const CUES = { q: [[660, .12], [880, .16]], r: [[740, .18]], a: [[520, .1], [520, .1]], x: [[988, .14], [784, .14], [622, .2]],
                   on: [[440, .1], [660, .1], [880, .14]], off: [[880, .1], [660, .1], [440, .16]] };
    let audioCtx = null, lastCue = 0;
    function soundOn() { const t = $('sound-toggle'); return !t || t.checked; }
    function cue(kind) {
        try {
            const pattern = CUES[kind]; const now = Date.now();
            if (!pattern || !soundOn() || now - lastCue < 350) return;
            lastCue = now;
            const AC = root.AudioContext || root.webkitAudioContext; if (!AC) return;
            audioCtx = audioCtx || new AC();
            if (audioCtx.state === 'suspended') audioCtx.resume();
            let t = audioCtx.currentTime + 0.02;
            pattern.forEach(([freq, dur]) => {
                const o = audioCtx.createOscillator(), g = audioCtx.createGain();
                o.type = kind === 'x' ? 'square' : 'sine'; o.frequency.value = freq;
                g.gain.setValueAtTime(0.0001, t); g.gain.exponentialRampToValueAtTime(kind === 'x' ? 0.18 : 0.25, t + 0.015); g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
                o.connect(g).connect(audioCtx.destination); o.start(t); o.stop(t + dur + 0.02); t += dur + 0.05;
            });
        } catch (e) { warn('cue', e); }
    }

    /* ---- toasts + banners */
    function toast(kind, text, ms) {
        if (kind === 'q' || kind === 'r' || kind === 'x') cue(kind);
        const host = $(kind === 'x' ? 'toasts-alert' : 'toasts');
        const small = !!(root.matchMedia && root.matchMedia('(max-width: 639px)').matches);      // phones: one compact toast at a time (the newest); older ones live on in their sections
        if (small) ['toasts', 'toasts-alert'].forEach(id => { const h = $(id); while (h.firstChild) h.removeChild(h.firstChild); });
        const t = el('div', 'ls-toast ls-' + kind); renderInlineInto(t, text, MD);
        host.appendChild(t);
        while (host.children.length > 4) host.removeChild(host.firstChild);
        const dismiss = () => { try { t.remove(); } catch (_) { /* gone */ } };
        t.addEventListener('click', dismiss);
        let x0 = null; t.addEventListener('touchstart', e => { x0 = e.touches[0].clientX; }, { passive: true });
        t.addEventListener('touchend', e => { if (x0 !== null && Math.abs(e.changedTouches[0].clientX - x0) > 40) dismiss(); x0 = null; }, { passive: true });
        setTimeout(dismiss, small ? (kind === 'x' ? 8000 : Math.min(ms || 4000, 4000)) : (ms || 6000));
    }

    const BANNER_ACTIONS = {
        retry: ['Retry now', () => { L.retryAt = 0; clearBanner('server-unreachable'); analyze('retry'); }],
        retry_mic: ['Try the microphone again', () => { clearBanner('mic-denied'); clearBanner('mic-lost'); start(); }],
        restart_listening: ['Restart listening', () => { clearBanner('sr-stuck'); clearBanner('sr-network'); clearBanner('tab-hidden'); L.quickFails = 0; start(); }],
        use_server_mode: ['Use server speech', () => { if (L.cfg && L.cfg.enabled) { L.cfg.mode = 'server'; L.sttDown = false; clearBanner('no-speech-api'); clearBanner('sr-stuck'); clearBanner('sr-network'); start(); } else toast('a', 'Server speech-to-text is not configured (STT_PROVIDER). Use Chrome or Edge.'); }],
        default_runner: ['Switch to default runner', () => { setRunner(''); ['runner', 'runner-unconfigured', 'quota', 'auth'].forEach(clearBanner); analyze('retry'); }],
        change_runner: ['Change AI engine', () => openFieldInSettings('engine', 'runner-select')],
        focus_repo: ['Choose repository', () => { if (L.listening) openFieldInSettings('answer', 'repo-select'); else openChooser(); }],
        pick_mic: ['Choose microphone', () => openFieldInSettings('mic', 'mic-select')],
        copy_https: ['Copy https address', () => { const u = 'https://' + location.host + location.pathname; try { navigator.clipboard.writeText(u).then(() => toast('c', 'Copied ' + u), () => toast('a', u)); } catch (_) { toast('a', u); } }],
        reload_lists: ['Reload', () => { clearBanner('lists-failed'); loadLists(); }],
        resume_listening: ['Resume listening', () => { ['stalled', 'tab-hidden', 'sr-stuck', 'sr-network'].forEach(clearBanner); L.quickFails = 0; stop(true).then(() => start()); }],
        raise_limit: ['Raise limit', () => openAttention('maxCallsPerHour')],
        analyze_now: ['Analyze now', () => analyze('manual')],
    };

    function clearBanner(id) { const b = L.banners[id]; if (b) { try { b.remove(); } catch (_) { /* gone */ } delete L.banners[id]; applyUiState(); } }
    function showBanner(spec) {
        const isNew = !L.banners[spec.id];
        clearBanner(spec.id);
        if (isNew && spec.level !== 'info') cue('x');
        const box = el('div', 'ls-banner' + (spec.level === 'warn' ? ' ls-warn' : spec.level === 'info' ? ' ls-info' : ''));
        box.setAttribute('role', spec.level === 'info' ? 'status' : 'alert');
        const head = el('div', 'ls-banner-head'); head.appendChild(icon(spec.level === 'info' ? 'info' : 'triangle-alert')); head.appendChild(el('span', 'ls-banner-title', spec.title));
        box.appendChild(head);
        box.appendChild(el('p', 'ls-banner-msg', spec.message));
        const acts = el('div', 'ls-banner-actions');
        (spec.actions || []).forEach((a, i) => { const d = BANNER_ACTIONS[a]; if (d) acts.appendChild(btn(d[0], d[1], 'ls-btn' + (i === 0 ? ' ls-btn-primary' : ''))); });
        acts.appendChild(btn('Dismiss', () => clearBanner(spec.id), 'ls-btn ls-btn-quiet'));
        box.appendChild(acts);
        $('banners').appendChild(box);
        L.banners[spec.id] = box;
        icons(); applyUiState();
        // keep it viewable later: log once per minute per kind into the Alerts panel
        const now = Date.now(), last = (showBanner.logged = showBanner.logged || {})[spec.id] || 0;
        if (spec.level !== 'info' && now - last > 60000 && L.session) {
            showBanner.logged[spec.id] = now;
            L.session.alerts.unshift({ id: uid(now), ts: now, text: spec.title + ': ' + spec.message, kind: 'issue', key: 'issue-' + spec.id + '-' + now });
            if (L.session.alerts.length > ITEM_CAP) L.session.alerts.length = ITEM_CAP;
            renderPanel('alerts', [L.session.alerts[0].id]); saveSoon();
        }
    }
    const banner = (status, body) => showBanner(errorToBanner(status, body));

    /* ---- rendering */
    const PANEL = {
        questions: { cls: 'q', ico: 'help-circle', label: 'QUESTION' }, responses: { cls: 'r', ico: 'message-square-reply', label: 'RESPONSE' },
        actions: { cls: 'a', ico: 'clipboard-list', label: 'ACTION' }, alerts: { cls: 'x', ico: 'triangle-alert', label: 'ALERT' }, checkpoints: { cls: 'c', ico: 'flag', label: 'CHECKPOINT' },
    };
    function cardText(kind, it) {
        if (kind === 'responses') return it.topic + '\n' + it.answer;
        return it.text;
    }
    const cardLabel = (kind, it) => (kind === 'alerts' && it.kind === 'issue' ? 'ISSUE' : (kind === 'checkpoints' && it.kind === 'event' ? 'EVENT' : PANEL[kind].label));
    function renderPanel(kind, newIds) {
        const list = $('list-' + kind), items = (L.session && L.session[kind]) || [], P = PANEL[kind], fresh = new Set(newIds || []);
        $('cnt-' + kind).textContent = String(items.length);
        list.textContent = '';
        const sec = $('p-' + kind);
        if (sec && kind !== 'checkpoints') {      // empty sections stay out of sight and animate in when the first item arrives
            const was = sec.hidden; sec.hidden = !items.length;
            if (was && items.length && fresh.size) { sec.classList.add('ls-enter'); setTimeout(() => sec.classList.remove('ls-enter'), 900); }
            applyUiState();
        }
        if (!items.length) { list.appendChild(el('p', 'ls-empty', 'Nothing yet.')); return; }
        items.forEach(it => {
            const label = cardLabel(kind, it);
            const card = el('div', 'ls-card ls-' + P.cls + (fresh.has(it.id) ? ' ls-pop' : '') + (it.done ? ' ls-done' : ''));
            const head = el('div', 'ls-card-head');
            head.appendChild(icon(P.ico)); head.appendChild(el('span', '', label));
            if (kind === 'responses' && it.mode) head.appendChild(modeChip(it.mode));
            head.appendChild(el('span', 'ls-card-time', fmtTime(it.ts)));
            card.appendChild(head);
            if (kind === 'responses') { const tp = el('div', 'ls-card-body'); tp.style.fontWeight = '700'; renderInlineInto(tp, it.topic, MD); card.appendChild(tp); card.appendChild(mdBox('ls-card-body', it.answer)); }
            else card.appendChild(mdBox('ls-card-body', it.text));
            if (kind === 'questions' && it.why) card.appendChild(mdBox('ls-card-why', 'Why: ' + it.why));
            if (kind === 'actions' && it.owner) card.appendChild(el('div', 'ls-card-why', 'Owner: ' + it.owner));
            const row = el('div', 'ls-card-btns');
            row.appendChild(btn('Copy', () => copyText(cardText(kind, it))));
            if (kind === 'actions') row.appendChild(btn(it.done ? 'Mark not done' : 'Mark done', () => { it.done = !it.done; renderPanel('actions'); saveSoon(); }));
            if (root.speechSynthesis) {
                const key = kind + ':' + it.id, on = !!S.cur && S.cur.key === key, rb = btn(on ? 'Stop reading' : 'Read aloud', () => readCard(kind, it));
                rb.dataset.speakKey = key; row.appendChild(rb); if (on) card.classList.add('ls-speaking');
            }
            card.appendChild(row);
            list.appendChild(card);
        });
        icons();
    }
    function renderTranscript() {
        const box = $('transcript'), lines = (L.session && L.session.transcript) || [];
        $('cnt-transcript').textContent = String(lines.length);
        const tw = $('p-transcript'); if (tw) tw.hidden = !lines.length;
        const cap = $('live-caption');
        if (cap) {
            const last = lines.slice(-2).map(t => t.text).join(' ');
            cap.textContent = ''; cap.classList.toggle('ls-cap-empty', !last && !L.interim);
            if (last) cap.appendChild(document.createTextNode(last));
            if (L.interim) cap.appendChild(el('span', 'ls-interim', (last ? ' ' : '') + L.interim));
            if (!last && !L.interim) cap.textContent = 'Waiting for speech\u2026';
        }
        const stick = box.scrollTop + box.clientHeight >= box.scrollHeight - 30;
        box.textContent = '';
        lines.slice(-60).forEach(t => { const p = el('p'); p.appendChild(el('span', 'ls-ts', fmtTime(t.ts))); p.appendChild(document.createTextNode(t.text)); if (t.tag) p.appendChild(el('span', 'ls-tag', '(' + t.tag + ')')); box.appendChild(p); });
        if (L.interim) { const p = el('p', 'ls-interim', L.interim); box.appendChild(p); }
        if (stick) box.scrollTop = box.scrollHeight;
    }
    function renderAll() {
        Object.keys(PANEL).forEach(k => renderPanel(k)); renderTranscript(); updateStrip(); renderHistory();
        const ti = $('topic-input'); if (ti) ti.value = (L.session && L.session.topic) || '';
        syncTopicUI();
    }
    function syncTopicUI() { const w = $('topic-wrap'), ti = $('topic-input'); if (w && ti) w.dataset.open = (ti.value || w.dataset.open === '1') ? '1' : '0'; }
    const modeChip = m => el('span', 'ls-mode', m === 'lean' ? 'quick' : 'thorough');
    function renderHistory() {
        const rounds = $('history-rounds'), prev = $('history-sessions');
        rounds.textContent = ''; prev.textContent = '';
        ((L.session && L.session.rounds) || []).forEach(r => {
            const c = el('div', 'ls-card ls-c');
            const h = el('div', 'ls-card-head'); h.appendChild(icon('flag')); h.appendChild(el('span', '', r.ok ? 'ROUND' : 'ROUND (unparsed)')); if (r.mode) h.appendChild(modeChip(r.mode)); h.appendChild(el('span', 'ls-card-time', fmtTime(r.ts)));
            c.appendChild(h);
            c.appendChild(el('div', 'ls-card-why', r.counts.questions + ' questions, ' + r.counts.responses + ' responses, ' + r.counts.actions + ' actions, ' + r.counts.alerts + ' alerts'));
            if (r.summary) c.appendChild(mdBox('ls-card-body', r.summary));
            rounds.appendChild(c);
        });
        if (!rounds.children.length) rounds.appendChild(el('p', 'ls-empty', 'No analysis rounds yet.'));
        loadSessions().filter(s => !L.session || s.id !== L.session.id).forEach(s => {
            const c = el('div', 'ls-card ls-c');
            const h = el('div', 'ls-card-head'); h.appendChild(icon('history')); h.appendChild(el('span', '', new Date(s.startedAt).toLocaleString())); c.appendChild(h);
            c.appendChild(el('div', 'ls-card-body', (s.repoLabel || s.repo || 'no repo') + ' | ' + s.questions.length + ' questions, ' + s.responses.length + ' responses, ' + s.actions.length + ' actions'));
            if (s.summary) c.appendChild(mdBox('ls-card-why', s.summary.slice(0, 200)));
            const row = el('div', 'ls-card-btns');
            row.appendChild(btn('Open', () => { if (L.listening) return toast('a', 'Stop listening before opening an older session.'); L.session = s; renderAll(); toast('c', 'Opened session from ' + new Date(s.startedAt).toLocaleString()); }));
            row.appendChild(btn('Export .md', () => download(s)));
            c.appendChild(row); prev.appendChild(c);
        });
        if (!prev.children.length) prev.appendChild(el('p', 'ls-empty', 'No previous sessions.'));
        icons();
    }
    function download(s) {
        const blob = new Blob([sessionToMarkdown(s)], { type: 'text/markdown' }), a = document.createElement('a');
        a.href = URL.createObjectURL(blob); a.download = 'listen-' + s.id + '.md'; document.body.appendChild(a); a.click();
        setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 500);
    }
    function copyText(t) {
        const done = () => toast('c', 'Copied', 1500);
        try { navigator.clipboard.writeText(t).then(done, () => toast('a', 'Copy failed: clipboard is blocked.')); } catch (_) { toast('a', 'Copy failed: clipboard is blocked.'); }
    }
    /* ---- read aloud: a queue of items spoken as short sentence chunks (alerts first) with a sticky "Now reading" bar (Stop / Pause / Skip; Esc stops).
       Short utterances avoid Chrome cutting long ones off after ~15 s and let Stop act at once; S.token turns the callbacks of cancelled utterances into no-ops. */
    const synth = root.speechSynthesis || null;
    const S = { queue: [], cur: null, idx: 0, paused: false, token: 0, tailUntil: 0, last: '', voice: voiceSettings(LS.get('listen.voice', null)) };
    const isReading = () => !!S.cur;
    const speakingNow = () => !!S.cur || Date.now() < S.tailUntil;       // + 800 ms: the end of our own voice must not be transcribed as the user
    const selfEcho = t => speakingNow() && isEcho(t, S.last);
    function speechItem(kind, it) {
        const P = PANEL[kind] || PANEL.checkpoints, plain = String((kind === 'responses' ? it.topic : it.text) || '');
        return { key: kind + ':' + it.id, kind, cls: P.cls, ico: P.ico, label: cardLabel(kind, it), title: plain.length > 70 ? plain.slice(0, 69) + '…' : plain,
                 text: capSpeech(toSpeakable(kind === 'responses' ? it.answer : it.text, { kind, topic: it.topic, owner: it.owner })) };
    }
    function showReading() {
        const bar = $('reading-bar'), c = S.cur;
        bar.className = 'ls-reading' + (c ? ' ls-' + c.cls : ' hidden');
        document.body.classList.toggle('ls-is-reading', !!c); document.body.dataset.reading = c ? '1' : '0';
        if (c) {
            const ik = $('rd-icon'); if (ik.dataset.ico !== c.ico) { ik.dataset.ico = c.ico; ik.textContent = ''; ik.appendChild(icon(c.ico)); icons(); }
            $('rd-label').textContent = c.label; $('rd-title').textContent = c.title;
            $('rd-progress').textContent = 'chunk ' + Math.min(S.idx + 1, c.chunks.length) + '/' + c.chunks.length + (S.paused ? ' (paused)' : '');
            $('rd-queue').textContent = S.queue.length ? '+' + S.queue.length + ' queued' : '';
            $('rd-pause-label').textContent = S.paused ? 'Resume' : 'Pause';
        }
        document.querySelectorAll('button[data-speak-key]').forEach(b => {
            const on = !!c && c.key === b.dataset.speakKey, card = b.closest('.ls-card');
            b.textContent = on ? 'Stop reading' : 'Read aloud'; if (card) card.classList.toggle('ls-speaking', on);
        });
    }
    function haltSpeech() { S.token++; S.cur = null; S.paused = false; try { synth.cancel(); synth.resume(); } catch (e) { warn('tts', e); } }     // resume: Chrome stays paused after cancel
    function nextSpeech() {
        const it = S.queue.shift();
        if (!it) { S.cur = null; S.paused = false; S.tailUntil = Date.now() + 800; showReading(); return; }
        it.chunks = splitForSpeech(it.text); S.cur = it; S.idx = 0; S.paused = false; S.last = it.text;
        speakChunk();
    }
    function speakChunk() {
        const c = S.cur; if (!c) return;
        if (S.idx >= c.chunks.length) { nextSpeech(); return; }
        const tok = ++S.token, u = new SpeechSynthesisUtterance(c.chunks[S.idx]), v = pickVoice(synth.getVoices(), S.voice.name);
        if (v) { u.voice = v; u.lang = v.lang; }
        u.rate = S.voice.rate;
        const done = () => { if (tok !== S.token) return; S.idx++; S.tailUntil = Date.now() + 800; speakChunk(); };
        u.onend = safe('tts-end', done);
        u.onerror = safe('tts-error', e => { if (tok !== S.token || (e && (e.error === 'canceled' || e.error === 'interrupted'))) return; warn('tts', e && e.error); done(); });
        showReading();
        try { synth.speak(u); } catch (e) { warn('tts', e); stopReading(); }
    }
    function enqueueRead(item) {
        if (!item.text || (S.cur && S.cur.text === item.text)) return;
        enqueueSpeech(S.queue, item);
        if (S.cur) showReading(); else nextSpeech();
    }
    function readNow(item) { if (!item.text) return; haltSpeech(); S.queue.unshift(item); nextSpeech(); }     // a manual read interrupts; the queue continues after it
    function readCard(kind, it) { if (S.cur && S.cur.key === kind + ':' + it.id) stopReading(); else readNow(speechItem(kind, it)); }
    function stopReading() { if (!S.cur && !S.queue.length) return; S.queue.length = 0; haltSpeech(); S.tailUntil = Date.now() + 800; showReading(); }
    function skipReading() { if (!S.cur) return; haltSpeech(); nextSpeech(); }
    /** Pause keeps the place via speechSynthesis.pause(); Android Chrome does not pause reliably, so there it stops and Resume restarts the current chunk */
    function pauseReading() {
        if (!S.cur) return;
        const android = /android/i.test((navigator && navigator.userAgent) || '');
        if (!S.paused) { S.paused = true; if (android) { S.token++; synth.cancel(); } else synth.pause(); }
        else { S.paused = false; if (android) speakChunk(); else synth.resume(); }
        showReading();
    }
    function autoSpeak(kind, it) { try { if ($('tts-toggle').checked && synth) enqueueRead(speechItem(kind, it)); } catch (e) { warn('tts', e); } }
    function initReading() {
        [['rd-stop', stopReading], ['rd-pause', pauseReading], ['rd-skip', skipReading]].forEach(([id, fn]) => $(id).addEventListener('click', safe(id, () => { touch(true); fn(); })));
        if (!synth) { $('voice-settings').classList.add('hidden'); return; }
        const sel = $('voice-select'), rate = $('voice-rate'), save = () => LS.set('listen.voice', { name: S.voice.name, rate: S.voice.rate });
        const fill = () => {
            const voices = synth.getVoices() || [], add = (v, t) => sel.appendChild(Object.assign(el('option', '', t), { value: v }));
            sel.textContent = ''; add('', 'Automatic (English: India, UK, US)');
            voices.forEach(v => add(v.name, v.name + ' (' + v.lang + ')' + (v.localService ? '' : ', online')));
            if (S.voice.name && !voices.some(v => v.name === S.voice.name)) add(S.voice.name, S.voice.name + ' (not available now)');
            sel.value = S.voice.name;
        };
        fill(); if (synth.addEventListener) synth.addEventListener('voiceschanged', safe('voices', fill)); else synth.onvoiceschanged = safe('voices', fill);     // voices load asynchronously
        rate.value = String(S.voice.rate); $('voice-rate-text').textContent = S.voice.rate.toFixed(1) + 'x';
        sel.addEventListener('change', safe('voice', () => { touch(true); S.voice.name = sel.value; save(); }));
        rate.addEventListener('input', safe('voice-rate', () => { touch(true); S.voice = voiceSettings({ name: S.voice.name, rate: rate.value }); $('voice-rate-text').textContent = S.voice.rate.toFixed(1) + 'x'; }));
        rate.addEventListener('change', safe('voice-rate-save', save));
        $('voice-test').addEventListener('click', safe('voice-test', () => { touch(true); readNow({ key: 'test', kind: 'test', cls: 'c', ico: 'volume-2', label: 'VOICE TEST', title: 'Sample sentence', text: 'This is how new questions and alerts will sound.' }); }));
    }

    /* ---- live state UI */
    let timerId = null;
    function setListeningUI(on) {
        const paused = !on && L.att.paused;
        const b = $('toggle-btn'); b.setAttribute('aria-pressed', on ? 'true' : 'false');
        $('toggle-label').textContent = on ? 'Stop listening' : (paused ? 'Resume listening' : 'Start listening');
        const old = b.querySelector('i,svg'); if (old) old.replaceWith(icon(on ? 'square' : 'mic', 'ls-ico-xl'));
        document.title = on ? '● Listening — Listen Mode' : (paused ? '⏸ Paused — Listen Mode' : 'Listen Mode');
        cue(on ? 'on' : 'off');
        $('live-mode').textContent = L.mode === 'server' ? 'server speech-to-text' : 'browser speech';
        if (timerId) { clearInterval(timerId); timerId = null; }
        if (on) {
            timerId = setInterval(() => { const s = Math.floor((Date.now() - L.startedAt) / 1000); $('live-timer').textContent = pad(Math.floor(s / 60)) + ':' + pad(s % 60); updateAnalyzing(); }, 1000);
            $('live-timer').textContent = '00:00';
        } else setLevel(0);
        announce(on ? 'Listening started' : (paused ? 'Paused' : 'Listening stopped'));
        updateStrip(); icons();
    }
    function setLevel(r) {
        L.level = Math.min(1, r * 8);
        const f = $('meter-fill'); if (f) f.style.width = Math.round(L.level * 100) + '%';
        const lv = $('live-banner'); if (lv) lv.style.setProperty('--lvl', L.level.toFixed(2));
        const m = $('meter'); if (m) m.setAttribute('aria-valuenow', String(Math.round(L.level * 100)));
    }
    let analyzeStart = 0;
    function updateAnalyzing() {
        const on = L.inFlight || L.finishing, s = Math.floor((Date.now() - analyzeStart) / 1000);
        ['analyzing', 'analyzing-off'].forEach(id => { $(id).classList.toggle('hidden', !on || (id === 'analyzing') === !L.listening); });
        const t = L.finishing && !L.inFlight ? 'Finishing… catching your last words' : 'Analyzing… ' + s + 's' + (L.reconnecting ? ' · reconnecting…' : '');
        $('analyzing-text').textContent = t; $('analyzing-off-text').textContent = t;
        applyUiState();
    }

    /* ---- microphone: level meter + server-mode capture */
    async function openMic() {
        const stream = await getMicStream();
        L.stream = stream;
        stream.getAudioTracks().forEach(t => t.addEventListener('ended', () => { if (L.listening && L.stream === stream) onMicLost(); }));
        const AC = root.AudioContext || root.webkitAudioContext;
        L.ctx = new AC();
        if (L.ctx.state === 'suspended') await L.ctx.resume();
        L.node = L.ctx.createMediaStreamSource(L.stream);
    }
    /* ---- microphone picker */
    const effMode = () => ((L.cfg && L.cfg.enabled && L.cfg.mode === 'server') ? 'server' : 'browser');
    const micLabel = () => (L.mic.id ? L.mic.label : 'System default');
    const BROWSER_MIC_BASE = "Browser speech always uses the browser's default mic; the level meter uses your pick.";
    function browserMicText() { return BROWSER_MIC_BASE + (L.cfg && L.cfg.enabled ? ' Use server speech to transcribe from this mic.' : " To change it, use the browser's site settings (address bar mic icon)."); }
    function updateMicNote() {
        const n = $('mic-note'); if (!n) return;
        const show = effMode() === 'browser' && !!L.mic.id;
        n.classList.toggle('hidden', !show);
        n.textContent = show ? 'Browser speech uses the default mic; the meter uses this one.' : '';
        n.title = show ? browserMicText() : '';
    }
    function micBrowserBanner() {
        if (effMode() !== 'browser' || !L.mic.id || L.micBrowserNoted) return;
        L.micBrowserNoted = true;
        showBanner({ id: 'mic-browser-mode', level: 'info', title: 'Browser speech mode', message: browserMicText(), actions: (L.cfg && L.cfg.enabled) ? ['use_server_mode'] : [] });
    }
    function showMicMissing(label) {
        showBanner({ id: 'mic-missing', level: 'warn', title: 'Microphone not found', message: "Saved microphone '" + (label || 'unknown') + "' not found — using system default", actions: ['pick_mic'] });
    }
    function saveMic() { LS.set('listen.mic', { id: L.mic.id, label: L.mic.label }); }
    function renderMicSelect() {
        const sel = $('mic-select'); if (!sel) return;
        while (sel.firstChild) sel.removeChild(sel.firstChild);
        const add = (value, text, disabled) => { const o = document.createElement('option'); o.value = value; o.textContent = text; if (disabled) { o.disabled = true; o.title = 'Allow microphone access (press Start) to choose this one'; } sel.appendChild(o); };
        add('', 'System default');
        L.mics.forEach(m => add(m.id, m.label, !m.id));
        if (L.mic.id && !L.mics.some(m => m.id === L.mic.id)) add(L.mic.id, L.mic.label);   // saved, not confirmed yet (labels/ids appear after permission)
        sel.value = L.mic.id || '';
        updateStrip();
    }
    function restoreMic() {
        L.micRestored = true;
        const r = resolveMic(LS.get('listen.mic', null), L.mics);
        if (r.status === 'matched-id' || r.status === 'matched-label') { L.mic = { id: r.id, label: r.label }; if (r.status === 'matched-label') saveMic(); }
        else if (r.status === 'missing') { L.mic = { id: '', label: '' }; showMicMissing(r.label); }
        else L.mic = { id: '', label: '' };
    }
    async function refreshMics() {
        try {
            if (!(navigator.mediaDevices && navigator.mediaDevices.enumerateDevices)) return;
            L.mics = listMics(await navigator.mediaDevices.enumerateDevices());
            if (!L.micRestored && (L.micPerm || L.mics.some(m => m.id))) restoreMic();
            else if (L.micPerm && L.mic.id) { const m = L.mics.find(x => x.id === L.mic.id); if (m && m.label !== L.mic.label) { L.mic.label = m.label; saveMic(); } }   // real labels are known now
            renderMicSelect();
        } catch (e) { warn('mics', e); }
    }
    /** getUserMedia with the chosen mic. A stale/missing exact id falls back to the default once (after trying a label match), with a banner. */
    async function getMicStream() {
        const gum = id => navigator.mediaDevices.getUserMedia({ audio: micConstraints(id) });
        const wanted = L.mic.id;
        let stream;
        try { stream = await gum(wanted); }
        catch (e) {
            if (!wanted || !e || (e.name !== 'OverconstrainedError' && e.name !== 'NotFoundError')) throw e;
            stream = await gum('');                                  // permission is granted now: labels can be read
            L.micPerm = true; await refreshMics();
            const r = resolveMic(L.mic, L.mics);
            let matched = null;
            if (r.id && r.id !== wanted) { try { matched = await gum(r.id); } catch (_) { matched = null; } }
            if (matched) { try { stream.getTracks().forEach(t => t.stop()); } catch (_) { /* closed */ } stream = matched; L.mic = { id: r.id, label: r.label }; saveMic(); }
            else { const lost = L.mic.label; L.mic = { id: '', label: '' }; showMicMissing(lost); }   // saved preference stays, so re-plugging works next time
        }
        L.micPerm = true;
        refreshMics();                                               // labels are readable now
        return stream;
    }
    /** the active input vanished (track ended / device removed): alert, then try the system default after ~2 s */
    function onMicLost(detail) {
        if (!L.listening || L.lostBusy) return;
        L.lostBusy = true;
        try { if (L.mode === 'server' && L.flushSegment) L.flushSegment(); } catch (_) { /* nothing buffered */ }
        const spec = errorToBanner('mic-lost', { detail: detail || '' });
        spec.title = 'Microphone disconnected'; spec.actions = ['pick_mic', 'retry_mic'];
        showBanner(spec);
        stop(true);
        setTimeout(async () => {
            L.lostBusy = false;
            try {
                if (L.listening) return;
                await refreshMics();
                if (!L.mics.length) return;
                L.mic = { id: '', label: '' }; renderMicSelect();
                await start();
                if (L.listening) toast('c', 'Microphone lost — switched to the system default.');
            } catch (e) { warn('mic-recover', e); }
        }, 2000);
    }
    /** change the input while listening: flush the partial segment, rebuild the stream/audio graph, keep session and panels */
    function switchMic() {
        L.micOp = L.micOp.then(async () => {
            if (!L.listening) return;
            try { if (L.mode === 'server' && L.flushSegment) L.flushSegment(); } catch (_) { /* nothing buffered */ }
            L.flushSegment = null;
            closeMic();
            try { await openMic(); }
            catch (e) {
                closeMic();
                if (L.mode === 'server') { banner(e && (e.name === 'NotAllowedError' || e.name === 'SecurityError') ? 'mic-denied' : 'mic-lost', { detail: e && e.message }); stop(true); return; }
                toast('a', 'The level meter could not use that microphone.'); updateStrip(); return;
            }
            if (!L.listening) { closeMic(); return; }
            if (L.mode === 'server') startServerCapture(); else if (L.ctx) startMeterOnly();
            toast('c', 'Microphone switched to ' + micLabel()); updateStrip();
        }).catch(e => warn('switchMic', e));
    }
    function onMicChange() {
        const sel = $('mic-select'), v = sel.value, m = L.mics.find(x => x.id === v);
        L.mic = v ? { id: v, label: m ? m.label : (sel.options[sel.selectedIndex].textContent || '') } : { id: '', label: '' };
        L.micRestored = true; saveMic(); clearBanner('mic-missing');
        if (!L.mic.id) clearBanner('mic-browser-mode');
        updateStrip(); micBrowserBanner();
        if (L.listening) switchMic();
    }
    function initMic() {
        const saved = LS.get('listen.mic', null);
        if (saved && typeof saved.id === 'string' && saved.id) L.mic = { id: saved.id, label: String(saved.label || '') };   // tentative until devices are enumerated
        renderMicSelect();
        $('mic-select').addEventListener('change', safe('mic', onMicChange));
        const md = navigator.mediaDevices;
        if (md && md.addEventListener) md.addEventListener('devicechange', safe('devicechange', async () => {
            try {
                await refreshMics();
                if (L.listening && L.stream) {
                    const tr = L.stream.getAudioTracks()[0], id = tr && tr.getSettings ? (tr.getSettings().deviceId || '') : '';
                    if (id && PSEUDO_MIC_IDS.indexOf(id) === -1 && L.mics.some(m => m.id) && !L.mics.some(m => m.id === id)) onMicLost('The active input is no longer available.');
                }
            } catch (e) { warn('devicechange', e); }
        }));
        refreshMics();
    }
    function closeMic() {
        try { if (L.proc) { L.proc.onaudioprocess = null; L.proc.disconnect(); } } catch (_) { /* closed */ }
        try { if (L.node) L.node.disconnect(); } catch (_) { /* closed */ }
        try { if (L.stream) L.stream.getTracks().forEach(t => t.stop()); } catch (_) { /* closed */ }
        try { if (L.ctx) L.ctx.close(); } catch (_) { /* closed */ }
        if (L.meterTimer) clearInterval(L.meterTimer);
        L.proc = L.node = L.stream = L.ctx = L.meterTimer = null;
    }
    function startMeterOnly() {
        const an = L.ctx.createAnalyser(); an.fftSize = 1024; L.node.connect(an);
        const buf = new Float32Array(an.fftSize);
        L.meterTimer = setInterval(() => { try { an.getFloatTimeDomainData(buf); if (L.ctx && L.ctx.state === 'running') L.att.lastAlive = Date.now(); setLevel(rms(buf)); } catch (_) { /* closed */ } }, 100);
    }

    /* server mode: simple RMS VAD, a segment ends after pause_ms of silence or ~15 s */
    function startServerCapture(origin) {
        const sr = L.ctx.sampleRate, pauseMs = Math.max(600, Number(L.cfg.pause_ms) || 2500), maxMs = 15000, MIN_SAMPLES = sr * 0.4;
        const proc = L.ctx.createScriptProcessor(4096, 1, 1);
        L.proc = proc;
        let floor = 0, calN = 0, calSum = 0, loud = 0, seg = null, segStart = 0, lastVoice = 0, preroll = [], segSelf = false;
        const t0 = Date.now();
        const flush = () => {
            if (!seg) return;
            const chunks = seg, self = segSelf; seg = null; segSelf = false;
            if (self) return;                  // captured while our own voice was reading aloud
            let n = 0; chunks.forEach(c => { n += c.length; });
            if (n < MIN_SAMPLES) return;
            const pcm = new Float32Array(n); let k = 0; chunks.forEach(c => { pcm.set(c, k); k += c.length; });
            const wav = encodeWav(pcm, sr, 16000);
            if (origin === 'offline') {          // the offline buffer holds at most 2 minutes of audio
                const ms = segSeconds(wav.length) * 1000;
                if (L.offBufMs + ms > OFFLINE_BUFFER_MAX_MS) { L.offFull = true; updateWarnings(); return; }
                L.offBufMs += ms;
            }
            queueSegment(wav, segStart, origin);
        };
        proc.onaudioprocess = e => {
            try {
                if (!L.listening) return;
                const data = e.inputBuffer.getChannelData(0), copy = new Float32Array(data), r = rms(copy), now = Date.now();
                setLevel(r); L.att.lastAlive = now;
                if (now - t0 < 600) { calSum += r; calN++; return; }
                if (!floor) floor = Math.min(0.02, Math.max(0.002, calN ? calSum / calN : 0.004));
                const thr = Math.max(0.012, floor * 2.8);
                if (r > thr) { loud++; lastVoice = now; if (!seg && loud >= 2) { seg = preroll.slice(); segStart = now; } }
                else { loud = 0; if (r > thr * 0.7 && seg) lastVoice = now; else if (!seg) floor = floor * 0.95 + r * 0.05; }
                if (seg) {
                    seg.push(copy); if (speakingNow()) segSelf = true;
                    if (now - lastVoice >= pauseMs || now - segStart >= maxMs) flush();
                } else { preroll.push(copy); if (preroll.length > 3) preroll.shift(); }
            } catch (err) { warn('vad', err); }
        };
        L.node.connect(proc); proc.connect(L.ctx.destination);
        L.flushSegment = flush;
    }
    /* ---- network layer: every listen request is a connection-quality sample ({ts, ms, ok}); a transcribe's ms is null (STT time is not network time) */
    const nap = (ms, key) => new Promise(resolve => { const t = setTimeout(fin, ms); function fin() { clearTimeout(t); if (L.wake[key] === fin) delete L.wake[key]; resolve(); } L.wake[key] = fin; });     // wakeAll() ends a wait early (back online)
    const wakeAll = () => Object.keys(L.wake).forEach(k => { try { L.wake[k](); } catch (_) { /* gone */ } });
    function netSample(ms, ok) {
        const now = Date.now(); L.net.push({ ts: now, ms, ok: !!ok });
        const cut = now - 2 * CONN_WINDOW_MS; while (L.net.length > 200 || (L.net.length && L.net[0].ts < cut)) L.net.shift();
        updateConn();
    }
    /** fetch with a timeout (it covers reading the JSON body) -> {status, body}; throws on a network error / timeout. A 5xx, or a 200 that is not JSON (captive portal), counts as failed. */
    async function netFetch(url, opts, timeoutMs, kind) {
        const ac = new AbortController(), t0 = Date.now(), timer = setTimeout(() => ac.abort(), timeoutMs);
        try {
            const res = await fetch(url, Object.assign({}, opts, { signal: ac.signal }));
            let body = null; try { body = await res.json(); } catch (_) { /* not JSON */ }
            netSample(kind === 'transcribe' ? null : Date.now() - t0, res.status < 500 && !(res.ok && body === null));
            return { status: res.status, body };
        } catch (e) { netSample(Date.now() - t0, false); throw e; }
        finally { clearTimeout(timer); }
    }

    /* ---- speech clips (server mode): a persistent queue (IndexedDB crag-listen / segments, memory only when IndexedDB is unavailable) that keeps capture order */
    const TRANSCRIBE_TIMEOUT_MS = 30000;
    let segSeq = 0;
    const SegDB = (() => {
        let dbp = null;
        const open = () => dbp || (dbp = new Promise((resolve, reject) => {
            try {
                const rq = root.indexedDB.open('crag-listen', 1);
                rq.onupgradeneeded = () => { rq.result.createObjectStore('segments', { keyPath: 'id', autoIncrement: true }); };
                rq.onsuccess = () => resolve(rq.result); rq.onerror = () => reject(rq.error); rq.onblocked = () => reject(new Error('IndexedDB blocked'));
            } catch (e) { reject(e); }
        }));
        const run = (mode, fn) => open().then(db => new Promise((resolve, reject) => {
            const tx = db.transaction('segments', mode), rq = fn(tx.objectStore('segments'));
            tx.oncomplete = () => resolve(rq && rq.result); tx.onerror = tx.onabort = () => reject(tx.error || new Error('IndexedDB transaction failed'));
        }));
        return { getAll: () => run('readonly', s => s.getAll()), add: rec => run('readwrite', s => s.add(rec)), del: id => run('readwrite', s => s.delete(id)) };
    })();
    function qAdd(seg) {
        L.q = queueInsert(L.q, seg);
        const tr = queueTrim(L.q, SEG_MAX_COUNT, SEG_MAX_BYTES);
        L.q = tr.queue;
        tr.dropped.forEach(d => { d.done = true; if (d.id != null) SegDB.del(d.id).catch(() => { /* memory only */ }); });
        if (tr.dropped.length) L.backlogFullAt = Date.now();
        if (!seg.done) SegDB.add({ seq: seg.seq, ts: seg.ts, origin: seg.origin, size: seg.size, blob: seg.blob }).then(id => { if (seg.done) SegDB.del(id).catch(() => { /* gone */ }); else seg.id = id; }).catch(e => warn('idb', e));
        updateWarnings();
    }
    function qRemove(seg) {
        const i = L.q.indexOf(seg); if (i !== -1) L.q.splice(i, 1);
        seg.done = true; if (seg.id != null) SegDB.del(seg.id).catch(e => warn('idb', e));
        updateWarnings();
    }
    async function qLoad() {
        try {
            ((await SegDB.getAll()) || []).forEach(r => { if (r && r.blob) { L.q = queueInsert(L.q, r); segSeq = Math.max(segSeq, r.seq || 0); } else if (r && r.id != null) SegDB.del(r.id).catch(() => { /* gone */ }); });
            const tr = queueTrim(L.q, SEG_MAX_COUNT, SEG_MAX_BYTES); L.q = tr.queue; tr.dropped.forEach(d => { d.done = true; SegDB.del(d.id).catch(() => { /* gone */ }); });
        } catch (e) { warn('idb', e); }
        updateWarnings(); if (L.q.length) drainQueue();
    }
    /** a captured speech clip (wav bytes) always goes through the queue: it is saved first, sent in order, retried with backoff, and never dropped on a network problem */
    function queueSegment(wav, ts, origin) {
        qAdd({ seq: ++segSeq, ts, origin: origin || 'live', size: wav.length, blob: new Blob([wav], { type: 'audio/wav' }), tries: 0 });
        drainQueue();
    }
    /** one upload attempt -> {out: 'ok' | 'retry' | 'unavailable' | 'skip', status, data} */
    async function transcribe(seg) {
        const fd = new FormData();
        fd.append('audio', seg.blob, 'speech.wav'); fd.append('runner', L.runner); fd.append('lang', 'auto');
        let r = null;
        try { r = await netFetch('/api/v1/voice/transcribe', { method: 'POST', body: fd }, TRANSCRIBE_TIMEOUT_MS, 'transcribe'); } catch (e) { warn('transcribe', e); }
        const status = r ? r.status : 0, data = r ? r.body : null;
        return { out: transcribeOutcome(status, data), status, data };
    }
    async function drainQueue() {
        if (L.qBusy) return;
        L.qBusy = true;
        try {
            while (L.q.length) {
                const seg = L.q[0], r = await transcribe(seg);
                if (r.out === 'retry') {                      // not the server's answer about speech-to-text: keep the clip, try again later, in order
                    seg.tries++; L.qFails++; if (r.status) seg.srvFails = (seg.srvFails || 0) + 1;
                    if (seg.srvFails >= 12) { qRemove(seg); toast('a', 'A speech segment was skipped: the server kept failing on it.'); continue; }
                    updateWarnings();
                    await nap(backoffMs(L.qFails - 1, 2000, 30000), 'q');
                    continue;
                }
                L.qFails = 0; qRemove(seg);
                if (r.out === 'ok') { const d = r.data; if (d.text || d.transcript) addFinal(d.text || d.transcript, { ts: seg.ts, tag: segmentTag(seg, Date.now()) }); }
                else if (r.out === 'skip') toast('a', r.status === 413 ? 'A speech segment was too long for the server and was skipped.' : 'A speech segment was rejected (HTTP ' + r.status + ') and skipped.');
                else { sttUnavailable(r); break; }
            }
        } catch (e) { warn('drain', e); }
        finally { L.qBusy = false; updateWarnings(); }
    }
    /** the server answered that speech-to-text cannot be used: continue with the browser's recognition (clips that were waiting cannot be transcribed) */
    function sttUnavailable(r) {
        const dropped = L.q.splice(0); dropped.forEach(d => { d.done = true; if (d.id != null) SegDB.del(d.id).catch(() => { /* gone */ }); });
        L.sttDown = true;
        if (!L.listening || L.mode !== 'server') { if (dropped.length) toast('a', dropped.length + ' speech clip' + (dropped.length === 1 ? '' : 's') + ' could not be transcribed: server speech-to-text is unavailable.'); return; }
        L.cfg.mode = 'browser';
        if (SR) { banner('fallback-browser', { detail: ((r.data && r.data.errors) || [])[0] || (r.status ? 'HTTP ' + r.status : 'no answer') }); stop(true).then(() => start()); }
        else { banner('no-speech-api'); stop(true); }
    }

    /* ---- browser mode, network gone: record locally (same segmenter as server mode) into the same queue; the queue transcribes the clips when the connection is back */
    const sttServerAvailable = () => !!(L.cfg && L.cfg.enabled && Array.isArray(L.cfg.providers) && L.cfg.providers.length) && !L.sttDown;
    /** true when the outage is being buffered (the caller does nothing else); false: no server speech-to-text, or not in browser mode */
    function beginNetDown() {
        if (!L.listening || L.mode !== 'browser') return false;
        if (L.netDown) return true;
        if (!sttServerAvailable()) return false;
        L.flaps = Date.now() - L.netUpAt < 20000 ? Math.min(L.flaps + 1, 3) : 0;      // the browser speech service keeps failing while our server is reachable: probe less often
        L.netDown = true; stopRecognition();
        startOfflineBuffer().catch(e => warn('offline-buffer', e));
        startNetProbe(2000);
        return true;
    }
    async function startOfflineBuffer() {
        if (L.offBuf) return;
        L.offBuf = true; L.offBufMs = 0; L.offFull = false;
        try {
            if (!(L.stream && L.ctx && L.node)) { await openMic(); L.offOpened = true; }
            if (!L.offBuf || !L.listening) { stopOfflineBuffer(); return; }       // the network came back (or listening stopped) while the microphone opened
            startServerCapture('offline');
            banner('offline-buffer');
        } catch (e) {
            warn('offline-buffer', e); stopOfflineBuffer();
            toast('a', "Offline: speech can't be recorded locally (" + ((e && e.message) || 'no microphone') + ').');
        }
    }
    function stopOfflineBuffer() {
        if (!L.offBuf) return;
        L.offBuf = false; L.offFull = false;
        try { if (L.flushSegment) L.flushSegment(); } catch (_) { /* nothing buffered */ }
        L.flushSegment = null;
        if (L.offOpened) { L.offOpened = false; closeMic(); }
        else { try { if (L.proc) { L.proc.onaudioprocess = null; L.proc.disconnect(); } } catch (_) { /* closed */ } L.proc = null; }
        clearBanner('offline-buffer'); updateWarnings();
    }
    function startNetProbe(delay) {
        clearTimeout(L.probe);
        L.probe = setTimeout(async () => {
            L.probe = null;
            if (!L.netDown) return;
            let ok = false;
            if (navigator.onLine !== false) { try { const r = await netFetch('/api/v1/listen/ping', { cache: 'no-store' }, 6000, 'ping'); ok = r.status === 200 && !!(r.body && r.body.ok); } catch (_) { /* still down */ } }
            if (ok) netBackUp(); else startNetProbe(Math.min(30000, 4000 * Math.pow(2, L.flaps)));
        }, delay);
    }
    function netBackUp() {
        if (!L.netDown) return;
        L.netDown = false; L.netUpAt = Date.now(); clearTimeout(L.probe); L.probe = null;
        stopOfflineBuffer(); ['offline-no-stt', 'sr-network'].forEach(clearBanner);
        if (L.listening && L.mode === 'browser') { L.quickFails = 0; if (!L.recog) startRecognition(); }
        drainQueue();
    }

    /* browser mode: SpeechRecognition with auto-restart + backoff */
    function startRecognition() {
        if (!SR) return banner('no-speech-api');
        const rec = new SR();
        rec.continuous = true; rec.interimResults = true; rec.lang = navigator.language || 'en-US';
        L.recog = rec; L.recogStart = Date.now();
        rec.onaudiostart = safe('onaudiostart', () => { L.att.lastAlive = Date.now(); });
        rec.onresult = safe('onresult', e => {
            L.att.lastAlive = Date.now();
            let interim = '';
            for (let i = e.resultIndex; i < e.results.length; i++) {
                const r = e.results[i], t = (r[0] && r[0].transcript || '').trim(), self = !!t && selfEcho(t);      // our own read-aloud voice is not the meeting
                if (r.isFinal) { if (t && !self) addFinal(t); } else if (!self) interim += t + ' ';
            }
            L.interim = interim.trim(); renderTranscript();
        });
        rec.onerror = safe('onerror', e => {
            const err = e && e.error;
            if (err === 'not-allowed' || err === 'service-not-allowed') { banner('mic-denied'); stop(true); }
            else if (err === 'audio-capture') { banner('mic-lost'); stop(true); }
            else if (err === 'network') { if (!beginNetDown()) { banner('sr-network'); L.quickFails = 99; } }      // with server speech-to-text the outage is recorded locally instead
        });
        rec.onend = safe('onend', () => {
            if (L.recog !== rec) return;
            L.interim = ''; renderTranscript();
            if (!L.listening || L.netDown) return;
            L.quickFails = (Date.now() - L.recogStart < 3000) ? L.quickFails + 1 : 0;
            if (L.quickFails >= 5) { banner(L.quickFails === 99 ? 'sr-network' : 'sr-stuck'); stop(true); return; }
            setTimeout(() => { try { if (L.listening && L.recog === rec && navigator.onLine !== false) startRecognition(); } catch (e2) { warn('restart', e2); } }, Math.min(3000, 250 * Math.pow(2, L.quickFails)));
        });
        try { rec.start(); } catch (e) { warn('rec.start', e); }
    }
    function stopRecognition() { const r = L.recog; L.recog = null; try { if (r) { r.onend = null; r.onerror = null; r.onresult = null; r.abort(); } } catch (_) { /* stopped */ } }
    /** Manual Stop in browser mode: ask the recogniser to FINISH (stop(), not abort(), which discards the last words) and collect the final
        results for up to `ms`. If none arrive, the words still shown as in-progress are kept as the final line, so a short message is never lost. */
    function finishRecognition(ms) {
        return new Promise(resolve => {
            const r = L.recog, tail = (L.interim || '').trim();
            L.recog = null;
            if (!r) { if (tail) addFinal(tail); resolve(); return; }
            let got = false, done = false;
            const end = () => {
                if (done) return; done = true;
                try { r.onresult = null; r.onend = null; r.onerror = null; r.abort(); } catch (_) { /* stopped */ }
                if (!got && tail && !selfEcho(tail)) addFinal(tail);
                L.interim = ''; renderTranscript(); resolve();
            };
            r.onresult = safe('onresult-final', e => {
                for (let i = e.resultIndex; i < e.results.length; i++) {
                    const x = e.results[i], t = (x[0] && x[0].transcript || '').trim();
                    if (x.isFinal && t && !selfEcho(t)) { addFinal(t); got = true; }
                }
            });
            r.onend = end; r.onerror = end;
            try { r.stop(); } catch (_) { end(); return; }
            setTimeout(end, ms);
        });
    }
    /** Manual Stop in server mode: wait (up to `ms`) for the last clip(s) to come back from speech-to-text. */
    function waitForClips(ms) {
        const until = Date.now() + ms;
        return new Promise(resolve => { (function tick() { if ((!L.q.length && !L.qBusy) || Date.now() > until) return resolve(); setTimeout(tick, 150); })(); });
    }

    /* ---- start / stop */
    async function start() {
        if (L.listening) return;
        if (!L.repo || L.choosing) { openChooser(); return; }
        L.stopFlush = false; clearTimeout(L.stopFlushT);
        if (L.runner && !(L.runners.find(r => r.name === L.runner) || {}).configured) { banner('runner-unconfigured', { detail: 'The chosen runner is not configured.' }); return; }
        if (!L.session) startSession();
        if (root.isSecureContext === false) { banner('insecure-origin', { detail: location.origin }); return; }
        L.mode = (L.cfg && L.cfg.enabled && L.cfg.mode === 'server') ? 'server' : 'browser';
        if (L.mode === 'browser' && !SR) { banner('no-speech-api'); return; }
        try {
            if (!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia)) throw Object.assign(new Error('no mediaDevices'), { name: 'NotFoundError' });
            await openMic();
        } catch (e) {
            if (L.mode === 'server') { banner(e && (e.name === 'NotAllowedError' || e.name === 'SecurityError') ? 'mic-denied' : 'mic-lost', { detail: e && e.message }); closeMic(); return; }
            // browser mode: the stream is only for the level meter; the recognizer asks for the microphone itself
            if (e && e.name === 'NotAllowedError') { banner('mic-denied'); closeMic(); return; }
            closeMic();
        }
        L.listening = true; L.startedAt = Date.now(); L.quickFails = 0; L.att.lastAlive = Date.now(); L.netDown = false; L.offBuf = false;
        onResumed();
        micBrowserBanner();
        ['mic-denied', 'mic-lost', 'sr-stuck', 'sr-network', 'no-speech-api', 'no-repo', 'tab-hidden'].forEach(clearBanner);
        if (L.mode === 'server') startServerCapture(); else { if (L.ctx) startMeterOnly(); startRecognition(); }
        setListeningUI(true); setConn(navigator.onLine === false ? 'offline' : 'online');
        if (navigator.onLine === false) banner('offline');
    }
    async function stop(interrupted) {
        if (!L.listening && !L.recog && !L.stream) return;
        if (!interrupted) stopReading();
        const wasServer = L.mode === 'server', wasOffBuf = L.offBuf;
        if ((wasServer || L.offBuf) && !interrupted && L.flushSegment) { try { L.flushSegment(); } catch (_) { /* nothing buffered */ } }
        L.listening = false; if (!interrupted) L.att.listenMs = 0;
        if (interrupted) { stopRecognition(); L.interim = ''; renderTranscript(); }
        else { L.finishing = true; L.stopFlush = true; updateAnalyzing(); }       // immediate feedback: "Finishing…" until the last words are in
        const finishing = interrupted ? null : finishRecognition(1500);
        closeMic();
        L.netDown = false; L.offBuf = false; L.offFull = false; L.offOpened = false; clearTimeout(L.probe); L.probe = null; clearBanner('offline-buffer');
        setListeningUI(false);
        if (interrupted) return;
        try { await finishing; if (wasServer || wasOffBuf) await waitForClips(15000); } catch (e) { warn('finish', e); }
        L.finishing = false; updateAnalyzing();
        if (L.pending.trim()) analyze('stop', 'manual');      // the last words are not lost; Stop is a deliberate action (thorough under Auto)
        else if (!L.q.length && !L.inFlight) toast('c', "Didn't catch anything to analyze.", 3000);
    }
    const toggle = () => (L.listening ? stop(false) : start());

    /* ---- transcript + checkpointing */
    /** opts: {ts (capture time of a queued clip), tag ('delayed' | 'recovered')}; the line goes in at its capture time, the text to analyze in arrival order */
    function addFinal(text, opts) {
        const o = opts || {}, item = { ts: o.ts || Date.now(), text };
        if (o.tag) item.tag = o.tag;
        insertByTime(L.session.transcript, item); if (L.session.transcript.length > TRANSCRIPT_CAP) L.session.transcript.splice(0, L.session.transcript.length - TRANSCRIPT_CAP);
        L.pending += text + '\n';
        if (isQuestionLike(text)) L.questionPending = true;
        renderTranscript(); saveSoon(); maybeAnalyze();
    }
    function maybeAnalyze() {
        try {
            if (!L.pending.trim() || L.att.paused) return;
            if (!L.listening) {      // text that lands after a manual Stop (slow speech-to-text, queued clips): analyse it now, once things settle
                if (L.stopFlush && !L.finishing) { clearTimeout(L.stopFlushT); L.stopFlushT = setTimeout(() => analyze('stop', 'manual'), 800); }
                return;
            }
            const off = L.ot.offTopic;      // off-topic chatter: slower checkpoints, and a heard question no longer triggers one at once
            const reason = shouldAnalyze({ newChars: L.pending.length, lastAnalyzeAt: L.lastAnalyzeAt, questionPending: L.questionPending && !off, gapMs: off ? L.attn.offTopicGapMs : 0 }, Date.now());
            if (reason === 'interval' && isLowContent(L.pending)) return;     // only fillers / a few words: wait for more (Analyze now and typed questions bypass this)
            if (reason) analyze(reason);
        } catch (e) { warn('maybeAnalyze', e); }
    }
    /* ---- analysis as a background job: create it (idempotent per client_job_id, so a retried create never makes a second model call), then poll.
       A network error or timeout while polling never fails the analysis; only the overall deadline (runner timeout + 90 s) does. */
    const JOB_CREATE_TIMEOUT_MS = 15000, JOB_POLL_TIMEOUT_MS = 10000, JOB_GRACE_MS = 90000;
    const newClientJobId = () => 'j' + Date.now().toString(36) + Math.random().toString(36).slice(2, 10) + (++seq).toString(36);
    const runnerTimeoutMs = () => ((L.runners.find(r => r.name === (L.runner || L.defaultRunner)) || {}).timeout_s || 120) * 1000;
    function setReconnecting(on) { if (L.reconnecting !== on) { L.reconnecting = on; updateAnalyzing(); } }
    /** -> {kind: 'done', body} | {kind: 'error', status, body} (the job failed, or the create was rejected) | {kind: 'gone'} (expired / server restarted) | {kind: 'deadline'} */
    async function driveJob(job, deadline, resumed) {
        for (let attempt = 0; !job.job_id; attempt++) {
            let r = null;
            try { r = await netFetch('/api/v1/listen/jobs', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(Object.assign({ client_job_id: job.client_job_id }, job.req)) }, JOB_CREATE_TIMEOUT_MS, 'job'); } catch (_) { /* network: retried below */ }
            if (r && r.body && r.body.job_id && [200, 202, 409].indexOf(r.status) !== -1) { job.job_id = r.body.job_id; setReconnecting(false); flushSave(); break; }      // 409: this session already has a running job: attach to it
            if (r && r.status >= 400 && r.status < 500 && [408, 409, 429].indexOf(r.status) === -1) return { kind: 'error', status: r.status, body: r.body };
            setReconnecting(true);
            if (Date.now() >= deadline) return { kind: 'deadline' };
            await nap(backoffMs(attempt, 1000, 10000), 'job');
        }
        let idx = 0, fails = 0, first = !!resumed;
        for (;;) {
            if (!first) await nap(pollDelayMs(idx, fails), 'job');
            first = false;
            let r = null;
            try { r = await netFetch('/api/v1/listen/jobs/' + encodeURIComponent(job.job_id), { cache: 'no-store' }, JOB_POLL_TIMEOUT_MS, 'job'); } catch (_) { /* keep polling */ }
            if (r && r.status === 404) return { kind: 'gone' };
            const b = r && r.status === 200 ? r.body : null;
            if (b && b.status === 'done' && b.analysis) return { kind: 'done', body: b };
            if (b && b.status === 'error') { const e = b.error || {}; return { kind: 'error', status: e.status || 500, body: e }; }
            if (b && b.status === 'running') { fails = 0; setReconnecting(false); } else { fails++; setReconnecting(true); }
            idx++;
            if (Date.now() >= deadline) return { kind: 'deadline' };
        }
    }
    async function runJob(job, resumed) {
        const sent = job.sent, wasQuestion = job.wasQuestion, deadline = Math.max(job.startedAt + runnerTimeoutMs() + JOB_GRACE_MS, resumed ? Date.now() + 30000 : 0);
        let ok = false, again = false;
        const failed = status => { L.fails++; L.retryAt = Date.now() + ((status >= 500 || status === 499) ? Math.min(60000, 5000 * Math.pow(2, L.fails - 1)) : 30000); };     // 4xx needs the user: do not hammer the server
        try {
            const out = await driveJob(job, deadline, resumed);
            if (out.kind === 'done') {
                const body = out.body;
                ok = true; L.fails = 0; L.retryAt = 0; L.lastAnalyzeAt = Date.now(); L.overlap = sent.slice(-OVERLAP_CHARS);
                ['server-unreachable', 'timeout', 'unavailable', 'server-error', 'offline', 'quota', 'auth', 'runner', 'cancelled'].forEach(clearBanner);
                L.lastMode = body.token_mode === 'lean' || body.token_mode === 'normal' ? body.token_mode : L.lastMode;
                applyAnalysis(body.analysis, body.token_mode, { deliberate: !!job.deliberate || !!wasQuestion });
                setConn('online');
            } else if (out.kind === 'gone') { again = true; setConn('error'); }       // result expired or the server restarted: ask again with the same text
            else if (out.kind === 'deadline') { showBanner(errorToBanner(504, { detail: 'No answer within ' + Math.round((deadline - job.startedAt) / 1000) + ' s.' })); setConn('error'); failed(504); }
            else { const spec = errorToBanner(out.status, out.body); showBanner(spec); setConn('error: ' + spec.title); failed(out.status); }
        } catch (e) {
            warn('job', e); showBanner(errorToBanner(0)); setConn('error'); failed(0);
        } finally {
            L.job = null; L.inFlight = false; L.reconnecting = false; updateAnalyzing();
        }
        if (!ok) { L.pending = sent + L.pending; if (wasQuestion) L.questionPending = true; }     // nothing is lost: it goes with the next attempt
        if (L.queued) { const as = L.queuedAs; L.queued = false; L.queuedAs = null; if (ok || as) setTimeout(() => (as ? analyze(as[0], as[1]) : analyze('queued')), 0); }
        if (again) setTimeout(() => analyze('retry'), 0);
        flushSave(); updateStrip();      // at once: a reload right now must not find the finished job still stored
    }
    async function analyze(reason, via) {
        if (!L.repo) { banner('no-repo'); return; }
        if (L.att.paused && reason !== 'manual') return;
        if (L.inFlight) { L.queued = true; if (reason === 'stop' || reason === 'manual') L.queuedAs = [reason, via]; return; }      // a deliberate request keeps its priority when it runs next
        if (!L.pending.trim()) { if (reason === 'manual') toast('c', 'Nothing new to analyze yet.', 2500); return; }
        if (reason !== 'manual' && reason !== 'stop' && checkBudget().state === 'reached') return;      // hourly limit: only "Analyze now" and Stop still work
        if (reason !== 'manual' && reason !== 'retry' && reason !== 'stop' && Date.now() < L.retryAt) return;
        if (navigator.onLine === false) { banner('offline'); return; }
        const sent = L.pending, wasQuestion = L.questionPending;
        L.pending = ''; L.questionPending = false; L.inFlight = true; analyzeStart = Date.now(); setConn('analyzing'); updateAnalyzing(); recordCall();
        const openQ = L.session.questions.slice(0, 10).map(q => q.text);
        const job = { job_id: '', client_job_id: newClientJobId(), sent, wasQuestion, startedAt: analyzeStart, deliberate: reason === 'stop' || reason === 'manual' || via === 'typed',
            req: { repo_id: L.repo, session_id: L.session.id, transcript: (L.overlap ? L.overlap + '\n' : '') + sent, checkpoint: L.session.summary, open_questions: openQ, topic: (L.session.topic || '').trim().slice(0, 200), web: L.web, runner: L.runner, token_mode: tokenModeFor(depthNow(), via || reason, runnerRemote()) } };
        L.job = job; flushSave();           // saved at once: after a reload / tab kill the job is picked up again
        await runJob(job, false);
    }
    function applyAnalysis(analysis, mode, opts) {
        const o = opts || {}, ts = updateTopicState(L.ot, analysis, L.attn);
        if (o.deliberate) ts.muted = false;     // something the user asked for on purpose (Stop, Analyze now, a typed or spoken question) is never hidden as chatter
        L.ot = ts;      // off-topic chatter keeps the checkpoint and alerts only: no question / response / action cards, toasts or sounds
        const added = mergeAnalysis(L.session, ts.muted ? Object.assign({}, analysis, { questions: [], responses: [], actions: [] }) : analysis, Date.now(), mode);
        if (added.checkpoint) renderPanel('checkpoints', [added.checkpoint.id]); else renderPanel('checkpoints');
        ['questions', 'responses', 'actions', 'alerts'].forEach(k => renderPanel(k, added[k].map(x => x.id)));
        const nNew = added.questions.length + added.responses.length + added.actions.length + added.alerts.length;
        if (nNew) announce(nNew + ' new ' + (nNew === 1 ? 'item' : 'items') + (added.alerts.length ? ', including an alert' : ''));
        added.questions.forEach(q => { toast('q', 'Question to ask: ' + q.text); autoSpeak('questions', q); });
        added.alerts.forEach(a => { toast('x', 'Alert: ' + a.text, 10000); autoSpeak('alerts', a); });
        if (added.responses.length) toast('r', 'Response ready: ' + added.responses[0].topic);
        if (added.actions.length && !added.questions.length && !added.alerts.length && !added.responses.length) cue('a');
        if (!nNew) {      // never end silently: say what the analysis did
            const sum = String((analysis && analysis.summary) || '').trim();
            if (ts.muted) toast('a', 'Analyzed: off-topic chatter, no cards added.', 4000);
            else toast('c', sum ? 'Analyzed, nothing new to add. Summary: ' + (sum.length > 160 ? sum.slice(0, 157) + '…' : sum) : 'Analyzed, nothing new to add.', o.deliberate ? 9000 : 4500);
        }
        $('p-questions').open = $('p-questions').open || added.questions.length > 0;
        if (ts.changed === 'entered') toast('a', 'Off-topic chatter: analysis slowed to every ' + Math.round(L.attn.offTopicGapMs / 60000 * 10) / 10 + ' min.');
        else if (ts.changed === 'exited') toast('c', 'Back on topic');
        setOffTopicUI(); updateStrip(); renderHistory();
    }

    /* ---- attention guard: presence, "Are you still there?", PAUSED, hourly budget (the rules are the pure helpers above) */
    const fmtHM = ts => { const d = new Date(ts); return pad(d.getHours()) + ':' + pad(d.getMinutes()); };
    const minLabel = v => (v ? v + ' min' : 'off');
    const ATTN_FIELDS = [
        { key: 'idleOnTopicMin', label: 'Ask if idle (on topic)', opts: [5, 10, 15, 30, 0], fmt: minLabel },
        { key: 'idleOffTopicMin', label: 'Ask if idle (off-topic)', opts: [2, 5, 10, 0], fmt: minLabel },
        { key: 'hiddenMin', label: 'Ask if tab hidden', opts: [1, 2, 5, 0], fmt: minLabel },
        { key: 'sessionLimitMin', label: 'Ask every (session limit)', opts: [30, 60, 90, 120, 0], fmt: minLabel },
        { key: 'offTopicSensitivity', label: 'Off-topic sensitivity', opts: ['low', 'med', 'high'], fmt: v => v },
        { key: 'maxCallsPerHour', label: 'Max analyses per hour', opts: [30, 60, 120, 0], fmt: v => (v ? String(v) : 'off') },
    ];
    function touch(force) { const now = Date.now(); if (force || now - L.att.lastTouch >= 1000) { L.att.lastTouch = now; L.att.lastInteraction = now; } }
    function resetAttention() { const now = Date.now(); Object.assign(L.att, { lastInteraction: now, lastTouch: now, listenMs: 0, lastTick: now, hiddenSince: document.hidden ? now : 0 }); }
    function logEvent(text) {
        const now = Date.now(), it = { id: uid(now), ts: now, text, kind: 'event' };
        L.session.checkpoints.unshift(it);
        if (L.session.checkpoints.length > ITEM_CAP) L.session.checkpoints.length = ITEM_CAP;
        renderPanel('checkpoints', [it.id]); saveSoon();
        return it;
    }
    const trackLive = () => { try { const t = L.stream ? L.stream.getAudioTracks() : []; return t.length ? t.every(x => x.readyState === 'live' && !x.muted) : undefined; } catch (_) { return undefined; } };
    function setOffTopicUI() { const c = $('offtopic-chip'); if (c) c.classList.toggle('hidden', !L.ot.offTopic); applyUiState(); }
    function updateAttnStrip() {
        const now = Date.now(), b = callBudget(L.calls, now, L.attn.maxCallsPerHour);
        $('st-attn').textContent = attentionLabel({ listening: L.listening, paused: L.att.paused, lastInteraction: L.att.lastInteraction, hiddenSince: L.att.hiddenSince }, now);
        $('st-calls').textContent = b.count + (b.max ? '/' + b.max : ' (no limit)');
        updateWarnings();
    }
    function recordCall() { const now = Date.now(); L.calls = L.calls.filter(t => now - t < HOUR_MS); L.calls.push(now); LS.set('listen.calls', L.calls); checkBudget(); }
    /** banner on entering 80 % / 100 % of the hourly budget, cleared when it drops again (also run every second so the window can recover) */
    function checkBudget() {
        const b = callBudget(L.calls, Date.now(), L.attn.maxCallsPerHour);
        if (b.state !== L.att.budget) {
            L.att.budget = b.state; clearBanner('calls-warn'); clearBanner('calls-limit');
            if (b.state === 'warn') banner('calls-warn', { detail: b.count + ' of ' + b.max });
            else if (b.state === 'reached') banner('calls-limit', { detail: b.count + ' of ' + b.max });
        }
        return b;
    }
    function attentionText(d) {
        const m = d.minutes;
        return ({ idle: 'No activity on this page for ' + m + ' minutes.', 'idle-offtopic': 'Only off-topic chatter, and no activity on this page for ' + m + ' minutes.',
                  hidden: 'This tab has been in the background for ' + m + ' minutes with no activity.', 'session-limit': 'Listening has run for ' + m + ' minutes since you last confirmed.' })[d.reason] || 'Checking that someone is still here.';
    }
    function showAttention(d) {
        const a = L.att; if (a.overlay) return;
        a.overlay = { reason: d.reason, prev: document.activeElement };
        a.overlayUntil = Date.now() + Math.max(5, L.attn.confirmSec) * 1000;
        $('att-reason').textContent = attentionText(d); $('att-sr').textContent = '';
        $('att-overlay').classList.remove('hidden'); updateAttentionCountdown(); icons();
        $('att-confirm').focus();
        cue('x');
        try {
            if (document.hidden && root.Notification && root.Notification.permission === 'granted') {
                const n = new root.Notification('Are you still there?', { body: attentionText(d) + ' Listening pauses soon without an answer.', tag: 'listen-attention', requireInteraction: true });
                n.onclick = () => { try { root.focus(); n.close(); } catch (_) { /* gone */ } };
                a.notif = n;
            }
        } catch (e) { warn('notify', e); }
    }
    function closeAttention() {
        const a = L.att, prev = a.overlay && a.overlay.prev;
        a.overlay = null; $('att-overlay').classList.add('hidden');
        try { if (a.notif) { a.notif.close(); a.notif = null; } } catch (_) { /* gone */ }
        try { if (prev && prev.focus && document.contains(prev)) prev.focus(); } catch (_) { /* gone */ }
    }
    function updateAttentionCountdown() {
        const left = Math.max(0, Math.ceil((L.att.overlayUntil - Date.now()) / 1000));
        $('att-count').textContent = 'Pausing in ' + left + ' s without an answer';
        if ([45, 30, 15, 10, 5].indexOf(left) !== -1) $('att-sr').textContent = 'Listening pauses in ' + left + ' seconds.';
        return left;
    }
    function confirmPresence() {
        if (!L.att.overlay) return;
        closeAttention(); resetAttention(); logEvent('Confirmed presence'); toast('c', 'Thanks, still listening.', 2500); updateAttnStrip();
    }
    /** really stops recognition, the mic and analysis (the session is kept); Resume (start()) continues it. why: 'no response' | 'paused by you' */
    function pauseListening(why) {
        const a = L.att; closeAttention();
        if (!L.listening) return;
        stopReading();
        const now = Date.now();
        a.paused = true; a.pause = { from: now, why, entry: logEvent('Paused ' + fmtHM(now) + '– … (' + why + ')') };
        $('hero-paused-text').textContent = why === 'no response' ? 'PAUSED — no response' : 'PAUSED';
        stop(true);
    }
    function onResumed() {
        const a = L.att, p = a.pause; if (!a.paused) return;
        a.paused = false; a.pause = null; resetAttention();
        if (p) { p.entry.text = 'Paused ' + fmtHM(p.from) + '–' + fmtHM(Date.now()) + ' (' + p.why + ')'; renderPanel('checkpoints'); saveSoon(); }
    }
    function attentionKey(e) {
        if (e.key === 'Tab') { e.preventDefault(); const b = [$('att-confirm'), $('att-pause')], i = b.indexOf(document.activeElement); b[(i + (e.shiftKey ? -1 : 1) + b.length) % b.length].focus(); return; }
        if (['Shift', 'Control', 'Alt', 'Meta', 'CapsLock'].indexOf(e.key) !== -1) return;
        if (document.activeElement === $('att-pause') && (e.key === 'Enter' || e.key === ' ')) return;     // the native click pauses
        e.preventDefault(); confirmPresence();
    }
    function attentionTick() {
        const a = L.att, now = Date.now();
        if (L.listening) a.listenMs += Math.max(0, now - a.lastTick);
        a.lastTick = now;
        if (a.overlay) {
            if (!L.listening) closeAttention();
            else if (updateAttentionCountdown() <= 0) pauseListening('no response');
        } else {
            const d = attentionDue({ listening: L.listening, offTopic: L.ot.offTopic, lastInteraction: a.lastInteraction, hiddenSince: a.hiddenSince, listenMs: a.listenMs }, now, L.attn);
            if (d) showAttention(d);
        }
        checkBudget(); updateAttnStrip();
        if (L.inFlight) updateAnalyzing();
    }
    function openAttention(key) { openSheet('settings', 'attn'); setTimeout(() => { const s = $('attn-' + key); if (s) s.focus(); }, 60); }
    function saveAttention() { LS.set('listen.attention', ATTN_FIELDS.reduce((o, f) => { o[f.key] = L.attn[f.key]; return o; }, {})); }
    function initAttention() {
        ['pointermove', 'pointerdown', 'keydown', 'wheel', 'touchstart', 'click', 'change'].forEach(n => document.addEventListener(n, e => { if (e.isTrusted !== false) touch(); }, { passive: true, capture: true }));
        window.addEventListener('scroll', e => { if (e.isTrusted !== false) touch(); }, { passive: true });     // the window only: the transcript box scrolls by itself
        window.addEventListener('focus', safe('focus', () => touch(true)));
        const host = $('attn-fields');
        ATTN_FIELDS.forEach(f => {
            const lab = el('label', 'ls-attn-field'), sel = el('select', 'ls-select'), num = typeof f.opts[0] === 'number', opts = f.opts.slice();
            if (opts.indexOf(L.attn[f.key]) === -1) opts.push(L.attn[f.key]);
            sel.id = 'attn-' + f.key;
            opts.forEach(o => { const op = el('option', '', f.fmt(o)); op.value = String(o); sel.appendChild(op); });
            sel.value = String(L.attn[f.key]);
            sel.addEventListener('change', safe('attn-setting', () => { L.attn[f.key] = num ? Number(sel.value) : sel.value; saveAttention(); checkBudget(); updateAttnStrip(); }));
            lab.appendChild(el('span', '', f.label)); lab.appendChild(sel); host.appendChild(lab);
        });
        const nb = $('attn-notify'), ns = $('attn-notify-state'), N = root.Notification;
        const showPerm = () => { nb.disabled = !N || N.permission !== 'default'; ns.textContent = !N ? 'Not supported in this browser' : (N.permission === 'granted' ? 'Enabled' : (N.permission === 'denied' ? 'Blocked in the browser site settings' : 'Off')); };
        nb.addEventListener('click', safe('notify', () => { Promise.resolve(N.requestPermission()).then(showPerm, showPerm); }));     // permission is only asked on this click
        showPerm();
        $('att-confirm').addEventListener('click', safe('att-confirm', confirmPresence));
        $('att-pause').addEventListener('click', safe('att-pause', () => pauseListening('paused by you')));
        $('resume-btn').addEventListener('click', safe('resume', () => start()));
        $('topic-input').addEventListener('input', safe('topic', () => { const v = $('topic-input').value.slice(0, 200); L.session.topic = v; LS.set('listen.topic', v); saveSoon(); }));
        $('topic-add').addEventListener('click', safe('topic-add', () => { $('topic-wrap').dataset.open = '1'; $('topic-input').focus(); }));
        setInterval(safe('attention', attentionTick), 1000);
    }

    /* ---- preferences + lists */
    function setRunner(name) { L.runner = name || ''; LS.set('runner', L.runner); $('runner-select').value = L.runner; updateStrip(); loadVoiceConfig(); }
    async function loadVoiceConfig() {
        try {
            const r = await fetch('/api/v1/voice/config?runner=' + encodeURIComponent(L.runner));
            L.cfg = r.ok ? await r.json() : {};
        } catch (_) { L.cfg = {}; }
        L.sttDown = false;
        L.mode = (L.cfg.enabled && L.cfg.mode === 'server') ? 'server' : 'browser';
        updateStrip();
    }
    async function loadLists() {
        let failed = '';
        try {
            const [rr, ru] = await Promise.all([fetch('/api/v1/repos'), fetch('/api/v1/runners')]);
            if (!rr.ok || !ru.ok) throw new Error('HTTP ' + (rr.ok ? ru.status : rr.status));
            L.repos = await rr.json(); const runners = await ru.json();
            L.runners = runners.runners || []; L.defaultRunner = runners.default || ''; L.serverTokenMode = runners.token_mode || '';
        } catch (e) { failed = String(e && e.message || e); }
        if (failed) banner('lists-failed', { detail: failed });
        const rs = $('repo-select');
        rs.textContent = '';
        rs.appendChild(Object.assign(el('option', '', 'Pick a repository…'), { value: '' }));
        rs.appendChild(Object.assign(el('option', '', '🌐 General (web)'), { value: GENERAL }));
        (Array.isArray(L.repos) ? L.repos : []).forEach(r => rs.appendChild(Object.assign(el('option', '', (r.title || r.repo_id) + ' (' + r.repo_id + ')'), { value: String(r.repo_id) })));
        if (!(L.repo === GENERAL || (L.repos || []).some(r => String(r.repo_id) === String(L.repo)))) { if (!failed) L.repo = ''; }
        rs.value = L.repo; renderRepoOptions();
        const ru = $('runner-select');
        ru.textContent = '';
        ru.appendChild(Object.assign(el('option', '', 'Default (' + (L.defaultRunner || 'server') + ')'), { value: '' }));
        L.runners.forEach(x => { const o = Object.assign(el('option', '', (x.label || x.name) + (x.remote ? ' ☁' : '') + (x.configured ? '' : ' (not set up)')), { value: x.name }); o.disabled = !x.configured; o.title = x.configured ? '' : (x.error || 'not configured'); ru.appendChild(o); });
        if (L.runner && !(L.runners.find(x => x.name === L.runner && x.configured)) && !failed) { L.runner = ''; LS.set('runner', ''); }     // saved runner is gone or no longer configured
        ru.value = L.runner;
        updateDepth();
        await loadVoiceConfig();
        updateStrip();
    }
    function setWeb(v) { L.web = v; LS.set('listen.web', v); document.querySelectorAll('#web-chips button').forEach(b => b.setAttribute('aria-pressed', b.dataset.web === v ? 'true' : 'false')); updateGroupValues(); }
    function setTheme(t) {
        document.documentElement.classList.toggle('dark', t === 'dark'); LS.set('listen.theme', t);
        document.querySelectorAll('#theme-seg button').forEach(b => b.setAttribute('aria-pressed', b.dataset.theme === t ? 'true' : 'false'));
        const fb = document.querySelector('#theme-btn .ls-ico > span'); if (fb) fb.textContent = t === 'dark' ? '\u263E' : '\u2600';      // text fallback only exists while lucide has not replaced the icon
        updateGroupValues();
    }

    /* ---- repository chooser (the setup card): big tappable options, a search box only with more than 6 repositories */
    function repoEntries() {
        return [{ value: GENERAL, title: 'General (web)', sub: 'Answers from web search and general knowledge', ico: '\u{1F310}' }]
            .concat((Array.isArray(L.repos) ? L.repos : []).map(r => ({ value: String(r.repo_id), title: String(r.title || r.repo_id), sub: String(r.title && r.title !== r.repo_id ? r.repo_id : 'Answers grounded in this repository'), ico: '\u{1F4C1}' })));
    }
    function renderRepoOptions() {
        const host = $('repo-options'); if (!host) return;
        const all = repoEntries(), many = all.length - 1 > 6, search = $('repo-search'), q = many ? (search.value || '').trim().toLowerCase() : '';
        search.classList.toggle('hidden', !many);
        host.textContent = '';
        const shown = all.filter((e, i) => i === 0 || !q || (e.title + ' ' + e.sub).toLowerCase().indexOf(q) !== -1);
        shown.forEach(e => {
            const b = el('button', 'ls-option'); b.type = 'button'; b.dataset.value = e.value; b.setAttribute('aria-pressed', String(L.repo === e.value));
            b.appendChild(el('span', 'ls-option-ico', e.ico));
            const t = el('span', 'ls-option-text'); t.appendChild(el('span', 'ls-option-title', e.title)); t.appendChild(el('span', 'ls-option-sub', e.sub)); b.appendChild(t);
            b.appendChild(el('span', 'ls-option-go', L.repo === e.value ? '\u2713' : '\u203A'));
            b.setAttribute('aria-label', e.title + '. ' + e.sub);
            b.addEventListener('click', safe('repo-option', () => chooseRepo(e.value)));
            host.appendChild(b);
        });
        if (shown.length === 1 && q) host.appendChild(el('p', 'ls-noresult', 'No repository matches "' + search.value.trim() + '".'));
        $('repo-cancel').classList.toggle('hidden', !L.repo);
    }
    function openChooser() {
        if (L.listening) { openFieldInSettings('answer', 'repo-select'); return; }
        L.choosing = true; renderRepoOptions(); applyUiState();
        setTimeout(() => { const f = $('repo-search').classList.contains('hidden') ? document.querySelector('#repo-options .ls-option') : $('repo-search'); if (f) f.focus(); }, 30);
    }
    function onRepoChange() {
        L.repo = $('repo-select').value; L.retryAt = 0; LS.set('listen.repo', L.repo); L.session.repo = L.repo; L.session.repoLabel = repoLabel();
        if (L.repo) { clearBanner('no-repo'); clearBanner('repo-missing'); }
        L.choosing = false; renderRepoOptions(); updateStrip(); saveSoon();
    }
    function chooseRepo(v) {
        const rs = $('repo-select'); rs.value = v; if (rs.value !== v) { warn('repo option missing', v); return; }
        onRepoChange(); setTimeout(() => { try { $('toggle-btn').focus(); } catch (_) { /* gone */ } }, 30);
    }

    /* ---- sheets (Settings, History): focus-trapped, Esc closes, remember which settings groups were expanded (crag.listen.ui) */
    const SHEETS = { settings: { id: 'settings-sheet', btn: 'settings-btn' }, history: { id: 'history-drawer', btn: 'history-btn' } };
    let openSheetName = '', sheetOpener = null;
    const uiPrefs = () => { const v = LS.get('listen.ui', {}); return (v && typeof v === 'object') ? v : {}; };
    function saveGroups() { const groups = {}; document.querySelectorAll('.ls-group').forEach(d => { if (d.open) groups[d.dataset.group] = true; }); LS.set('listen.ui', Object.assign(uiPrefs(), { groups })); }
    function restoreGroups() {
        const g = uiPrefs().groups || {};
        document.querySelectorAll('.ls-group').forEach(d => { d.open = !!g[d.dataset.group]; d.addEventListener('toggle', safe('group', saveGroups)); });
    }
    const focusables = root_ => Array.prototype.filter.call(root_.querySelectorAll('button, [href], input, select, textarea, summary, [tabindex]:not([tabindex="-1"])'),
        e => !e.disabled && e.tabIndex !== -1 && e.getClientRects().length > 0);
    function closePop() { const p = $('status-pop'); if (p && !p.classList.contains('hidden')) { p.classList.add('hidden'); $('info-btn').setAttribute('aria-expanded', 'false'); return true; } return false; }
    function openSheet(name, group) {
        const def = SHEETS[name], sheet = def && $(def.id); if (!sheet) return;
        if (openSheetName && openSheetName !== name) closeSheet(true);
        if (!openSheetName) sheetOpener = document.activeElement;
        openSheetName = name; closePop();
        sheet.classList.remove('hidden'); $('sheet-backdrop').classList.remove('hidden'); document.body.dataset.sheet = name; $(def.btn).setAttribute('aria-expanded', 'true');
        if (name === 'history') renderHistory();
        if (group) { const g = sheet.querySelector('.ls-group[data-group="' + group + '"]'); if (g) g.open = true; }
        icons();
        setTimeout(() => { const f = focusables(sheet)[0]; if (f) f.focus(); }, 30);
    }
    function closeSheet(keepOpener) {
        if (!openSheetName) return;
        const def = SHEETS[openSheetName]; $(def.id).classList.add('hidden'); $(def.btn).setAttribute('aria-expanded', 'false');
        openSheetName = ''; $('sheet-backdrop').classList.add('hidden'); delete document.body.dataset.sheet;
        if (!keepOpener) { const o = sheetOpener; sheetOpener = null; try { if (o && o.focus && document.contains(o)) o.focus(); } catch (_) { /* gone */ } }
    }
    function openFieldInSettings(group, id) { openSheet('settings', group); setTimeout(() => { const s = $(id); if (s) { s.focus(); try { s.showPicker && s.showPicker(); } catch (_) { /* focus is enough */ } } }, 80); }
    function trapTab(e) {
        const sheet = $(SHEETS[openSheetName].id), f = focusables(sheet); if (!f.length) return;
        const i = f.indexOf(document.activeElement);
        if (e.shiftKey && (i <= 0)) { e.preventDefault(); f[f.length - 1].focus(); }
        else if (!e.shiftKey && (i === -1 || i === f.length - 1)) { e.preventDefault(); f[0].focus(); }
    }
    function showTab(name) {
        document.querySelectorAll('.ls-tab').forEach(t => { const on = t.dataset.tab === name; t.setAttribute('aria-selected', String(on)); t.tabIndex = on ? 0 : -1; });
        ['timeline', 'rounds', 'sessions'].forEach(n => { $('tabp-' + n).hidden = n !== name; });
    }

    /* ---- wiring */
    function init() {
        try {
            setTheme(LS.get('listen.theme', 'dark'));
            initMic();
            if (root.isSecureContext === false) setTimeout(safe('insecure', () => banner('insecure-origin', { detail: location.origin })), 0);
            setWeb(['auto', 'on', 'off'].indexOf(L.web) === -1 ? 'auto' : L.web);
            $('tts-toggle').checked = !!LS.get('listen.tts', false);
            $('sound-toggle').checked = LS.get('listen.sound', true) !== false;
            $('sound-toggle').addEventListener('change', safe('sound', () => { LS.set('listen.sound', $('sound-toggle').checked); updateGroupValues(); if ($('sound-toggle').checked) cue('r'); }));
            const sessions = loadSessions();
            if (sessions.length && shouldResumeSession(sessions[0], Date.now())) resumeSession(sessions[0]);
            else { startSession(); if (!sessions.length) saveSoon(); }
            $('toggle-btn').addEventListener('click', safe('toggle', toggle));
            $('theme-btn').addEventListener('click', safe('theme', () => setTheme(document.documentElement.classList.contains('dark') ? 'light' : 'dark')));
            $('tts-toggle').addEventListener('change', safe('tts', () => { LS.set('listen.tts', $('tts-toggle').checked); updateGroupValues(); if (!$('tts-toggle').checked) stopReading(); }));
            $('repo-select').addEventListener('change', safe('repo', onRepoChange));
            $('repo-chip').addEventListener('click', safe('repo-chip', openChooser));
            $('repo-cancel').addEventListener('click', safe('repo-cancel', () => { L.choosing = false; applyUiState(); $('toggle-btn').focus(); }));
            $('repo-search').addEventListener('input', safe('repo-search', renderRepoOptions));
            $('settings-btn').addEventListener('click', safe('settings', () => (openSheetName === 'settings' ? closeSheet() : openSheet('settings'))));
            $('settings-close').addEventListener('click', safe('settings-close', () => closeSheet()));
            $('sheet-backdrop').addEventListener('click', safe('backdrop', () => closeSheet()));
            $('info-btn').addEventListener('click', safe('info', e => { e.stopPropagation(); const p = $('status-pop'), open = p.classList.contains('hidden'); p.classList.toggle('hidden', !open); $('info-btn').setAttribute('aria-expanded', String(open)); if (open) updateStrip(); }));
            document.addEventListener('click', safe('pop-outside', e => { const p = $('status-pop'); if (p && !p.classList.contains('hidden') && !p.contains(e.target) && !$('info-btn').contains(e.target)) closePop(); }));
            document.querySelectorAll('.ls-tab').forEach(t => t.addEventListener('click', safe('tab', () => showTab(t.dataset.tab))));
            document.querySelectorAll('#theme-seg button').forEach(b => b.addEventListener('click', safe('theme-seg', () => setTheme(b.dataset.theme))));
            $('runner-select').addEventListener('change', safe('runner', () => { L.retryAt = 0; setRunner($('runner-select').value); L.session.runner = runnerLabel(); ['runner', 'runner-unconfigured'].forEach(clearBanner); }));
            $('web-chips').addEventListener('click', safe('web', e => { const b = e.target.closest('button[data-web]'); if (b) setWeb(b.dataset.web); }));
            $('depth-select').addEventListener('change', safe('depth', () => { L.depth = $('depth-select').value; LS.set('tokenMode', L.depth); updateStrip(); }));
            $('analyze-btn').addEventListener('click', safe('analyze', () => analyze('manual')));
            $('ask-form').addEventListener('submit', safe('ask', e => {
                e.preventDefault();
                const q = $('ask-input').value.trim(); if (!q) return;
                $('ask-input').value = '';
                const line = '[User asks]: ' + q;
                L.session.transcript.push({ ts: Date.now(), text: line }); L.pending += line + '\n'; renderTranscript(); saveSoon(); analyze('manual', 'typed');
            }));
            $('history-btn').addEventListener('click', safe('history', () => (openSheetName === 'history' ? closeSheet() : openSheet('history'))));
            $('history-close').addEventListener('click', safe('history-close', () => closeSheet()));
            $('export-btn').addEventListener('click', safe('export', () => download(L.session)));
            $('new-session-btn').addEventListener('click', safe('new', () => {
                if (L.inFlight) return toast('a', 'Wait for the running analysis to finish.');
                if (L.pending.trim() && L.repo) analyze('stop');
                saveSoon(); setTimeout(() => { startSession(); closeSheet(); toast('c', 'New session started. The old one is in History.'); }, 50);
            }));
            document.addEventListener('keydown', safe('keydown', e => {
                if (L.att.overlay) { attentionKey(e); return; }
                if (isReading() && !e.defaultPrevented && (e.key === 'Escape' || ((e.ctrlKey || e.metaKey) && e.shiftKey && (e.code === 'KeyS' || (e.key || '').toLowerCase() === 's')))) { e.preventDefault(); touch(true); stopReading(); return; }
                if (e.key === 'Escape' && !e.defaultPrevented) {
                    if (closePop()) { e.preventDefault(); return; }
                    if (openSheetName) { e.preventDefault(); closeSheet(); return; }
                    if (L.choosing && L.repo) { e.preventDefault(); L.choosing = false; applyUiState(); return; }
                }
                if (e.key === 'Tab' && openSheetName) { trapTab(e); return; }
                const tag = (e.target && e.target.tagName || '').toLowerCase();
                if ((e.ctrlKey || e.metaKey) && e.shiftKey && (e.code === 'KeyL' || (e.key || '').toLowerCase() === 'l')) { e.preventDefault(); toggle(); return; }
                if (e.key === ' ' && !e.ctrlKey && !e.metaKey && !e.altKey && ['input', 'textarea', 'select', 'button', 'summary', 'a'].indexOf(tag) === -1 && !openSheetName && !L.choosing && !(e.target && e.target.isContentEditable)) { e.preventDefault(); toggle(); }
            }));
            window.addEventListener('offline', safe('offline', () => { setConn('offline'); banner('offline'); if (L.listening && L.mode === 'browser' && !beginNetDown()) banner('offline-no-stt'); }));
            window.addEventListener('online', safe('online', () => {
                setConn('online'); clearBanner('offline'); clearBanner('offline-no-stt'); clearBanner('server-unreachable'); L.retryAt = 0;
                wakeAll(); if (L.netDown) startNetProbe(300); if (L.q.length) drainQueue();
                if (L.listening && L.mode === 'browser' && !L.recog && !L.netDown) { L.quickFails = 0; startRecognition(); }
                if (L.pending.trim()) analyze('retry');
            }));
            document.addEventListener('visibilitychange', safe('att-visibility', () => {     // before the handler below, which restarts recognition
                const a = L.att, now = Date.now();
                if (document.hidden) { a.hiddenSince = a.hiddenSince || now; return; }
                const from = a.hiddenSince; a.hiddenSince = 0; touch(true);
                if (from && isStalled({ listening: L.listening, mode: L.mode, hasRecog: !!L.recog, trackLive: trackLive(), hiddenSince: from, lastAlive: a.lastAlive }, now)) {
                    const gap = fmtHM(from) + '–' + fmtHM(now);
                    showBanner(errorToBanner('stalled', { detail: gap })); logEvent('Listening interrupted ' + gap + ' (screen off / app in background)');
                }
            }));
            document.addEventListener('visibilitychange', safe('visibility', () => {
                if (document.hidden && L.listening && L.mode === 'browser') { clearTimeout(L.hiddenTimer); L.hiddenTimer = setTimeout(() => { if (document.hidden && L.listening) banner('tab-hidden'); }, 60000); }
                else { clearTimeout(L.hiddenTimer); clearBanner('tab-hidden'); if (L.listening && L.mode === 'browser' && !L.recog && !L.netDown) startRecognition(); }
            }));
            root.addEventListener('beforeunload', () => { try { if (saveTimer) { clearTimeout(saveTimer); saveTimer = null; storeSession(loadSessions()); } } catch (_) { /* best effort */ } });
            safe('reading-init', initReading)();
            root.addEventListener('pagehide', safe('pagehide', stopReading));       // not on a mere visibility change: the voice keeps reading in the background
            safe('attention-init', initAttention)();
            setInterval(safe('tick', maybeAnalyze), 2000);
            setInterval(safe('net-tick', updateConn), 5000);
            setInterval(safe('ping', () => { if (L.listening && !L.inFlight && !L.qBusy) netFetch('/api/v1/listen/ping', { cache: 'no-store' }, 8000, 'ping').catch(() => { /* a failed ping is a sample */ }); }), 30000);
            safe('queue-init', qLoad)();
            restoreGroups(); renderRepoOptions();
            setListeningUI(false);
            renderAll();
            loadLists().then(() => { if (L.session) { L.session.repo = L.repo; L.session.repoLabel = repoLabel(); L.session.runner = runnerLabel(); } updateStrip(); micBrowserBanner(); }).catch(e => warn('lists', e));
            if (navigator.onLine === false) { setConn('offline'); banner('offline'); }
        } catch (e) { warn('init', e); }
    }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();

    return Object.assign({ start, stop, toggle, analyze, state: () => L }, pure);
});
