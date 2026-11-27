/* ==========================================================================
   Listen Mode: a silent meeting assistant. Vanilla, no dependencies. Page: templates/listen.html. Server: views/listen_routes.py + services/listen.py.
   Exposed as window.CodeAssistListen (and module.exports so tests/js/test_listen.mjs can test the pure helpers).

   Flow: Start -> mic (browser SpeechRecognition, or server mode: 16 kHz wav segments -> /api/v1/voice/transcribe) -> final lines accumulate ->
   checkpoint (POST /api/v1/listen/analyze) every ~25 s of new speech, at once when a question is heard, or on demand -> questions / responses /
   actions / alerts are merged into the dashboard. Every interruption shows a prominent banner with a corrective button.
   All model / transcript text is rendered with textContent only (never innerHTML). Everything DOM-related is wrapped so it can never stop listening.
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

    /** state: {newChars, lastAnalyzeAt, questionPending}. '' = not yet, else the reason ('question' | 'interval'). The caller handles "one in flight". */
    function shouldAnalyze(state, nowMs) {
        const s = state || {};
        if (!(s.newChars > 0)) return '';
        if (s.questionPending) return 'question';
        if (nowMs - (s.lastAnalyzeAt || 0) >= ANALYZE_GAP_MS && s.newChars >= ANALYZE_MIN_CHARS) return 'interval';
        return '';
    }

    let seq = 0;
    const uid = (nowMs) => (nowMs || Date.now()).toString(36) + (++seq).toString(36);

    function newSession(id, nowMs) {
        return { id, startedAt: nowMs || Date.now(), repo: '', repoLabel: '', runner: '', summary: '', transcript: [],
                 questions: [], responses: [], actions: [], alerts: [], checkpoints: [], rounds: [] };
    }

    function ensureSession(s) {
        ['transcript', 'questions', 'responses', 'actions', 'alerts', 'checkpoints', 'rounds'].forEach(k => { if (!Array.isArray(s[k])) s[k] = []; });
        if (typeof s.summary !== 'string') s.summary = '';
        return s;
    }

    /** Merge one parsed analysis into the session (newest first, deduplicated, capped). Returns what was new: {questions, responses, actions, alerts, checkpoint}. */
    function mergeAnalysis(session, analysis, nowMs) {
        ensureSession(session);
        const a = analysis || {}, now = nowMs || Date.now();
        const added = { questions: [], responses: [], actions: [], alerts: [], checkpoint: null };
        const str = v => (typeof v === 'string' ? v.trim() : '');
        if (str(a.summary)) {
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
            const it = { id: uid(now), ts: now, topic, answer };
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
        session.rounds.unshift({ id: uid(now), ts: now, ok: a.ok !== false, summary: session.summary,
                                 counts: { questions: added.questions.length, responses: added.responses.length, actions: added.actions.length, alerts: added.alerts.length } });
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
        s.transcript.forEach(t => L.push('[' + fmtTime(t.ts) + '] ' + t.text));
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
            'mic-lost': () => mk('mic-lost', 'Microphone lost', 'The microphone stopped or was unplugged. Nothing is being heard right now.' + (detail ? ' ' + detail : ''), ['retry_mic']),
            'no-speech-api': () => mk('no-speech-api', 'No speech recognition in this browser', 'Use Chrome or Edge, or set up server speech-to-text (STT_PROVIDER, see docs/VOICE_SETUP.md) and use server mode.', ['use_server_mode']),
            'sr-stuck': () => mk('sr-stuck', 'Speech recognition keeps stopping', 'The browser keeps ending speech recognition, so listening was switched off. Click Restart.', ['restart_listening', 'use_server_mode']),
            'sr-network': () => mk('sr-network', 'Speech recognition lost its network', 'The browser speech service is unreachable. Check the connection and restart.', ['restart_listening', 'use_server_mode']),
            'offline': () => mk('offline', 'You are offline', 'No network. Listening continues locally and analysis resumes automatically when the connection returns.', ['retry'], 'warn'),
            'no-repo': () => mk('no-repo', 'Choose a repository first', 'Pick a repository, or General (web), so answers can be grounded.', ['focus_repo']),
            'runner-unconfigured': () => mk('runner-unconfigured', 'Runner is not set up', (detail || 'The chosen runner is not configured on the server.') + ' Switch to the default runner.', ['default_runner', 'change_runner']),
            'tab-hidden': () => mk('tab-hidden', 'This tab has been in the background', 'Some browsers pause speech recognition in hidden tabs. Return to this tab to keep listening reliably.', ['restart_listening'], 'warn'),
            'fallback-browser': () => mk('fallback-browser', 'Switched to browser speech', 'Server speech-to-text failed' + (detail ? ' (' + detail + ')' : '') + '; using the browser speech recognition instead.', [], 'info'),
            'lists-failed': () => mk('lists-failed', 'Could not load repositories or runners', 'The server did not answer.' + (detail ? ' ' + detail : ''), ['reload_lists']),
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

    const pure = { normalizeKey, isQuestionLike, shouldAnalyze, mergeAnalysis, sessionToMarkdown, errorToBanner, newSession, encodeWav, rms,
                   ANALYZE_GAP_MS, ANALYZE_MIN_CHARS };

    /* ================================================================== page (skipped when there is no DOM, e.g. in node tests) */
    if (typeof document === 'undefined' || !document.getElementById('toggle-btn')) return pure;

    const $ = id => document.getElementById(id);
    const safe = (name, fn) => (...args) => { try { return fn(...args); } catch (e) { warn(name, e); } };
    const icons = () => { try { if (root.lucide) root.lucide.createIcons(); } catch (_) { /* icons are decoration */ } };

    /* ---- persistence: localStorage (crag.* JSON, like the main page) with the crag_listen_prefs cookie as a fallback */
    const PREF_KEYS = ['runner', 'listen.repo', 'listen.web', 'listen.theme', 'listen.tts', 'listen.sound'];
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
        listening: false, mode: 'browser', cfg: {}, repos: [], runners: [], defaultRunner: '', runner: LS.get('runner', ''), repo: LS.get('listen.repo', ''), web: LS.get('listen.web', 'auto'),
        session: null, pending: '', overlap: '', lastAnalyzeAt: 0, questionPending: false, inFlight: false, queued: false, fails: 0, retryAt: 0, startedAt: 0,
        recog: null, recogStart: 0, quickFails: 0, stream: null, ctx: null, proc: null, node: null, meterTimer: null, level: 0, upload: Promise.resolve(), hiddenTimer: null,
        banners: {}, interim: '', spoken: new Set(),
    };
    const SR = root.SpeechRecognition || root.webkitSpeechRecognition || null;

    /* ---- session storage */
    function loadSessions() { const v = LS.get('listen.sessions', []); return Array.isArray(v) ? v.map(ensureSession) : []; }
    let saveTimer = null;
    function saveSoon() {
        if (saveTimer) return;
        saveTimer = setTimeout(() => {
            saveTimer = null;
            try {
                const all = loadSessions().filter(s => s.id !== L.session.id);
                all.unshift(L.session);
                all.length = Math.min(all.length, SESSION_CAP);
                LS.set('listen.sessions', all);
            } catch (e) { warn('save', e); }
        }, 400);
    }
    function startSession() {
        const id = 's' + Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
        L.session = newSession(id, Date.now());
        L.session.repo = L.repo; L.session.repoLabel = repoLabel(); L.session.runner = runnerLabel();
        L.pending = ''; L.overlap = ''; L.lastAnalyzeAt = 0; L.questionPending = false; L.interim = '';
        renderAll(); saveSoon();
    }

    /* ---- small DOM helpers (textContent only) */
    function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
    function icon(name) { const i = document.createElement('i'); i.setAttribute('data-lucide', name); i.className = 'w-3.5 h-3.5'; return i; }
    function btn(label, onClick, cls) { const b = el('button', cls || 'ls-btn', label); b.type = 'button'; b.addEventListener('click', safe('click', onClick)); return b; }

    const repoLabel = () => (L.repo === GENERAL ? 'General (web)' : ((L.repos.find(r => String(r.repo_id) === String(L.repo)) || {}).title || L.repo || ''));
    const runnerLabel = () => L.runner ? ((L.runners.find(r => r.name === L.runner) || {}).label || L.runner) : ('default' + (L.defaultRunner ? ' (' + L.defaultRunner + ')' : ''));

    function updateStrip() {
        $('st-repo').textContent = L.repo ? repoLabel() + (L.repo === GENERAL ? '' : ' (' + L.repo + ')') : 'none selected';
        $('st-runner').textContent = runnerLabel();
        $('st-mic').textContent = (L.mode === 'server' ? 'server speech-to-text' : (SR ? 'browser speech' : 'unavailable')) + (L.listening ? ' (on)' : '');
        const cp = L.session && L.session.checkpoints[0];
        $('st-checkpoint').textContent = cp ? fmtTime(cp.ts) : 'none yet';
        $('repo-select').classList.toggle('ls-need', !L.repo);
    }
    function setConn(text) { $('st-conn').textContent = text; }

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
        const t = el('div', 'ls-toast ls-' + kind, text);
        host.appendChild(t);
        while (host.children.length > 4) host.removeChild(host.firstChild);
        setTimeout(() => { try { t.remove(); } catch (_) { /* gone */ } }, ms || 6000);
    }

    const BANNER_ACTIONS = {
        retry: ['Retry now', () => { L.retryAt = 0; clearBanner('server-unreachable'); analyze('retry'); }],
        retry_mic: ['Retry microphone', () => { clearBanner('mic-denied'); clearBanner('mic-lost'); start(); }],
        restart_listening: ['Restart listening', () => { clearBanner('sr-stuck'); clearBanner('sr-network'); clearBanner('tab-hidden'); L.quickFails = 0; start(); }],
        use_server_mode: ['Use server speech', () => { if (L.cfg && L.cfg.enabled) { L.cfg.mode = 'server'; clearBanner('no-speech-api'); clearBanner('sr-stuck'); clearBanner('sr-network'); start(); } else toast('a', 'Server speech-to-text is not configured (STT_PROVIDER). Use Chrome or Edge.'); }],
        default_runner: ['Switch to default runner', () => { setRunner(''); ['runner', 'runner-unconfigured', 'quota', 'auth'].forEach(clearBanner); analyze('retry'); }],
        change_runner: ['Change runner', () => { const s = $('runner-select'); s.focus(); try { s.showPicker && s.showPicker(); } catch (_) { /* focus is enough */ } }],
        focus_repo: ['Choose repository', () => { const s = $('repo-select'); s.focus(); try { s.showPicker && s.showPicker(); } catch (_) { /* focus is enough */ } }],
        reload_lists: ['Reload', () => { clearBanner('lists-failed'); loadLists(); }],
    };

    function clearBanner(id) { const b = L.banners[id]; if (b) { try { b.remove(); } catch (_) { /* gone */ } delete L.banners[id]; } }
    function showBanner(spec) {
        const isNew = !L.banners[spec.id];
        clearBanner(spec.id);
        if (isNew && spec.level !== 'info') cue('x');
        const box = el('div', 'ls-banner' + (spec.level === 'warn' ? ' ls-warn' : spec.level === 'info' ? ' ls-info' : ''));
        box.setAttribute('role', spec.level === 'info' ? 'status' : 'alert');
        box.appendChild(icon(spec.level === 'info' ? 'info' : 'triangle-alert'));
        box.appendChild(el('span', 'ls-banner-title', spec.title));
        box.appendChild(el('span', 'ls-banner-msg', spec.message));
        (spec.actions || []).forEach((a, i) => { const d = BANNER_ACTIONS[a]; if (d) box.appendChild(btn(d[0], d[1], 'ls-btn' + (i === 0 ? ' ls-btn-primary' : ''))); });
        box.appendChild(btn('Dismiss', () => clearBanner(spec.id)));
        $('banners').appendChild(box);
        L.banners[spec.id] = box;
        icons();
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
    function renderPanel(kind, newIds) {
        const list = $('list-' + kind), items = (L.session && L.session[kind]) || [], P = PANEL[kind], fresh = new Set(newIds || []);
        $('cnt-' + kind).textContent = String(items.length);
        list.textContent = '';
        if (!items.length) { list.appendChild(el('p', 'ls-empty', 'Nothing yet.')); return; }
        items.forEach(it => {
            const label = kind === 'alerts' && it.kind === 'issue' ? 'ISSUE' : P.label;
            const card = el('div', 'ls-card ls-' + P.cls + (fresh.has(it.id) ? ' ls-pop' : '') + (it.done ? ' ls-done' : ''));
            const head = el('div', 'ls-card-head');
            head.appendChild(icon(P.ico)); head.appendChild(el('span', '', label)); head.appendChild(el('span', 'ls-card-time', fmtTime(it.ts)));
            card.appendChild(head);
            if (kind === 'responses') { card.appendChild(el('div', 'ls-card-body', it.topic)); card.lastChild.style.fontWeight = '700'; card.appendChild(el('div', 'ls-card-body', it.answer)); }
            else card.appendChild(el('div', 'ls-card-body', it.text));
            if (kind === 'questions' && it.why) card.appendChild(el('div', 'ls-card-why', 'Why: ' + it.why));
            if (kind === 'actions' && it.owner) card.appendChild(el('div', 'ls-card-why', 'Owner: ' + it.owner));
            const row = el('div', 'ls-card-btns');
            row.appendChild(btn('Copy', () => copyText(cardText(kind, it))));
            if (kind === 'actions') row.appendChild(btn(it.done ? 'Mark not done' : 'Mark done', () => { it.done = !it.done; renderPanel('actions'); saveSoon(); }));
            if (root.speechSynthesis) row.appendChild(btn('Read aloud', () => speak(cardText(kind, it))));
            card.appendChild(row);
            list.appendChild(card);
        });
        icons();
    }
    function renderTranscript() {
        const box = $('transcript'), lines = (L.session && L.session.transcript) || [];
        $('cnt-transcript').textContent = String(lines.length);
        const stick = box.scrollTop + box.clientHeight >= box.scrollHeight - 30;
        box.textContent = '';
        lines.slice(-60).forEach(t => { const p = el('p'); p.appendChild(el('span', 'ls-ts', fmtTime(t.ts))); p.appendChild(document.createTextNode(t.text)); box.appendChild(p); });
        if (L.interim) { const p = el('p', 'ls-interim', L.interim); box.appendChild(p); }
        if (stick) box.scrollTop = box.scrollHeight;
    }
    function renderAll() {
        Object.keys(PANEL).forEach(k => renderPanel(k)); renderTranscript(); updateStrip(); renderHistory();
    }
    function renderHistory() {
        const rounds = $('history-rounds'), prev = $('history-sessions');
        rounds.textContent = ''; prev.textContent = '';
        ((L.session && L.session.rounds) || []).forEach(r => {
            const c = el('div', 'ls-card ls-c');
            const h = el('div', 'ls-card-head'); h.appendChild(icon('flag')); h.appendChild(el('span', '', r.ok ? 'ROUND' : 'ROUND (unparsed)')); h.appendChild(el('span', 'ls-card-time', fmtTime(r.ts)));
            c.appendChild(h);
            c.appendChild(el('div', 'ls-card-why', r.counts.questions + ' questions, ' + r.counts.responses + ' responses, ' + r.counts.actions + ' actions, ' + r.counts.alerts + ' alerts'));
            if (r.summary) c.appendChild(el('div', 'ls-card-body', r.summary));
            rounds.appendChild(c);
        });
        if (!rounds.children.length) rounds.appendChild(el('p', 'ls-empty', 'No analysis rounds yet.'));
        loadSessions().filter(s => !L.session || s.id !== L.session.id).forEach(s => {
            const c = el('div', 'ls-card ls-c');
            const h = el('div', 'ls-card-head'); h.appendChild(icon('history')); h.appendChild(el('span', '', new Date(s.startedAt).toLocaleString())); c.appendChild(h);
            c.appendChild(el('div', 'ls-card-body', (s.repoLabel || s.repo || 'no repo') + ' | ' + s.questions.length + ' questions, ' + s.responses.length + ' responses, ' + s.actions.length + ' actions'));
            if (s.summary) c.appendChild(el('div', 'ls-card-why', s.summary.slice(0, 200)));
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
    function speak(t) { try { root.speechSynthesis.cancel(); const u = new SpeechSynthesisUtterance(String(t).slice(0, 600)); root.speechSynthesis.speak(u); } catch (e) { warn('tts', e); } }

    /* ---- live state UI */
    let timerId = null;
    function setListeningUI(on) {
        $('hero-off').classList.toggle('hidden', on);
        $('live-banner').classList.toggle('hidden', !on);
        const b = $('toggle-btn'); b.setAttribute('aria-pressed', on ? 'true' : 'false');
        $('toggle-label').textContent = on ? 'Stop listening' : 'Start listening';
        const old = b.querySelector('i,svg'); if (old) { const ni = document.createElement('i'); ni.setAttribute('data-lucide', on ? 'square' : 'mic'); ni.className = 'w-6 h-6'; old.replaceWith(ni); }
        document.title = on ? '● Listening — Listen Mode' : 'Listen Mode';
        cue(on ? 'on' : 'off');
        $('live-mode').textContent = L.mode === 'server' ? 'server speech-to-text' : 'browser speech';
        if (timerId) { clearInterval(timerId); timerId = null; }
        if (on) {
            timerId = setInterval(() => { const s = Math.floor((Date.now() - L.startedAt) / 1000); $('live-timer').textContent = pad(Math.floor(s / 60)) + ':' + pad(s % 60); updateAnalyzing(); }, 1000);
            $('live-timer').textContent = '00:00';
        } else setLevel(0);
        updateStrip(); icons();
    }
    function setLevel(r) {
        L.level = Math.min(1, r * 8);
        const f = $('meter-fill'); if (f) f.style.width = Math.round(L.level * 100) + '%';
        const m = $('meter'); if (m) m.setAttribute('aria-valuenow', String(Math.round(L.level * 100)));
    }
    let analyzeStart = 0;
    function updateAnalyzing() {
        const on = L.inFlight, s = Math.floor((Date.now() - analyzeStart) / 1000);
        ['analyzing', 'analyzing-off'].forEach(id => { $(id).classList.toggle('hidden', !on || (id === 'analyzing') === !L.listening); });
        const t = 'Analyzing… ' + s + 's';
        $('analyzing-text').textContent = t; $('analyzing-off-text').textContent = t;
    }

    /* ---- microphone: level meter + server-mode capture */
    async function openMic() {
        L.stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
        L.stream.getAudioTracks().forEach(t => t.addEventListener('ended', () => { if (L.listening) { banner('mic-lost'); stop(true); } }));
        const AC = root.AudioContext || root.webkitAudioContext;
        L.ctx = new AC();
        if (L.ctx.state === 'suspended') await L.ctx.resume();
        L.node = L.ctx.createMediaStreamSource(L.stream);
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
        L.meterTimer = setInterval(() => { try { an.getFloatTimeDomainData(buf); setLevel(rms(buf)); } catch (_) { /* closed */ } }, 100);
    }

    /* server mode: simple RMS VAD, a segment ends after pause_ms of silence or ~15 s */
    function startServerCapture() {
        const sr = L.ctx.sampleRate, pauseMs = Math.max(600, Number(L.cfg.pause_ms) || 2500), maxMs = 15000, MIN_SAMPLES = sr * 0.4;
        const proc = L.ctx.createScriptProcessor(4096, 1, 1);
        L.proc = proc;
        let floor = 0, calN = 0, calSum = 0, loud = 0, seg = null, segStart = 0, lastVoice = 0, preroll = [];
        const t0 = Date.now();
        const flush = () => {
            if (!seg) return;
            const chunks = seg; seg = null;
            let n = 0; chunks.forEach(c => { n += c.length; });
            if (n < MIN_SAMPLES) return;
            const pcm = new Float32Array(n); let k = 0; chunks.forEach(c => { pcm.set(c, k); k += c.length; });
            const wav = encodeWav(pcm, sr, 16000);
            L.upload = L.upload.then(() => transcribe(wav)).catch(e => warn('upload', e));
        };
        proc.onaudioprocess = e => {
            try {
                if (!L.listening) return;
                const data = e.inputBuffer.getChannelData(0), copy = new Float32Array(data), r = rms(copy), now = Date.now();
                setLevel(r);
                if (now - t0 < 600) { calSum += r; calN++; return; }
                if (!floor) floor = Math.min(0.02, Math.max(0.002, calN ? calSum / calN : 0.004));
                const thr = Math.max(0.012, floor * 2.8);
                if (r > thr) { loud++; lastVoice = now; if (!seg && loud >= 2) { seg = preroll.slice(); segStart = now; } }
                else { loud = 0; if (r > thr * 0.7 && seg) lastVoice = now; else if (!seg) floor = floor * 0.95 + r * 0.05; }
                if (seg) {
                    seg.push(copy);
                    if (now - lastVoice >= pauseMs || now - segStart >= maxMs) flush();
                } else { preroll.push(copy); if (preroll.length > 3) preroll.shift(); }
            } catch (err) { warn('vad', err); }
        };
        L.node.connect(proc); proc.connect(L.ctx.destination);
        L.flushSegment = flush;
    }
    async function transcribe(wav) {
        const fd = new FormData();
        fd.append('audio', new Blob([wav], { type: 'audio/wav' }), 'speech.wav');
        fd.append('runner', L.runner); fd.append('lang', 'auto');
        let data = null, status = 0;
        try { const res = await fetch('/api/v1/voice/transcribe', { method: 'POST', body: fd }); status = res.status; if (res.ok) data = await res.json(); } catch (e) { warn('transcribe', e); }
        if (!L.listening) { if (data && data.ok && data.text) addFinal(data.text); return; }
        if (data && data.ok) { if (data.text || data.transcript) addFinal(data.text || data.transcript); return; }
        if (status === 413) return toast('a', 'A speech segment was too long for the server and was skipped.');
        // all providers failed / none configured: continue with the browser's recognition
        L.cfg.mode = 'browser';
        if (SR) { banner('fallback-browser', { detail: ((data && data.errors) || [])[0] || (status ? 'HTTP ' + status : 'no answer') }); await stop(true); start(); }
        else { banner('no-speech-api'); stop(true); }
    }

    /* browser mode: SpeechRecognition with auto-restart + backoff */
    function startRecognition() {
        if (!SR) return banner('no-speech-api');
        const rec = new SR();
        rec.continuous = true; rec.interimResults = true; rec.lang = navigator.language || 'en-US';
        L.recog = rec; L.recogStart = Date.now();
        rec.onresult = safe('onresult', e => {
            let interim = '';
            for (let i = e.resultIndex; i < e.results.length; i++) {
                const r = e.results[i], t = (r[0] && r[0].transcript || '').trim();
                if (r.isFinal) { if (t) addFinal(t); } else interim += t + ' ';
            }
            L.interim = interim.trim(); renderTranscript();
        });
        rec.onerror = safe('onerror', e => {
            const err = e && e.error;
            if (err === 'not-allowed' || err === 'service-not-allowed') { banner('mic-denied'); stop(true); }
            else if (err === 'audio-capture') { banner('mic-lost'); stop(true); }
            else if (err === 'network') { banner('sr-network'); L.quickFails = 99; }
        });
        rec.onend = safe('onend', () => {
            if (L.recog !== rec) return;
            L.interim = ''; renderTranscript();
            if (!L.listening) return;
            L.quickFails = (Date.now() - L.recogStart < 3000) ? L.quickFails + 1 : 0;
            if (L.quickFails >= 5) { banner(L.quickFails === 99 ? 'sr-network' : 'sr-stuck'); stop(true); return; }
            setTimeout(() => { try { if (L.listening && L.recog === rec && navigator.onLine !== false) startRecognition(); } catch (e2) { warn('restart', e2); } }, Math.min(3000, 250 * Math.pow(2, L.quickFails)));
        });
        try { rec.start(); } catch (e) { warn('rec.start', e); }
    }
    function stopRecognition() { const r = L.recog; L.recog = null; try { if (r) { r.onend = null; r.onerror = null; r.onresult = null; r.abort(); } } catch (_) { /* stopped */ } }

    /* ---- start / stop */
    async function start() {
        if (L.listening) return;
        if (!L.repo) { banner('no-repo'); const s = $('repo-select'); s.focus(); return; }
        if (L.runner && !(L.runners.find(r => r.name === L.runner) || {}).configured) { banner('runner-unconfigured', { detail: 'The chosen runner is not configured.' }); return; }
        if (!L.session) startSession();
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
        L.listening = true; L.startedAt = Date.now(); L.quickFails = 0;
        ['mic-denied', 'mic-lost', 'sr-stuck', 'sr-network', 'no-speech-api', 'no-repo', 'tab-hidden'].forEach(clearBanner);
        if (L.mode === 'server') startServerCapture(); else { if (L.ctx) startMeterOnly(); startRecognition(); }
        setListeningUI(true); setConn(navigator.onLine === false ? 'offline' : 'online');
        if (navigator.onLine === false) banner('offline');
    }
    async function stop(interrupted) {
        if (!L.listening && !L.recog && !L.stream) return;
        const wasServer = L.mode === 'server';
        if (wasServer && !interrupted && L.flushSegment) { try { L.flushSegment(); } catch (_) { /* nothing buffered */ } }
        L.listening = false;
        stopRecognition(); closeMic(); L.interim = ''; renderTranscript();
        setListeningUI(false);
        if (!interrupted && L.pending.trim()) analyze('stop');      // the last words are not lost
    }
    const toggle = () => (L.listening ? stop(false) : start());

    /* ---- transcript + checkpointing */
    function addFinal(text) {
        const now = Date.now();
        L.session.transcript.push({ ts: now, text }); if (L.session.transcript.length > TRANSCRIPT_CAP) L.session.transcript.splice(0, L.session.transcript.length - TRANSCRIPT_CAP);
        L.pending += text + '\n';
        if (isQuestionLike(text)) L.questionPending = true;
        renderTranscript(); saveSoon(); maybeAnalyze();
    }
    function maybeAnalyze() {
        try {
            if (!L.pending.trim()) return;
            const reason = shouldAnalyze({ newChars: L.pending.length, lastAnalyzeAt: L.lastAnalyzeAt, questionPending: L.questionPending }, Date.now());
            if (reason) analyze(reason);
        } catch (e) { warn('maybeAnalyze', e); }
    }
    async function analyze(reason) {
        if (!L.repo) { banner('no-repo'); return; }
        if (L.inFlight) { L.queued = true; return; }
        if (!L.pending.trim()) { if (reason === 'manual') toast('c', 'Nothing new to analyze yet.', 2500); return; }
        if (reason !== 'manual' && reason !== 'retry' && reason !== 'stop' && Date.now() < L.retryAt) return;
        if (navigator.onLine === false) { banner('offline'); return; }
        const sent = L.pending, wasQuestion = L.questionPending;
        L.pending = ''; L.questionPending = false; L.inFlight = true; analyzeStart = Date.now(); setConn('analyzing'); updateAnalyzing();
        const openQ = L.session.questions.slice(0, 10).map(q => q.text);
        const ac = new AbortController(), tmo = ((L.runners.find(r => r.name === (L.runner || L.defaultRunner)) || {}).timeout_s || 120) * 1000 + 15000;
        const timer = setTimeout(() => ac.abort(), tmo);
        let ok = false;
        try {
            const res = await fetch('/api/v1/listen/analyze', {
                method: 'POST', headers: { 'Content-Type': 'application/json' }, signal: ac.signal,
                body: JSON.stringify({ repo_id: L.repo, session_id: L.session.id, transcript: (L.overlap ? L.overlap + '\n' : '') + sent, checkpoint: L.session.summary, open_questions: openQ, web: L.web, runner: L.runner }),
            });
            let body = null; try { body = await res.json(); } catch (_) { /* not JSON */ }
            if (res.ok && body && body.analysis) {
                ok = true; L.fails = 0; L.retryAt = 0; L.lastAnalyzeAt = Date.now(); L.overlap = sent.slice(-OVERLAP_CHARS);
                ['server-unreachable', 'timeout', 'unavailable', 'server-error', 'offline', 'quota', 'auth', 'runner', 'cancelled'].forEach(clearBanner);
                applyAnalysis(body.analysis);
                setConn('online');
            } else {
                const spec = errorToBanner(res.status, body); showBanner(spec); setConn('error: ' + spec.title);
                L.fails++; L.retryAt = Date.now() + ((res.status >= 500 || res.status === 499) ? Math.min(60000, 5000 * Math.pow(2, L.fails - 1)) : 30000);     // 4xx needs the user: do not hammer the server
            }
        } catch (e) {
            const aborted = e && e.name === 'AbortError';
            showBanner(aborted ? errorToBanner(504, { detail: 'No answer within ' + Math.round(tmo / 1000) + ' s.' }) : errorToBanner(0)); setConn('error');
            L.fails++; L.retryAt = Date.now() + Math.min(60000, 5000 * Math.pow(2, L.fails - 1));
        } finally {
            clearTimeout(timer); L.inFlight = false; updateAnalyzing();
        }
        if (!ok) { L.pending = sent + L.pending; if (wasQuestion) L.questionPending = true; }     // nothing is lost: it goes with the next attempt
        if (L.queued) { L.queued = false; if (ok) setTimeout(() => analyze('queued'), 0); }
        saveSoon(); updateStrip();
    }
    function applyAnalysis(analysis) {
        const added = mergeAnalysis(L.session, analysis, Date.now());
        if (added.checkpoint) renderPanel('checkpoints', [added.checkpoint.id]); else renderPanel('checkpoints');
        ['questions', 'responses', 'actions', 'alerts'].forEach(k => renderPanel(k, added[k].map(x => x.id)));
        added.questions.forEach(q => { toast('q', 'Question to ask: ' + q.text); autoSpeak('Question. ' + q.text); });
        added.alerts.forEach(a => { toast('x', 'Alert: ' + a.text, 10000); autoSpeak('Alert. ' + a.text); });
        if (added.responses.length) toast('r', 'Response ready: ' + added.responses[0].topic);
        if (added.actions.length && !added.questions.length && !added.alerts.length && !added.responses.length) cue('a');
        $('p-questions').open = $('p-questions').open || added.questions.length > 0;
        updateStrip(); renderHistory();
    }
    function autoSpeak(t) { if ($('tts-toggle').checked && root.speechSynthesis) speak(t); }

    /* ---- preferences + lists */
    function setRunner(name) { L.runner = name || ''; LS.set('runner', L.runner); $('runner-select').value = L.runner; updateStrip(); loadVoiceConfig(); }
    async function loadVoiceConfig() {
        try {
            const r = await fetch('/api/v1/voice/config?runner=' + encodeURIComponent(L.runner));
            L.cfg = r.ok ? await r.json() : {};
        } catch (_) { L.cfg = {}; }
        L.mode = (L.cfg.enabled && L.cfg.mode === 'server') ? 'server' : 'browser';
        updateStrip();
    }
    async function loadLists() {
        let failed = '';
        try {
            const [rr, ru] = await Promise.all([fetch('/api/v1/repos'), fetch('/api/v1/runners')]);
            if (!rr.ok || !ru.ok) throw new Error('HTTP ' + (rr.ok ? ru.status : rr.status));
            L.repos = await rr.json(); const runners = await ru.json();
            L.runners = runners.runners || []; L.defaultRunner = runners.default || '';
        } catch (e) { failed = String(e && e.message || e); }
        if (failed) banner('lists-failed', { detail: failed });
        const rs = $('repo-select');
        rs.textContent = '';
        rs.appendChild(Object.assign(el('option', '', '1. Pick a repository…'), { value: '' }));
        rs.appendChild(Object.assign(el('option', '', '🌐 General (web)'), { value: GENERAL }));
        (Array.isArray(L.repos) ? L.repos : []).forEach(r => rs.appendChild(Object.assign(el('option', '', (r.title || r.repo_id) + ' (' + r.repo_id + ')'), { value: String(r.repo_id) })));
        if (!(L.repo === GENERAL || (L.repos || []).some(r => String(r.repo_id) === String(L.repo)))) { if (!failed) L.repo = ''; }
        rs.value = L.repo;
        const ru = $('runner-select');
        ru.textContent = '';
        ru.appendChild(Object.assign(el('option', '', 'Default (' + (L.defaultRunner || 'server') + ')'), { value: '' }));
        L.runners.forEach(x => { const o = Object.assign(el('option', '', (x.label || x.name) + (x.remote ? ' ☁' : '') + (x.configured ? '' : ' (not set up)')), { value: x.name }); o.disabled = !x.configured; o.title = x.configured ? '' : (x.error || 'not configured'); ru.appendChild(o); });
        if (L.runner && !(L.runners.find(x => x.name === L.runner && x.configured)) && !failed) { L.runner = ''; LS.set('runner', ''); }     // saved runner is gone or no longer configured
        ru.value = L.runner;
        await loadVoiceConfig();
        updateStrip();
    }
    function setWeb(v) { L.web = v; LS.set('listen.web', v); document.querySelectorAll('#web-chips button').forEach(b => b.setAttribute('aria-pressed', b.dataset.web === v ? 'true' : 'false')); }
    function setTheme(t) { document.documentElement.classList.toggle('dark', t === 'dark'); LS.set('listen.theme', t); }

    /* ---- wiring */
    function init() {
        try {
            setTheme(LS.get('listen.theme', 'dark'));
            setWeb(['auto', 'on', 'off'].indexOf(L.web) === -1 ? 'auto' : L.web);
            $('tts-toggle').checked = !!LS.get('listen.tts', false);
            $('sound-toggle').checked = LS.get('listen.sound', true) !== false;
            $('sound-toggle').addEventListener('change', safe('sound', () => { LS.set('listen.sound', $('sound-toggle').checked); if ($('sound-toggle').checked) cue('r'); }));
            const sessions = loadSessions();
            startSession();
            if (!sessions.length) saveSoon();
            $('toggle-btn').addEventListener('click', safe('toggle', toggle));
            $('theme-btn').addEventListener('click', safe('theme', () => setTheme(document.documentElement.classList.contains('dark') ? 'light' : 'dark')));
            $('tts-toggle').addEventListener('change', safe('tts', () => { LS.set('listen.tts', $('tts-toggle').checked); if (!$('tts-toggle').checked && root.speechSynthesis) root.speechSynthesis.cancel(); }));
            $('repo-select').addEventListener('change', safe('repo', () => { L.repo = $('repo-select').value; L.retryAt = 0; LS.set('listen.repo', L.repo); L.session.repo = L.repo; L.session.repoLabel = repoLabel(); if (L.repo) { clearBanner('no-repo'); clearBanner('repo-missing'); } updateStrip(); saveSoon(); }));
            $('runner-select').addEventListener('change', safe('runner', () => { L.retryAt = 0; setRunner($('runner-select').value); L.session.runner = runnerLabel(); ['runner', 'runner-unconfigured'].forEach(clearBanner); }));
            $('web-chips').addEventListener('click', safe('web', e => { const b = e.target.closest('button[data-web]'); if (b) setWeb(b.dataset.web); }));
            $('analyze-btn').addEventListener('click', safe('analyze', () => analyze('manual')));
            $('ask-form').addEventListener('submit', safe('ask', e => {
                e.preventDefault();
                const q = $('ask-input').value.trim(); if (!q) return;
                $('ask-input').value = '';
                const line = '[User asks]: ' + q;
                L.session.transcript.push({ ts: Date.now(), text: line }); L.pending += line + '\n'; renderTranscript(); analyze('manual');
            }));
            $('history-btn').addEventListener('click', safe('history', () => { const d = $('history-drawer'), open = d.classList.contains('hidden'); d.classList.toggle('hidden', !open); $('history-btn').setAttribute('aria-expanded', String(open)); if (open) renderHistory(); }));
            $('history-close').addEventListener('click', safe('history-close', () => { $('history-drawer').classList.add('hidden'); $('history-btn').setAttribute('aria-expanded', 'false'); }));
            $('export-btn').addEventListener('click', safe('export', () => download(L.session)));
            $('new-session-btn').addEventListener('click', safe('new', () => {
                if (L.inFlight) return toast('a', 'Wait for the running analysis to finish.');
                if (L.pending.trim() && L.repo) analyze('stop');
                saveSoon(); setTimeout(() => { startSession(); toast('c', 'New session started. The old one is in History.'); }, 50);
            }));
            document.addEventListener('keydown', safe('keydown', e => {
                const tag = (e.target && e.target.tagName || '').toLowerCase();
                if ((e.ctrlKey || e.metaKey) && e.shiftKey && (e.code === 'KeyL' || (e.key || '').toLowerCase() === 'l')) { e.preventDefault(); toggle(); return; }
                if (e.key === ' ' && !e.ctrlKey && !e.metaKey && !e.altKey && ['input', 'textarea', 'select', 'button', 'summary', 'a'].indexOf(tag) === -1 && !(e.target && e.target.isContentEditable)) { e.preventDefault(); toggle(); }
            }));
            window.addEventListener('offline', safe('offline', () => { setConn('offline'); banner('offline'); }));
            window.addEventListener('online', safe('online', () => {
                setConn('online'); clearBanner('offline'); clearBanner('server-unreachable'); L.retryAt = 0;
                if (L.listening && L.mode === 'browser' && !L.recog) { L.quickFails = 0; startRecognition(); }
                if (L.pending.trim()) analyze('retry');
            }));
            document.addEventListener('visibilitychange', safe('visibility', () => {
                if (document.hidden && L.listening && L.mode === 'browser') { clearTimeout(L.hiddenTimer); L.hiddenTimer = setTimeout(() => { if (document.hidden && L.listening) banner('tab-hidden'); }, 60000); }
                else { clearTimeout(L.hiddenTimer); clearBanner('tab-hidden'); if (L.listening && L.mode === 'browser' && !L.recog) startRecognition(); }
            }));
            root.addEventListener('beforeunload', () => { try { if (saveTimer) { clearTimeout(saveTimer); saveTimer = null; const all = loadSessions().filter(s => s.id !== L.session.id); all.unshift(L.session); all.length = Math.min(all.length, SESSION_CAP); LS.set('listen.sessions', all); } } catch (_) { /* best effort */ } });
            setInterval(safe('tick', maybeAnalyze), 2000);
            setListeningUI(false);
            renderAll();
            loadLists().then(() => { if (L.session) { L.session.repo = L.repo; L.session.repoLabel = repoLabel(); L.session.runner = runnerLabel(); } updateStrip(); }).catch(e => warn('lists', e));
            if (navigator.onLine === false) { setConn('offline'); banner('offline'); }
        } catch (e) { warn('init', e); }
    }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();

    return Object.assign({ start, stop, toggle, analyze, state: () => L }, pure);
});
