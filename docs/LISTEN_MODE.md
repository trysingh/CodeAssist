# Listen Mode (silent meeting assistant)

Open `/listen` (ear icon in the CodeAssist header). Listen Mode keeps hearing a discussion in the background, checkpoints it, and quietly prepares
**questions you could ask**, **responses** to questions raised, **pending actions** and **alerts**. It never speaks into the meeting.

## Getting started (two steps)
1. **What should I listen for?** Tap **General (web)** or one of your repositories (a search box appears with more than 6). The choice is remembered and shows as a chip (folder name) you can tap to change.
2. Tap the big round **mic** (or press Space, or `Ctrl/Cmd+Shift+L`) and allow the microphone when the browser asks. An optional **+ Add topic** link under the mic helps spot off-topic chatter.

Everything else works from defaults and remembered choices. The page shows only what the current state needs (`data-state` on the page: setup, ready, listening, active, paused, error):
while off it says **LISTENING IS OFF**; while listening it shows a pulsing indicator driven by the mic level, the elapsed time and the last lines heard as a live caption; the status pill in the header shows
LISTENING / OFF / PAUSED / ANALYZING with seconds. **Alerts**, **Questions to ask**, **Prepared responses** and **Pending actions** appear only when they have something. A **Show full transcript** line appears once there is speech.
A bar at the bottom (a floating Stop button on phones) has **Type a question...** and an **Analyze now** icon.

**Where things live.** Header icons: **History** (Timeline of checkpoints, analysis rounds, earlier sessions, New session, Export), **Settings** (gear) and **Theme**. The (i) next to the status pill shows repository, AI engine,
microphone, last checkpoint, connection, attention and calls this hour; warnings (offline, 80 % of the hourly cap, microphone not available, off-topic) also show as chips beside the pill.
**Settings** has collapsed groups, each with a one-line help and its current value: *Answer from*, *AI engine*, *Web search* (auto / on / off), *Microphone*, *Sounds*, *Read aloud* (voice, speed, Test voice),
*Attention & limits*, *Notifications*, *Theme*. **AI engine** also has **Answer depth** (the chat page's token mode, stored in the same `crag.tokenMode`, so a choice on either page shows on the other): *Auto (recommended)* is quick (lean) for automatic checkpoints
and thorough (normal) when you press **Analyze now** or type a question, and always thorough on local runners; *Quick* = fewer tokens and shorter searches; *Thorough* = deeper repo searches and more tokens per call.
Choosing Thorough on a remote runner shows a note that each automatic checkpoint uses more tokens (the hourly call limit still applies). The (i) details show the depth, and each prepared response and History round carries a small
"quick" / "thorough" chip (the mode the server actually used, returned as `token_mode` by `POST /api/v1/listen/analyze`). It is a right-hand drawer on desktop and a full-height sheet on phones; Esc closes it and the groups you opened are remembered (`crag.listen.ui`).
The page's layout does not depend on the Tailwind or icon CDNs, so it also works on an offline LAN (icons fall back to text symbols).

## How it works
- Speech-to-text follows `GET /api/v1/voice/config`: server mode (audio segments to your STT provider, see [VOICE_SETUP.md](VOICE_SETUP.md)) or the browser's
  speech recognition (Chrome / Edge). If the server answers that speech-to-text is unavailable, the page switches to browser speech and says so (a network problem does not switch: see Network resilience).
- A checkpoint (`POST /api/v1/listen/analyze`) runs after about 25 s of new speech (120+ characters), at once when a question is heard
  ("?" or who / what / why / how / when / where / can / could / should / is / are / do / does / kya / kaise / kyun), or when you press **Analyze now**
  or type in **Ask about...**. One runs at a time; the transcript keeps growing locally if a call fails and is sent with the next attempt.
- The model replies with JSON (`summary`, `questions`, `responses`, `actions`, `alert`); a non-JSON reply is still shown as an "Assistant note".

## Colour legend (Okabe-Ito, colour-blind safe; every card also has an icon, a text label and a border pattern)
| Section | Colour | Icon | Border |
|---|---|---|---|
| QUESTION (ask the room) | blue | ? | solid |
| RESPONSE (prepared answer) | bluish green | check / reply | dashed |
| ACTION (pending) | orange | clipboard | double |
| ALERT / ISSUE | vermillion | triangle | dotted |
| CHECKPOINT | grey | flag | thin |

Panels collapse; each has a count. **History** (one click) lists this session's analysis rounds and earlier sessions; **Export .md** downloads a session.

## Keyboard
`Space` (when not typing) and `Ctrl/Cmd+Shift+L`: start / stop. Cards have Copy, Mark done (actions) and Read aloud; the **Read aloud** toggle reads new questions and alerts automatically (off by default).
`Esc` or `Ctrl/Cmd+Shift+S`: stop reading aloud (only while something is being read; the "Are you still there?" dialog keeps its own keys).

## Reading aloud
New questions and alerts (toggle **Read aloud**) and the **Read aloud** button on any card are spoken through the browser's voice. Auto-read items queue up instead of cutting each other off, and alerts jump ahead of questions. A card's own button interrupts and plays that card now (the queue continues after it); pressing it again says **Stop reading**.

While something is read, a sticky **Now reading** bar at the bottom shows the card type, a short title, progress ("chunk 2/5"), "+2 queued", and the buttons **Stop** (clears the queue), **Pause / Resume** and **Skip** (next item); the card being read gets an outline. Long text is spoken as sentence chunks of up to about 200 characters (this also avoids Chrome cutting long speech off after ~15 s and makes Stop immediate); at most about 3000 characters are spoken, then "and more on screen". On Android, where pausing speech is unreliable, Pause stops and Resume restarts the current chunk.

Reading also stops on: Read aloud switched off, Stop listening / PAUSED, a new session, and leaving the page. Switching tabs does not stop it. Using these controls counts as presence for the attention guard.

**What is said.** Only the spoken copy is tidied; the screen text is unchanged. Links become "link to GitHub, repo-name" / "links to GitHub and MDN" / "3 links" (never paths or query strings; `[label](url)` speaks the label; localhost and IPs are "a local link"), emails "email to <domain>", fenced code "code block omitted, see screen", file names "listen J S file", long hashes and UUIDs "an ID", markdown marks and emoji are dropped, lists become sentences, and `&`, `e.g.`, `->`, `>=`, `~5`, `50%`, `2x`, `v1.2.3`, `2026-11-27`, `₹1,20,000` and `$5` are spoken out. Each item starts with its kind: "Question to ask", "Alert", "Prepared response on <topic>", "Action for <owner>".

**No feedback into the transcript.** While reading (and for 800 ms after), browser-speech results that mostly match the spoken text (60 % of the words) are ignored, and in server mode audio segments captured meanwhile are not sent. The cost: something you say while the voice is reading, and that repeats its words, can be dropped.

**Voice settings** (Settings > Read aloud): voice list (default: a local English India, UK or US voice) and speed 0.8 to 1.4, with **Test voice**. Saved as `crag.listen.voice` (`{name, rate}`).

## Choosing a microphone
The **Microphone** list (Settings > Microphone) offers *System default* plus every input the browser reports (names appear after the first time you allow the microphone). The choice is remembered (`crag.listen.mic`, matched by device id, then by exact name when the browser changed the id). If the saved microphone is not found, Listen Mode uses the system default and shows a warning with **Choose microphone**.
- Changing it while listening switches the input without stopping the session; the partly recorded segment is sent first and the transcript and panels are untouched.
- If the active microphone is unplugged, a red "Microphone disconnected" banner appears (**Choose microphone** / **Retry microphone**); after about 2 s Listen Mode tries the system default if another input exists.
- **Browser speech mode limitation:** the Web Speech API cannot choose a device. It always listens to the browser's default microphone; only the level meter follows your pick. To transcribe from the chosen microphone use server speech (STT), or change the microphone in the browser's site settings (mic icon in the address bar).

## Phones and other devices (Android / iPhone / another PC)
Browsers expose the microphone only on **https** or **localhost**. Opened as `http://192.168.x.x:<port>/listen`, Chrome hides it entirely
(`navigator.mediaDevices` is undefined, so the page shows "Microphone unavailable: page opened over http"); the Android app permission does not help.
Fixes, best first:
1. **Tailscale:** `tailscale serve --bg <port>` -> `https://<machine>.<tailnet>.ts.net/listen`, real certificate, nothing to install on the phone.
2. **mkcert:** certificates in `certs/` (see docs/VOICE_SETUP.md); install mkcert's `rootCA.pem` on the phone
   (Settings > Security > Encryption & credentials > Install a certificate > CA certificate). If a gateway / reverse proxy fronts the app,
   terminate TLS there (or point it at the https port), otherwise the phone still sees http.
3. **Quick test only:** Android Chrome `chrome://flags/#unsafely-treat-insecure-origin-as-secure`, add `http://<pc-ip>:<port>`, Relaunch.

## Error banners
A red banner stays at the top until fixed or dismissed, with a button for the fix, and is also logged under Alerts / issues.

| Banner | Fix |
|---|---|
| Microphone blocked / lost | Allow the mic in the browser's site settings, then **Retry microphone** |
| No speech recognition | Use Chrome / Edge, or configure STT and **Use server speech** |
| Speech recognition keeps stopping / lost network | **Restart listening** |
| You are offline | Nothing to do: analysis resumes when the network returns |
| Choose a repository first | **Choose repository** |
| Runner problem / not set up | **Switch to default runner** or **Change runner** |
| Model quota (402) / sign-in (401) / timeout (504) / unreachable (503) | **Change runner** or **Retry** |
| Tab in the background (browser mode) | Return to the tab; some browsers pause recognition |

## Attention guard
Listen Mode should not run forever on an unattended room, or spend model calls on small talk. The guard (Settings > "Attention & limits") has four parts.

**"Are you still there?"** A large dialog (focus on the button; Space / Enter / any key or a click confirms) with a 60 s countdown, a sound, and a system notification when the tab is in the background
(only after you press "Enable notifications" in the panel; the browser asks on that click, never by itself). It appears when, while listening:

| Rule | Default | Choices |
|---|---|---|
| No interaction while on topic | 15 min | 5 / 10 / 15 / 30 / off |
| No interaction while off-topic | 5 min | 2 / 5 / 10 / off |
| Tab hidden AND no interaction for that long | 2 min | 1 / 2 / 5 / off |
| Total listening time since the last confirmation | 90 min | 30 / 60 / 90 / 120 / off |

Interaction = pointer, keys, wheel, touch, scrolling the page, focus, clicks / selects (card actions and panels included). "I'm here" resets all timers and logs "Confirmed presence" in History > Timeline.

**PAUSED vs OFF.** No answer in 60 s (or "Pause now") really stops the microphone, speech recognition and analysis, but keeps the session. The page shows an amber "PAUSED — no response" with a pause icon, the tab title
becomes "⏸ Paused — Listen Mode", and one big **Resume listening** button (also Space / Ctrl+Shift+L) continues the same session. History > Timeline logs "Paused hh:mm–hh:mm (no response)". OFF (grey/black "LISTENING IS OFF") means you stopped it yourself.

**Off-topic chatter.** Type an optional *Meeting topic* (kept per session, last value remembered); it is sent with each analysis. The model also returns `on_topic` and `relevance` (0..1). After 3 consecutive rounds that are
off-topic or below the sensitivity threshold (low 0.2 / med 0.35 / high 0.5) the chip "Off-topic chatter — analysis slowed" appears: checkpoints every 120 s instead of 25 s, a heard question no longer triggers an immediate one, and
questions / responses / actions of those rounds are dropped (checkpoint and alerts are kept). One on-topic round ends it ("Back on topic"). Independently, auto-analysis is skipped while the new text has fewer than 12
meaningful words (fillers like um, uh, ok, yeah, hmm, haan, accha, theek do not count). "Analyze now" and typed questions always run.

**Hard limit.** At most 60 model calls in any rolling hour (30 / 60 / 120 / off): a warning at 80 %; at 100 % automatic analysis stops (listening continues) with "Hourly analysis limit reached" and the buttons **Raise limit** and
**Analyze now** (manual still works). The details popover (i) shows "Attention: active / idle 3m / hidden 1m / paused" and "Calls: n/60 this hour". Settings are one JSON preference, `crag.listen.attention`.

**Android / Pixel note.** Chrome stops the microphone when the screen locks or the app is backgrounded. On return the page checks whether listening really continued; if not, a banner "Listening was interrupted" with **Resume listening**
appears and the gap is logged in History > Timeline.

**Why.** An open microphone in an empty room keeps transcribing whatever it hears (including other people's private conversations) and keeps calling the model. Stopping after a short, explicit question limits both the privacy exposure
and the cost; nothing is stopped while someone is clearly using the page.

## Network resilience (uneven mobile networks)
Listen Mode keeps working when the connection comes and goes; nothing you said is lost and no model call is repeated.
- **Analysis runs as a background job.** `POST /api/v1/listen/jobs` (the `analyze` fields + a client-generated `client_job_id`, `[A-Za-z0-9_-]{8,64}`) answers 202 `{job_id, status: "running"}` at once;
  the page then polls `GET /api/v1/listen/jobs/{job_id}` (every 1.5 s growing to 4 s) for `{status: running | done | error, analysis, token_mode, error: {status, detail, kind}}`.
  A retried create with the same `client_job_id` returns the existing job, so a lost response never starts a second model call; a different job while one runs for the session answers 409 with the running `job_id` (the page attaches to it).
  Errors map like `/analyze` (quota 402, auth 401, timeout 504, unavailable 503, repository 404, anything else 500). Jobs live in server memory (30 min after they finish, at most 200, oldest finished first). `POST /api/v1/listen/analyze` still works unchanged.
- **Polling never fails the analysis.** Network errors and timeouts while polling only slow it down (2 s doubling to 15 s, "reconnecting..." next to the Analyzing timer); the "Model timed out" banner appears only after the runner timeout + 90 s, and the text is put back for the next attempt.
- **Reload, Android tab kill, coming back online.** The running job (`job_id`, `client_job_id`, the text sent) is saved with the session; after a reload the page polls it again and applies the result. If the server no longer has it (404), the text is analysed again. Unanalysed text (`pending`, overlap, question flag) is saved too and restored; a session with unanalysed text or a running job is continued on load (within 12 h).
- **Server speech-to-text uploads are queued.** Each clip is saved in IndexedDB (`crag-listen` / `segments`; memory only if IndexedDB is unavailable), sent in order with a 30 s timeout and retried with backoff (2 s to 30 s) on a network error, timeout, 5xx or 429. Audio is never dropped and the page does **not** switch to browser speech on a network problem, only when the server answers that speech-to-text is unavailable.
  Up to 60 clips / about 30 MB are kept (the oldest are dropped, chip "Audio backlog full - oldest speech dropped"). Transcripts are inserted in capture order, at their capture time, with a small "(delayed)" marker; the queue survives a reload and the chip "n speech clips waiting" shows while clips are stuck.
- **Browser speech mode, network gone.** If `GET /api/v1/voice/config` lists server providers, the page records locally with the same segmenter (at most 2 minutes, then the chip "Offline buffer full"), stops when the server is reachable again (checked with `GET /api/v1/listen/ping`), resumes the browser recognition and lets the queue transcribe the clips ("(recovered)"). Without a server provider a banner says speech during the outage can't be captured.
- **Connection quality.** Every listen request is a sample; over the last 60 s the page shows a chip next to the status pill (icon + text) only when it is not good: *Slow connection* (median 1.5 s or more, or a request over 8 s), *Unstable connection* (2 or more failures, or 30 % of at least 3 requests) or *No connection* (offline, or the last 3 requests failed). The (i) details always show it. While listening and idle a `ping` runs every 30 s.

## Privacy
Audio goes only to the configured STT provider (server mode) or to the browser's own speech service (browser mode). The transcript and results are stored
in this browser's localStorage (`crag.listen.sessions`, last 20 sessions) and every analysis round is saved as a `listen_<session>` thread in the database.
Unanalysed text and the running analysis job are saved with the session; queued speech clips are kept in IndexedDB (`crag-listen`) until they are transcribed.
Preferences use `crag.runner` (shared with the main page), `crag.listen.repo|web|theme|tts|attention|voice`, with the `crag_listen_prefs` cookie as a fallback. The meeting topic is also sent to the model with each analysis.
