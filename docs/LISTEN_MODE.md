# Listen Mode (silent meeting assistant)

Open `/listen` (ear icon in the CodeAssist header). Listen Mode keeps hearing a discussion in the background, checkpoints it, and quietly prepares
**questions you could ask**, **responses** to questions raised, **pending actions** and **alerts**. It never speaks into the meeting.

## Start
1. Pick a repository (or **General (web)**). The runner and web mode (auto / on / off) are remembered.
2. Press **Start listening** (or Space, or `Ctrl/Cmd+Shift+L`). Allow the microphone when the browser asks.

While listening, a sticky **LISTENING** banner shows a pulsing dot, a live mic level and the elapsed time, and the tab title starts with a dot.
When off, the page shows **LISTENING IS OFF** in huge letters.

## How it works
- Speech-to-text follows `GET /api/v1/voice/config`: server mode (audio segments to your STT provider, see [VOICE_SETUP.md](VOICE_SETUP.md)) or the browser's
  speech recognition (Chrome / Edge). If server transcription fails, the page switches to browser speech and says so.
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

## Privacy
Audio goes only to the configured STT provider (server mode) or to the browser's own speech service (browser mode). The transcript and results are stored
in this browser's localStorage (`crag.listen.sessions`, last 20 sessions) and every analysis round is saved as a `listen_<session>` thread in the database.
Preferences use `crag.runner` (shared with the main page), `crag.listen.repo|web|theme|tts`, with the `crag_listen_prefs` cookie as a fallback.
