# Upgrading from v2 (single-file `clipper.py`) to v3

Everything v2 accepted still works: every command-line flag and every `IN_*` variable of the old workflow
(`--url --mode --niche --num-clips --clip-len --start --end --layout --facecam --cam-size --game-fit --captions --hook
--language --whisper-model --quality --resolution --fps --snap --focus --segment-minutes --live-max-minutes
--auto-continue --chain-index`) keeps its meaning, and `COHERE_API_KEY`, `YT_COOKIES`, `PROXY_URL` and the Telegram secrets
are read the same way. The old `crop` layout is now called `letterbox` (the old name is accepted).

## What changed

| Area | v2 | v3 |
|---|---|---|
| Layout | 4:5 letterbox, ~40 % of the screen unused | full 9:16 layouts; podcast/IRL switch solo/duo/wide per shot, other niches choose per clip |
| Gameplay reframe | static centre crop | virtual camera that follows the action (dead zones, smoothing, speed limit) |
| Facecam | found once from the first clip | found per run from the picture (edges + face), refined to the exact box, tracked, painted out of the gameplay panel |
| Faces | Haar cascade | YuNet + MediaPipe Face Landmarker ensemble, multi-face tracking, head-safe framing, active-speaker detection, smoothed solo follow and subject-switch cross-dissolves |
| Hype detection | audio loudness in fixed windows | audio (baseline-relative, pitch, laughter, optional YAMNet) + lag-corrected chat + YouTube replays + transcript + motion, fused per niche; adaptive clip boundaries snapped to pauses |
| AI | Cohere only | Cohere, Anthropic, OpenAI, Gemini, Groq, OpenRouter, Ollama, any OpenAI-compatible endpoint; works offline too |
| Captions | one style, 78 % height (under the app UI) | six styles, platform safe zones, emphasis words, RTL/Indic text, hook for the first seconds only |
| Editing | none | zoom punch / push / shake, jump cuts, sfx, music ducking, grade, sharpening, progress bar, handle / logo |
| Audio | single-pass loudnorm | EQ + compression + two-pass loudnorm + limiter, profanity mask or bleep |
| Pipeline | sequential, many re-encodes | one decode → threaded compositor → one encode, cached analysis, hardware encoders when present |
| Outputs | mp4 | mp4 + cover jpg + .txt (title/tags/description) + `moments.json` + `report.html` + `manifest.csv/json` |
| Modes | auto / vod / live | + analyze, rerender, preview, selftest, doctor, `--exact` |
| Code | 1 file, ~1300 lines | `streamclip/` package (about 7k lines), 120 fast tests plus 4 end-to-end tests |

## Camera behaviour added in this build
- Podcast / IRL with `layout=auto` (also `talk` and `duo`) now adapts inside each clip: one visible face fills the vertical canvas; two simultaneous faces use stacked top/bottom panels; no-face sections fall back to motion-aware framing.
- Solo speaker changes use a short crop cross-dissolve, with smoothed face-follow paths. Automatic webcam-overlay detection is bypassed for podcast/IRL so ordinary camera shots are not mistaken for game facecams.
- Gaming auto mode uses facecam + action-following gameplay when a webcam is detected; in-game character faces no longer trigger a talking-head crop.

## Transcription and guided UI updates
- The browser-based Guided Studio (`ui.py`) reveals only the chosen niche panel after the source link and niche are set; shared controls remain visible. It can dispatch the existing workflow without renaming its inputs.
- `speech_engine=auto` prefers Deepgram Nova-3 for an explicit supported language (including `ur` and `hi`), then Cohere for a supported language, then local faster-whisper. Unknown/mixed language stays on Whisper. Provider errors fall back to Whisper.
- MediaPipe is installed separately from the base requirements to avoid bringing in a second GUI OpenCV wheel. Its task model is cached in `work/models`; YuNet and Haar remain the fallback.
- FFmpeg remains the primary compositor/renderer. HandBrakeCLI is an optional post-render encode. Shutter Encoder is an FFmpeg-based desktop wrapper, and Audacity is an audio editor; neither replaces the automated pipeline.

## Things to know
- It is a package now. Upload the whole folder to GitHub, or use the one-file build (`dist/clipper.py`, see README).
- The workflow form has the same 25-input limit as before; rarely used options go in the **extra** box as `key=value`. The Guided Studio UI hides the irrelevant niche panels client-side.
- Cloud ASR requires provider secrets such as `DEEPGRAM_API_KEY` or `COHERE_API_KEY`; it is optional and local Whisper remains the fallback.
- Clips are 1080×1920 (was 1080×1350). `resolution = 1440` gives 1440×2560.
- `clipper.toml` (see `clipper.example.toml`) lets you keep your preferred settings in the repo.


## 3.0.1 — YouTube audio language fix

- Added `audio_language` independently of ASR `language`; defaults to `en`.
- YouTube format selection now strictly filters the chosen audio language and supports regional English variants.
- Retries `player_client=all` when default clients omit the requested language.
- Rejects known mismatched audio metadata and fails clearly rather than silently choosing a different dub.
- Added Guided Studio control and GitHub Actions `extra` wiring (`audio_language=en`).
