# Decisions log

Track architecture/stack choices here as they're made, with the date and the reason.

| Date | Decision | Why |
|------|----------|-----|
| 2026-08-22 | Platform (web/mobile/desktop) not yet chosen | Starting with folder structure and requirements before picking tech |
| 2026-11-13 | The restart (`research/nlu_baseline`) is the existing system; the v1 app (React/Express, 2026-06/07) is history | The v1 source is no longer on disk (the old folder was reset to reports and one archived dataset). Chosen by the owner |
| 2026-11-13 | Application stack: a Python core package in `src/fintalk`, standard library only (SQLite ledger, deterministic queries and corrections), driven from a CLI and a pytest suite. A thin local HTTP API and a minimal React/Vite page come only after the core is tested | CLI-first keeps the engine testable without a UI; one language shared with the research code. Chosen by the owner |
| 2026-11-13 | Creation NLU in the app is pluggable; the current default is the frozen rule extractor v1.2 (`research/nlu_baseline/rules_v12.py`). **Not a decided NLU strategy**: Area 5 stays open until the held-out comparison is read | The pre-registered rule has not been met by any candidate yet |
| 2026-12-05 | Interface: a React/Vite page in `web/` served by a standard-library HTTP API (`src/fintalk/web.py`), local only. Optional microphone through faster-whisper `base` on this computer; the transcript is shown for checking and never sent automatically. Chosen by the owner | The core was tested; a demonstrable interface was needed. `av` is pinned below 17 because faster-whisper 1.2.1 fails with newer releases |
| 2026-11-13 | Creation NLU: rule extractor v1.2 is the app's extractor. No learned layer (embedding classifier C2, Qwen2.5 scorer C3) is added. **Adopted by the owner on 2026-11-13** | Held-out comparison EXP-10: v1.2 met the pre-registered rule against v1 on both frozen sets (0 unsafe, more fixed than broken); C2 and C3 changed nothing for the better. Revisit when there is labelled data written by people, or a much larger training set |
