# v11 — Go-to-top fix + first-plan speed (changed files only)

Base: v10 (theme toggle). Everything not listed stays as-is in the repo
(data/ incl. posts.csv, validation_results.json, .streamlit/, planner.py,
agents.py, llm.py, …). No model/logic/number changes.

## Upload manifest

| File in zip | Put it in | Size |
|---|---|---|
| `app.py` | repo root (replace) | ~50 KB |
| `core.py` | repo root (replace) | ~15 KB |
| `requirements.txt` | repo root (replace) | <1 KB |
| `train_models.py` | repo root (new) | ~1 KB |
| `models/intel_q10.txt` | NEW `models/` folder | 616 KB |
| `models/intel_q50.txt` | NEW `models/` folder | 616 KB |
| `models/intel_q90.txt` | NEW `models/` folder | 616 KB |
| `models/caption_encoder.npz` | NEW `models/` folder | 938 KB |
| `models/intel_meta.json` | NEW `models/` folder | 2 KB |
| `CHANGES-v11.md` | repo root (notes) | — |

Creating the `models/` folder on GitHub: **Add file → Upload files** and
drag the whole `models` folder in (GitHub keeps the folder), or
**Add file → Create new file**, type `models/intel_meta.json` (the `/`
creates the folder) and paste that file, then upload the other four into
the folder. The binary `.npz` must go via Upload files, not paste.
Then reboot the Streamlit app.

⚠️ If `models/` is not uploaded the app still works — it detects the
missing artifacts and trains from scratch like before (~45s first plan).
Upload it to get the speed.

## 1. Go-to-top that works on Streamlit Cloud

v9/v10 showed the ⬆ button only after scrolling, via a component iframe
script reaching into the parent page. That does not run on Streamlit
Cloud, so the button never appeared there (live check 2026-12-25), and
the zero-height iframe rendered as a blank pale rectangle on the page.

Now: a plain always-visible fixed-position anchor link (`⬆`, bottom-right
below 🤖 Ask AI) pointing at the hero banner (`#top`), with CSS
smooth-scroll. No script, nothing to block. The blank rectangle is gone
with the iframe. Verified locally in Chromium: button visible before and
after scrolling, click returns to the top (hero banner in view), both
themes.

## 2. First plan: ~45s → a few seconds

Profiled cold first plan (local): data load 0.1s, **Intel training
30.0s** (LightGBM quantile ×3 = 21.0s, caption TF-IDF/SVD fit 2.8s,
feature build 4.8s), Trend Scout + Auditor 1.3s, candidate scoring 1.6s.
On Streamlit Cloud the same training made the first plan 45.1s.

Fix: ship the trained model. `train_models.py` runs the exact
`train_intel()` call the app used to make at runtime and writes
`models/` (3 LightGBM boosters + caption encoder + `intel_meta.json`,
2.8 MB total). The app loads those in ~0.04s instead of training.
`intel_meta.json` records variant/features/data fingerprint (rows, max
date, creators, upto date); if artifacts are missing or mismatch the
data on disk, the app falls back to training — never wrong numbers,
just slow. Regenerate after any data/model change:
`python train_models.py` and re-upload `models/`.

`requirements.txt` now pins `lightgbm>=4,<5` (artifacts were trained
with 4.7.0; model text format is stable across 4.x).

Verified unchanged: artifact predictions are bit-identical to a freshly
trained model (max diff 0.0 on 5,000 posts, same widen 0.0957, encoder
round-trip diff 0.0). Default plan still 5 creators / 8 posts /
₹10,00,000 / 46.4L expected; validation numbers untouched.

Timings (local, cold): AppTest load 2.5s, Make plan 3.4s (was ~32s);
Chromium page load 3.7s, plan rendered 4.4s after click. Streamlit
Cloud CPU is slower, so expect roughly 5–10s first plan there instead
of 45.1s; later plans/questions remain cached and fast.

## Tests

- Artifact vs fresh training: predictions identical (above).
- AppTest: load + Make plan, 0 exceptions, metrics 5/8/₹10,00,000/46.4L.
- Playwright/Chromium screenshots light + dark + scrolled: ⬆ visible,
  click returns to top, no blank rectangles, contrast fine.
- `smoke_test.py` PASSED (default + ₹6L plans, ablations, validation
  JSON sane).

Note: presentation/video screenshots predate v9–v11 UI and v8 numbers —
regenerate before submitting. README was not updated in this build;
`train_models.py` docstring + this file document the artifacts.
