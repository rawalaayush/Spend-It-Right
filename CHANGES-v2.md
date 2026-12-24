# Spend It Right — v2 performance fix (urgent)

## Problem
Live app hung at "Asking the agents" for ~14 minutes on Streamlit Community
Cloud. Root cause: `core.build()` looped over ~98k posts slicing a pandas
DataFrame per post (17.7s on a fast VM, minutes on Cloud's weak shared CPU),
LightGBM default threading oversubscribed the 1-CPU container, and the app
recomputed Trend Scout/Auditor several times per plan.

## Timings (local VM, real data: 380 creators, 98,475 posts)
| Stage | Before | After |
|---|---|---|
| load | 0.12s | 0.09s |
| train_intel (incl. build) | 23.18s | 3.88s |
| — build() alone | 17.74s | 0.26s |
| trends() | 1.22s | 0.46s |
| audit() | 1.18s | 0.83s |
| candidates() | 2.74s | 0.33s (with cached agents) |
| plan() | 0.04s | 0.05s |
| **Cold first plan (app flow)** | **~27s** | **~5.7s** |
| Warm re-plan (chat budget cut) | — | 0.3s (AppTest) |

On Streamlit Cloud expect the cold first plan to be slower than local
(weaker CPU) but in the same order of magnitude — tens of seconds, not
minutes. Each stage now shows in a progress box, so you can see exactly
where it is. Later plans/chat are cached and fast.

## What changed (no model logic/results changed)
- `core.py` — `build()` vectorized with numpy sliding windows (verified
  bit-identical features/target vs old loop on 40 creators, max diff 0.0).
  LightGBM `num_threads=1` (faster here: 3.5s vs 6.3s; avoids OpenMP
  oversubscription stalls on Cloud). Rounds unchanged (400).
- `agents.py` — `trends()` builds one topic×week count matrix instead of
  ~300 repeated filter/value_counts (verified identical top-10 + values);
  `num_threads=1`. `tfidf()` counting via factorize+add.at; audit gaps via
  numpy (verified identical doubt/why, shift diff ~1e-15).
- `planner.py` — `candidates()`/`funnel()` accept precomputed
  `hot_topics`/`doubt_df` (optional; backtest unchanged and must not pass
  them for altered posts).
- `app.py` — data/models/agent outputs each cached once per app process
  (`st.cache_resource`); candidates/funnel/ablation reuse them (previously
  trends ran twice per plan, audit ran in every candidates/funnel/ablation
  call). `st.status` progress per stage instead of an indefinite spinner.
- `llm.py` — LLM HTTP timeout 60s → 30s (worst case per call).

## Tests (actually run)
- smoke_test.py PASSED: default plan 5 creators / 8 posts / ₹10,00,000 /
  expected 4,423,905, all limits ✓; ₹6,00,000 plan 9 / 18 / ₹6,00,000 /
  expected 2,002,924 ✓; gaming funnel diagnostic, no crash.
- Streamlit AppTest: initial load OK; Make plan 6.0s cold, metrics
  ₹10,00,000 / 5 / 8 / 44.2L; chat "Cut the budget to ₹6,00,000" 0.3s warm,
  ₹6,00,000 / 9 / 18 / 20.0L; zero exceptions.
- evaluate.py (tuning): later-posts MAE 0.9274 vs 0.9313 baseline,
  CI [-0.0014, 0.0098], coverage 78.3%; unseen MAE 0.8867 vs 0.9073,
  CI [0.0022, 0.0391], coverage 79.4% — identical to before this fix.

## Your steps
1. Unzip `spend-it-right-updated-v2.zip`, upload the 5 files to GitHub
   (replace existing: app.py, agents.py, core.py, planner.py, llm.py).
   CHANGES-v2.md is just notes — uploading it is optional.
2. Streamlit Cloud: app ⋮ menu → Reboot app (or it redeploys on push).
3. Open app, click Make plan. You should see stage-by-stage progress
   (loading → training → agents → scoring → settling → planner) and a
   plan in well under a minute cold; chat changes after that are ~instant.
4. Check footer: Gemini provider + tokens > 0 confirms the key works.
   If a stage ever stalls, the progress box shows which one — screenshot it.
