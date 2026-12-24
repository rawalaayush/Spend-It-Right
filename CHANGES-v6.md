# v6 — Validation page with baselines (tuning window only)

## What to upload
Unzip and upload these files to the GitHub repo (replace existing, add new):
`app.py`, `README.md`, `smoke_test.py` (changed) and `validation.py`,
`llm_baseline.py`, `validation_results.json` (new — the JSON is what the
deployed 📊 Validation tab reads, so it must be committed).
Then reboot the Streamlit app, Make plan, open the **📊 Validation** tab.

Regenerate results any time with `python validation.py` (~76s locally).
**Final test warning:** everything here is the tuning window. The final
test (`evaluate.py --final`, `backtest.py`, and the 200-post LLM baseline
via `llm_baseline.py --final-after-freeze`) runs **once, after the Day-12
freeze** — never tune on it.

## Headline numbers (tuning window 2026-08-03 → 2026-09-28)
Data: 380 creators, 98,475 posts, all 380 with 40+ posts and 12+ month
span, all 5 price bands present, 38 unseen creators, seed 42.

- **Influencer Intel** — later posts MAE **0.9274 vs usual baseline 0.9313**
  (improvement CI [-0.0014, 0.0098] — includes 0, **not a clear win yet**);
  unseen creators **0.8867 vs 0.9073** (CI [0.0022, 0.0391] — clear win).
  80% range coverage 78.3% / 79.4% (target 75–85% ✓), width 2.19 / 2.20
  vs baseline 2.29 (narrower ✓).
- **Trend Scout** — **4.2/10** top-10 hits vs last-month **0.2/10** and
  random **2/10** over 5 forecast dates (per date 3, 5, 3, 4, 6).
  Clear win over both baselines. ✅
- **Campaign Auditor** — catches **4.5/10** planted problems vs jump rule
  **2.0/10** (20 draws). By type: topic-shift 3.0/4 (jump 0.9), gap
  0.95/3 (jump 0.4), spike 0.55/3 (jump 0.7 — **worse than baseline on
  spikes**). Beats the baseline overall but below the 6/10 full-marks bar.
- **Spending plan** (5 tuning dates, earned views): full team
  **15,52,56,132** vs most-followed **6,31,68,608** (crushes it, +146%)
  but vs planner baseline (usual views, no agents) **17,04,59,667**
  (**loses by 8.9%**). Without Trend 15,35,84,045, without Auditor
  15,41,12,662 (each agent helps a little), without Intel 16,60,99,778
  (Intel's plans earned less on these dates — viral outliers; reported,
  not hidden).
- **Prompted-LLM baseline: PENDING.** 200 final-test posts (100 seen +
  100 unseen, seed 42), prompt saved in `validation_results.json` and
  `llm_baseline.py`; runs after freeze with a Gemini key. Not fabricated.

## How it works
- `validation.py` computes everything on the tuning window only — every
  outcome window ends on/before the final-test start (2026-09-28);
  auditor histories are truncated before that date; Intel model retrained
  per spending-plan date on data available then; LLM settle excluded.
- App tab reads `validation_results.json` instantly (no compute on load):
  verdict cards (✅/〰️/❌ honest), model-vs-baseline tables, coverage,
  trend hits, auditor by type, spending totals, data/method/leakage note,
  pending LLM baseline, tuning-only disclaimer. Indian formatting.
- `llm_baseline.py` dry-run prints the plan; `--final-after-freeze` +
  key actually runs it and saves model, prompt and all 200 answers.

## Tests
- `python validation.py` — ran in 75.6s, numbers above.
- `python llm_baseline.py` — dry run prints PENDING plan (no final posts touched).
- `smoke_test.py` — PASSED (incl. new validation-JSON sanity asserts);
  default plan 6 creators/10 posts/₹10,00,000/42.4L, all limits ✓.
- Streamlit AppTest — Make plan ~12s cold local, Validation tab renders
  all 4 tables + verdict cards, zero exceptions.
