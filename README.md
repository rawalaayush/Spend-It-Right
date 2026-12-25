# Spend It Right — Team PunkkX

**Live prototype:** https://punkkx.streamlit.app/
**Team:** Aayush Rawal · Rohit Kumar · Anuj Yadav · Sahil Anand
**Challenge:** EnCode × Live2.ai "Spend It Right"

Given a campaign brief and a fixed budget, which creators should a brand
back, how much should each get, and what result should the brand expect?
Spend It Right answers with evidence, not follower counts — and a human
approves the plan before any money is spent.

## How it works

Three agents feed a planner; an LLM reads the brief, settles agent
disagreements with a recorded reason, and answers the manager's questions.
The LLM never invents numbers — every figure comes from the models below
and answers are checked against the planner's facts. Token use and cost
per plan are shown in the app footer.

- **Trend Scout** (`agents.trends`) — LightGBM time-series forecast of
  hashtag growth over the next 4 weeks, trained only on windows ending
  before the plan date.
- **Influencer Intel** (`core.train_intel`) — trained LightGBM quantile
  model predicting log views vs the creator's usual (median of the latest
  10 allowed posts), with a calibrated 80% low–high range. Features:
  posting history + caption signals (caption stats, keyword groups,
  TF-IDF/SVD topics of the target caption, known at publish time) + the
  creator's recent-caption profile. At plan time the future sponsored
  caption is unknown, so the planner feeds the recent-caption profile as
  a proxy — a documented train/serve difference, tested as-is. TF-IDF/SVD
  is fitted only on training-window captions of seen creators. Prompting
  an LLM does not count as this model. Trained artifacts ship in `models/`
  (regenerate with `python train_models.py`); the app loads them in
  well under a second and falls back to training if they are missing.
- **Campaign Auditor** (`agents.audit`) — spike / posting-gap /
  caption-shift anomaly scores per creator, with the raw evidence shown.
- **Planner** (`planner.plan`) — integer program maximising risk-adjusted
  expected views under the brief's limits: ≥4 creators, ≤3 posts each,
  ≤35% of budget per creator, ≤2 creators with 10L+ followers, rate-card
  prices only (₹5,000 / ₹12,000 / ₹40,000 / ₹1,20,000 / ₹3,00,000 per
  post). Trend boost and auditor discount are continuous (no cliffs) and
  their weights were tuned on the tuning period only
  (`tune_weights.py`, `tuning_results.json`). The plan shows the strongest
  rejected creators, why they lost, and what would change the decision.

## Data

- 770 YouTube creators, 153,051 posts (2009-04-14 to 2026-12-25), every
  creator with 40+ posts, 562 spanning 12+ months, all five price bands
  covered (101 / 131 / 196 / 181 / 161 creators).
- Collected 2026-12-23 (skincare/beauty, 380 creators) and 2026-12-25
  (gaming, tech, fitness, cooking, fashion, travel — 65 new creators
  each, 390 total) via the official YouTube Data API v3 (public
  channel/video metadata; ~4,675 quota units for the second run).
  Provenance: `data/provenance.json`. Names/handles from the API/RSS.
- Creator data is used only for this challenge. No creators were
  contacted; no sensitive attributes are inferred.
- Coverage now spans skincare/beauty, gaming, tech, fitness, cooking,
  fashion and travel; niches outside these are still under-covered.
  Topic matching therefore
  widens in disclosed tiers (`topics.py`): exact brief words → topic
  synonyms (fitness → gym/workout/yoga) → related topics, only as far as
  needed for a workable pool, with the exact-match count shown on screen
  and weak matches discounted in planner value. Avoid terms expand too
  (cure → medical claims/clinically proven; extreme dieting → crash
  diet). If even related topics cannot fill a plan, the app shows the
  full funnel and what data would fix it — never a bare failure. The
  proper fix for a new niche is collecting it (below); widened plans are
  labelled approximate, not presented as true niche creators.
- Other gaps: one follower snapshot, view counts as of the collection
  date, captions/titles only (no transcripts or thumbnails).
- Expanding coverage (needs a YouTube API key in the environment, never
  committed): `YT_KEY=... python collect_youtube.py --topics gaming,tech,fitness,cooking`
  — official Data API v3 only, merges/dedupes into `data/`, logs
  provenance to `data/provenance.json`. Then `python train_models.py`
  and `python validation.py` before rebooting the app. RSS feeds alone
  cannot do this (latest ~15 posts/channel, no 40-post/12-month
  history), and scraping YouTube would break the brief's rules, so
  neither is used for collection.
- Splits (seed 42): training before 2026-08-05, tuning 2026-08-05 to
  2026-09-30, final test 2026-09-30 to 2026-11-25; 77 creators (10%)
  held out as unseen. Features use only posts published ≥7 days before
  the prediction date; follower count is used for the rate card and the
  most-followed baseline only, never as a model input.

## Validation (tuning window, vs baselines)

All numbers below are tuning-window results. The final test is run once,
after freezing — it was never used for tuning.

| Agent | Result | Baseline |
|---|---|---|
| Influencer Intel (later posts) | MAE **0.943** | usual-result 0.963 — clear win, CI [0.0135, 0.0273] |
| Influencer Intel (unseen creators) | MAE **0.969** | usual-result 1.008 — clear win, CI [0.0149, 0.0643] |
| Intel 80% range | coverage 79.3% / 80.5%, width 2.95 / 3.07 | baseline width 3.15 |
| Trend Scout | **6.2/10** top-10 hits | last-month 2.2/10, random 2/10 |
| Campaign Auditor | **4.7/10** planted problems caught | jump rule 2.3/10 |
| Spending plan (5 tuning dates) | **15.40 Cr** earned views | most-followed 5.07 Cr, planner baseline 14.53 Cr |

Honest limitations, reported not hidden: on multi-topic data the
spending plan now beats both most-followed (~3x) and the simple planner
baseline (+6%) on tuning dates, but absolute Intel MAE rose vs the
skincare-only snapshot (harder, more varied creators) while still
clearly beating the usual-result baseline; the Auditor catches topic
shifts well (3.4/4) but spikes
poorly (0.55/3) and is below the 6/10 full-marks bar; auditor doubt is a
percentile rank, so some creators always score high — raw evidence is
shown alongside. The 200-post prompted-LLM baseline
(`llm_baseline.py --final-after-freeze`) runs once after the freeze.

Reproduce: `python validation.py` (~1–2 min, writes
`validation_results.json`, which the app's 📊 Validation tab reads).
Caption-feature variant comparison: `python caption_experiment.py`
(`caption_experiment_results.json`).

## Run it

```bash
pip install -r requirements.txt
bash run_all.sh        # tuning scores + smoke test (never the final window)
streamlit run app.py
```

`evaluate.py` reports tuning-window scores. `evaluate.py --final` and
`backtest.py` use the final test window: run only once, after freezing.

## LLM key

The app works without a key (rule-based fallback, labelled in the UI),
but the brief requires a real LLM. A free Gemini key works:
https://aistudio.google.com/apikey — then on Streamlit Cloud add to
Settings → Secrets exactly `GEMINI_API_KEY = "your-key"`, save and
reboot. Locally: `export GEMINI_API_KEY=...`. `GROQ_API_KEY` and
`ANTHROPIC_API_KEY` are also supported. **Never commit a key to this
repo** (`.gitignore` blocks secrets files).

## Repository layout

- `app.py` — Streamlit UI (plan, agents, disagreements, rejected,
  ablation, validation, Ask-AI chat, dark/light themes)
- `agents.py`, `core.py`, `planner.py`, `llm.py`, `topics.py` — agents,
  features/model, optimiser, LLM layer, topic taxonomy/widening
- `evaluate.py`, `validation.py`, `backtest.py`, `tune_weights.py`,
  `caption_experiment.py`, `llm_baseline.py` — scoring and experiments
  (+ their `*_results.json`)
- `collect_youtube.py`, `train_models.py`, `smoke_test.py`, `run_all.sh`
- `data/` — creators.csv, posts.csv · `models/` — trained Intel artifacts

## AI tools declared

Claude and Muse (Meta AI) were used as AI coding tools. The app's LLM
layer uses Google Gemini (free tier) at runtime. Models/libraries:
LightGBM (quantile regression), hand-rolled TF-IDF + truncated SVD
(NumPy), SciPy MILP integer programming, pandas, Streamlit, Altair.
