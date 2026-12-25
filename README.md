# Spend It Right — Team PunkkX

EnCode × Live2.ai challenge: given a campaign brief and a fixed budget, which
creators should a brand back, how much should each get, and what result should
the brand expect?

Three agents feed a planner:

- **Trend Scout** (`agents.trends`) — LightGBM time-series forecast of hashtag
  growth over the next 4 weeks, trained only on windows ending before the plan date.
- **Influencer Intel** (`core.train_intel`) — trained LightGBM quantile model
  predicting log views vs the creator's usual (median of last 10 allowed posts),
  with a calibrated 80% range. Features: history + caption signals (caption
  stats, keyword groups, TF-IDF/SVD topics of the target caption — known at
  publish time) + the creator's recent-caption profile. At plan time the
  future sponsored caption is unknown, so the planner feeds the recent-caption
  profile as proxy (documented train/serve difference, tested as-is).
  TF-IDF/SVD is fitted only on training-window captions of seen creators.
  Prompting an LLM does not count as this model.
- **Campaign Auditor** (`agents.audit`) — spike / posting-gap / caption-shift
  anomaly scores per creator.
- **Planner** (`planner.plan`) — integer program maximising risk-adjusted
  expected views under the brief's limits (≥4 creators, ≤3 posts each,
  ≤35% of budget per creator, ≤2 creators with 10L+ followers, rate-card prices
  ₹5,000 / ₹12,000 / ₹40,000 / ₹1,20,000 / ₹3,00,000 per post).
- **LLM layer** (`llm.py`) — reads the brief, settles agent disagreements, and
  answers the manager. It never invents numbers: answers are checked against
  the planner's facts. Any LLM is allowed by the brief; cost per plan is shown.

## Caption features (v8, tuning-window experiment)

`python caption_experiment.py` compares Intel variants on the tuning window
only (final test never used; TF-IDF/SVD fitted only on training-window
captions). Results in `caption_experiment_results.json`:

| Variant | Later MAE | Unseen MAE |
|---|---|---|
| history only (old) | 0.9274 | 0.8867 |
| + caption stats/keywords | 0.9181 | 0.8766 |
| + caption TF-IDF SVD | 0.9148 | 0.8723 |
| + recent-caption profile only | 0.9243 | 0.8783 |
| **+ caption + profile (shipped)** | **0.9054** | **0.8501** |

Usual-result baseline: 0.9313 / 0.9073. Shipped variant beats usual and the
old model with bootstrap CIs excluding zero on both later posts
(+0.0259 vs usual, CI [0.0159, 0.0369]; +0.0220 vs old, CI [0.0125, 0.0324])
and unseen creators (+0.0571 vs usual, CI [0.0225, 0.0980]; +0.0366 vs old,
CI [0.0125, 0.0648]). 80% coverage 78.8% / 79.2%, narrower than baseline.
Spending-plan tuning earned views (planner proxy): 15.56 Cr vs 15.53 Cr old
model, still below the 17.05 Cr planner baseline — reported, not hidden.

## Planner agent weights (tuned, honestly)

Trend Scout and Campaign Auditor change the plan continuously, not with
cliffs: trend boost = `0.45 × forecast growth` (capped at +100% growth);
auditor discount = `0.10 × (0.5 + Caution) × doubt²` of expected views;
LLM settle decisions (keep/reduce/drop) multiply on top for clashes.
Weights were grid-searched with `tune_weights.py` on the **tuning period
only** (5 weekly plan dates, 2026-08-03 to 2026-08-31; each 28-day
earned-views window ends before the final test starts 2026-09-28; the
final window was never used for tuning). Results in `tuning_results.json`:
chosen weights earned 155.3M tuning views vs 150.0M for the old flat-5%/
cliff weights, 153.6M without Trend Scout and 154.1M without the Auditor.
Honest caveat: without Influencer Intel (usual views only) tuning earned
views were higher (174.7M) — Intel's prediction error beats the usual-view
baseline, but on these 5 tuning dates its plans earned less, largely due to
viral outliers. We report that rather than hide it; the Ablation tab shows
the same verdicts live.

## Run it

    pip install -r requirements.txt
    bash run_all.sh          # tuning scores + smoke test (never the final window)
    streamlit run app.py

`evaluate.py` = tuning-window scores. `evaluate.py --final` and `backtest.py`
use the final test window: run only once, after freezing (Day 12).

## Validation (tuning window, vs baselines)

    python validation.py     # ~1-2 min, writes validation_results.json

The app's 📊 Validation tab reads that JSON instantly (no compute on load).
It reports, on the **tuning window only**: Influencer Intel MAE vs the
usual-result baseline (later posts + unseen creators, bootstrap CI, 80%
range coverage/width), Trend Scout top-10 hits vs last-month and random,
Campaign Auditor planted-problem catch rate vs the jump rule (by type),
and spending-plan earned views vs most-followed, the planner baseline
(usual views, no agents) and per-agent ablations — plus data/split/leakage
notes. Losses are shown, not hidden. **Never tune on the final test
window**; `evaluate.py --final`, `backtest.py` and the 200-post
prompted-LLM baseline (`llm_baseline.py --final-after-freeze`, needs an LLM
key) run once after the Day-12 freeze. Commit `validation_results.json`
so the deployed tab has data.

## LLM key (free Gemini recommended)

The app works without a key (rule-based fallback, labelled in the UI), but the
brief requires a real LLM. Get a free key at https://aistudio.google.com/apikey
(personal Google account, no card), then:

- **Streamlit Cloud:** app → Settings → Secrets, add exactly:

      GEMINI_API_KEY = "paste-your-key-here"

  Save, reboot the app, make a plan, and check the footer shows
  "LLM: Gemini · gemini-3.5-flash-lite" with tokens > 0 after a chat question.
- **Locally:** `export GEMINI_API_KEY=...` before `streamlit run app.py`.

`GROQ_API_KEY` and `ANTHROPIC_API_KEY` are also supported (checked in that
order after Gemini). Override the model with `GEMINI_MODEL` / `GROQ_MODEL` /
`ANTHROPIC_MODEL`. **Never commit a key to this repo.**

## Data

Real data: replace `data/posts.csv` (creator_id,date,caption,views) and
`data/creators.csv` (creator_id,followers[,name,handle,collected]), and delete
`data/SYNTHETIC`. Collect with `collect_youtube.py` (needs `YT_KEY`); add
names to already-collected creators with
`python collect_youtube.py --backfill-names` — with `YT_KEY` set it uses the
Data API (name + handle); without a key it falls back to each channel's
public RSS feed (name only, no handle). Creator names in the shipped
`data/creators.csv` were fetched on 2026-12-25 via those public RSS feeds
(`youtube.com/feeds/videos.xml?channel_id=…`); follower counts and the
`collected` date are unchanged from the original 2026-12-23 collection.
Set KEY and AVOID in backtest.py.

### Data note (fill in before Day 3 submission — do not change after)

- Source: YouTube Data API v3, public channel/video metadata. TODO: exact
  queries, collection date(s), region.
- Licence / terms: TODO — state YouTube API Terms compliance; creator data
  used only for this challenge; no contacting creators.
- Size: TODO creators / posts; date range; posts per creator (min 40);
  price bands covered (need ≥3 of 5).
- Known gaps: skincare/beauty-leaning queries (other niches under-covered),
  one follower snapshot, view counts as of collection date, titles only
  (no transcripts/thumbnails), TODO anything else.
- Splits: last 8 weeks final test, previous 8 tuning, earlier training;
  10% unseen creators; seed 42 (`core.SEED`). TODO: record split dates and
  unseen creator list in the Day 3 note.

## Still to do

200-post prompted-LLM baseline, final report (≤6 pages),
2-minute demo video, data note above. Past posts suggest what may work;
they do not prove what will.

## AI tools declared

Claude and Muse (Meta AI) were used as AI coding tools for this prototype.
