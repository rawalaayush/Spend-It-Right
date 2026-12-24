# Spend It Right — Team PunkkX

EnCode × Live2.ai challenge: given a campaign brief and a fixed budget, which
creators should a brand back, how much should each get, and what result should
the brand expect?

Three agents feed a planner:

- **Trend Scout** (`agents.trends`) — LightGBM time-series forecast of hashtag
  growth over the next 4 weeks, trained only on windows ending before the plan date.
- **Influencer Intel** (`core.train_intel`) — trained LightGBM quantile model
  predicting log views vs the creator's usual (median of last 10 allowed posts),
  with a calibrated 80% range. Prompting an LLM does not count as this model.
- **Campaign Auditor** (`agents.audit`) — spike / posting-gap / caption-shift
  anomaly scores per creator.
- **Planner** (`planner.plan`) — integer program maximising risk-adjusted
  expected views under the brief's limits (≥4 creators, ≤3 posts each,
  ≤35% of budget per creator, ≤2 creators with 10L+ followers, rate-card prices
  ₹5,000 / ₹12,000 / ₹40,000 / ₹1,20,000 / ₹3,00,000 per post).
- **LLM layer** (`llm.py`) — reads the brief, settles agent disagreements, and
  answers the manager. It never invents numbers: answers are checked against
  the planner's facts. Any LLM is allowed by the brief; cost per plan is shown.

## Run it

    pip install -r requirements.txt
    bash run_all.sh          # tuning scores + smoke test (never the final window)
    streamlit run app.py

`evaluate.py` = tuning-window scores. `evaluate.py --final` and `backtest.py`
use the final test window: run only once, after freezing (Day 12).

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
names/handles to already-collected creators with
`python collect_youtube.py --backfill-names`. Set KEY and AVOID in backtest.py.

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

200-post prompted-LLM baseline, caption features, final report (≤6 pages),
2-minute demo video, data note above. Past posts suggest what may work;
they do not prove what will.

## AI tools declared

Claude and Muse (Meta AI) were used as AI coding tools for this prototype.
