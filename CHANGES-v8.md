# v8 — Caption features for Influencer Intel

## What changed
- `core.py`: caption feature engineering + Intel variants.
  - Simple caption stats: length/words, hashtags, emoji/non-ASCII, question/
    exclamation, caps ratio, digits, pipe, Devanagari/non-ASCII fraction,
    keyword groups (commerce, tutorial, beauty, viral, personal, hook,
    question words).
  - TF-IDF (word unigrams+bigrams, top 5,000 terms) → 24-component SVD
    (deterministic randomized SVD, seed 42). Fitted **only** on seen
    creators' captions from the training window; unseen creators are
    transform-only.
  - `cap_*` = target post's own caption (known at publish time; the brief's
    LLM baseline also gets the caption). `prof_*` = mean caption features
    over the creator's last 10 allowed posts (≥7 days old).
  - Shipped variant `caption_profile` = history + cap_* + prof_*.
  - Determinism fixes: stable sort in `load()`, vocab tie-break by token,
    single-thread BLAS env, LightGBM `deterministic=True`. Repeated training
    now reproduces identical predictions (verified by hash).
- `planner.py`: at plan time the future sponsored caption is unknown, so
  candidates feed the creator's recent-caption profile into both `prof_*`
  and the `cap_*` slots (documented train/serve proxy, tested as-is in the
  spending experiment). Adds `cap_hashtags_avg` / `cap_words_avg` evidence.
- `caption_experiment.py` (new) + `caption_experiment_results.json`:
  tuning-window-only variant comparison (below). Final test never used.
- `validation.py` / `validation_results.json`: regenerated with the shipped
  variant; Intel section records variant + feature description.
- `evaluate.py`, `llm_baseline.py`: build eval features with the trained
  encoder.
- `app.py`: Intel card/method text mentions caption signals; Agents tab
  shows caption profile (avg hashtags/words); Validation caption notes the
  caption features. No UI structure change.
- `smoke_test.py`: asserts shipped variant, encoder, caption columns, and
  that validation JSON matches the shipped variant.
- `README.md`: caption method + experiment table.

## Experiment (tuning window 2026-08-03 → 2026-09-28; final test untouched)

Prediction MAE on log((views+1)/(usual+1)); usual baseline 0.9313 later /
0.9073 unseen. Bootstrap CIs resample creators 1,000×.

| Variant | Later MAE | Unseen MAE | Coverage later/unseen |
|---|---|---|---|
| history only (old) | 0.9274 | 0.8867 | 78.3% / 79.4% |
| + caption stats/keywords | 0.9181 | 0.8766 | 78.4% / 80.2% |
| + caption TF-IDF SVD | 0.9148 | 0.8723 | 78.4% / 79.9% |
| + recent-caption profile only | 0.9243 | 0.8783 | 78.2% / 79.7% |
| **+ caption + profile (shipped)** | **0.9054** | **0.8501** | **78.8% / 79.2%** |

Shipped vs usual: later +0.0259, CI [0.0159, 0.0369]; unseen +0.0571,
CI [0.0225, 0.0980]. Shipped vs old model: later +0.0220, CI [0.0125, 0.0324];
unseen +0.0366, CI [0.0125, 0.0648]. **Clear win on both** (old model was
not a clear win on later posts). Range width 2.789 / 2.714 vs baseline 3.138.

Spending-plan tuning earned views (5 weekly dates, planner proxy for cap_*,
LLM settle excluded): history 15.53 Cr, caption-only 16.04 Cr, profile-only
15.23 Cr, **caption+profile (shipped) 15.56 Cr**, planner baseline 17.05 Cr,
most-followed 6.32 Cr. Honest read: prediction clearly improves and spending
is slightly above the old model (+0.2%), but still ~8.4% below the simple
planner baseline on these 5 noisy dates — reported, not hidden. Caption-only
earned more in spending but predicts worse; we ship the best predictor
(prediction quality is 30% of the score) rather than chase 5-date noise.

## Runtime
Cold first plan locally ~32s in AppTest (Intel training dominates; was ~12s),
then cached/fast; progress stages show during training. Validation tab now
shows MAE 0.9054 / 0.8501 with clear-win marks.

## Tests
- `caption_experiment.py`: full run, history variant reproduces old numbers
  exactly (0.9274 / 0.8867, spending 15.53 Cr).
- `validation.py`: regenerated (180s); full spending total matches experiment
  (15,56,16,199).
- `evaluate.py` (tuning): MAE 0.9054 / 0.8501, coverage 78.8% / 79.2%.
- `smoke_test.py`: PASSED — default plan 5 creators / 8 posts / ₹10,00,000 /
  expected 46.4L, all limits ✓; ablations differ; gaming funnel OK.
- AppTest: Make plan 31.8s cold, zero exceptions, metrics ₹10,00,000 / 5 / 8 /
  46.4L; Validation card shows new MAEs.
- No commit/push, no keys, no final-test run.

## Upload steps
Upload all files in this zip to the GitHub repo root (keep names), including
`validation_results.json` and `caption_experiment_results.json`, then reboot
the Streamlit app. First plan after reboot trains the caption model (~30s+
locally, longer on Streamlit Cloud) — warm it once before demoing.
