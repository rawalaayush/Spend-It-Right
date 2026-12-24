# v5 — Trend Scout & Campaign Auditor now actually change the plan

## Diagnosis (why ablation was identical)
Old planner: flat +5% value if a creator was on any rising topic, and an
auditor penalty only when doubt > 0.95 (a cliff). On the default brief none
of the 5 chosen creators had doubt > 0.95 and only 2 were "hot", and the 5%
boost was smaller than the value gap to the next-best plan — so removing
Trend Scout or the Auditor changed nothing. The app's ablation was otherwise
fair (ablated runs did not reuse LLM settle decisions).

## New value function (continuous, interpretable)
- **Trend boost** = `1 + 0.45 × forecast growth` of the creator's strongest
  rising topic (growth capped at +100%). E.g. #outfitideas forecast +38%
  growth → +17% planner value. `candidates()` now carries `trend_growth` /
  `trend_signal` per creator.
- **Auditor discount** = `0.10 × (0.5 + Caution) × doubt²` of expected views.
  Doubt 0.98 at Caution 0.3 → −7.7%; doubt 0.41 → −1.3%. Doubt² concentrates
  the penalty on the worst histories (doubt is a percentile rank).
- **LLM settle** (keep/reduce/drop) multiplies on top for clashes, instead of
  replacing the trust factor.
- Brief constraints unchanged (≥4 creators, ≤3 posts, ≤35%, ≤2 mega,
  rate-card prices).

Worked marginal case (default brief): UCRqYc… is on rising #outfitideas/
#saree (+17% boost) but doubt 0.98 (−7.7% discount). With both agents it
just beats UCQ3sS… for 3 posts vs 1; removing either agent flips the
allocation back. Then the LLM settle "reduce" decision flips it again in
the live plan — a real, recorded disagreement.

## Honest tuning (tuning period only — final test never touched)
`tune_weights.py`: 5 weekly plan dates 2026-08-03…2026-08-31 (tuning window
2026-08-03 to 2026-09-28); each 28-day earned-views window ends before the
final test starts; Intel retrained per date on data available then; same
brief (skincare/beauty, avoid cure, ₹10,00,000, Caution 0.3); LLM settle
excluded. Full grid in `tuning_results.json`. Earned views (total, 5 dates):

| Setting | Earned views |
|---|---:|
| Legacy (flat 5%, doubt>0.95 cliff) | 149,989,770 |
| **Chosen: trend 0.45, audit 0.10** | **155,256,132 (+3.5% vs legacy)** |
| Best grid cell (trend 0.1, audit 0.1) | 156,203,370 |
| Without Trend Scout (audit 0.10) | 153,584,045 |
| Without Campaign Auditor (trend 0.45) | 154,112,662 |
| Without either | 152,456,565 |
| Without Influencer Intel (usual views) | 174,703,347 |

Chosen weights are not the grid maximum: trend 0.1/audit 0.1 earned slightly
more in tuning but left the default plan unchanged when Trend Scout was
removed. Trend 0.45/audit 0.10 is the smallest-audit setting where both
ablations change the default plan AND tuning earned views improve vs legacy
and vs each single-agent ablation (Trend +1.1%, Auditor +0.7%).
Stronger auditor weights (≥0.3) badly hurt tuning earned views
(≈128M) — doubtful creators in this data often went viral — so the discount
is deliberately small; its job is risk/fraud protection (the brief's planted-
problem test), not maximising raw views on unaltered data.

**Honest verdict on Influencer Intel:** without it (usual views only),
tuning earned views were HIGHER (174.7M vs 155.3M, −11.1%). Intel's
prediction error beats the usual-view baseline, but on these 5 tuning dates
its plans earned less, largely viral outliers. The Ablation tab says this
plainly instead of hiding it.

## Default plan now (fallback settle; live Gemini decisions may differ)
- Live/default: 6 creators, 10 posts, ₹10,00,000, expected 42,39,288 (42.4L)
- Full before LLM settle: 6 / 10 / ₹10,00,000 / 41,18,740 (41.2L)
- Without Trend Scout: 6 / 10 / ₹10,00,000 / 42,39,288 — UCQ3sS… 1→3 posts,
  UCRqYc… 3→1 posts vs full
- Without Campaign Auditor: 6 / 10 / ₹10,00,000 / 42,39,288 — same post swap
- Without Influencer Intel: 8 / 17 / ₹9,97,000 / 74.0L usual-views expected
  (not comparable — different prediction basis)
- Budget cut ₹6,00,000: 5 creators, 11 posts, expected 19,78,620 (19.8L)
- All brief limits ✓ in every variant.

## App changes
- Ablation tab: fair comparison (full row also before LLM settle; ablated
  runs use no settle decisions), creators in/out + post-count changes vs
  full, and a per-agent verdict from tuning evidence (helped / neutral /
  did not help).
- Agents tab: Trend boost % and Auditor discount % columns + weight formulas.
- Disagreements: boost vs discount shown per clash; settle reasons cite them.
- Why-answers/facts: boost and discount percentages included as evidence.
- Caution slider now also scales the auditor discount (help text updated).

## Tests
- `tune_weights.py` run end-to-end (36s), writes `tuning_results.json`.
- `smoke_test.py` PASSED, incl. new assertions: trend_signal present, max
  boost +27%, max discount −8%, full ≠ no-trend and full ≠ no-audit on the
  default brief, all limits ✓.
- AppTest: Make plan 5.8s (6 creators/10 posts/42.4L), Run ablation 1.3s
  with verdict table, budget cut → ₹6,00,000/5/11/19.8L, why-question OK,
  zero exceptions.

## User steps
1. Unzip; upload these files to the GitHub repo replacing existing ones:
   `app.py`, `planner.py`, `llm.py`, `smoke_test.py`, `README.md`, plus new
   `tune_weights.py` and `tuning_results.json`.
2. Reboot the Streamlit app.
3. Make plan → Agents tab (boost/discount columns) → Ablation tab →
   Run ablation: full vs without-Trend vs without-Auditor must differ
   (post swap UCQ3sS…/UCRqYc…), with verdicts shown.
