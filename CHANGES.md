# Spend It Right — P0 changes (24 Dec 2026)

Updated files are in `spend-it-right-updated.zip`, preserving repo paths.
Unzip over your repo clone (or upload each file to GitHub), commit, push.

## What changed, per file

- **llm.py** — Provider-agnostic LLM layer: **Gemini first**
  (`GEMINI_API_KEY`, default model `gemini-3.5-flash-lite`, REST
  `generateContent`), then Groq (`GROQ_API_KEY`, `openai/gpt-oss-120b`,
  OpenAI-compatible endpoint), then Anthropic (lazy import, app runs without
  the package). Model overridable via `GEMINI_MODEL`/`GROQ_MODEL`/
  `ANTHROPIC_MODEL`/`LLM_MODEL`. Tracks tokens + calls, estimates
  paid-equivalent cost in ₹ (free tier = ₹0). `llm.status()` exposes
  provider/model or the honest label "Rule-based fallback (no LLM key set)".
  Number-grounding guard in `answer()` kept. Rule fallback now also parses
  Goal/Audience from a brief.
- **app.py** — Copies Streamlit Secrets into env for the known keys. New
  **🤖 Agents tab**: Trend Scout top topics with forecast growth, Influencer
  Intel predicted-vs-usual + uplift + topic fit, Campaign Auditor doubt with
  raw spike/gap/shift evidence and plain-language definitions. Plan tab:
  Indian-format money (₹10,00,000), rounded views (44.2L), followers, ₹/post,
  usual views, uplift, rising topics; **brief-limits checklist** computed from
  the actual plan; "What would change this plan" bullets. Rejected tab: views
  per ₹ and "would be picked if…" reasons. Disagreements: clash threshold
  lowered to doubt > 0.80, closest-calls view when no clash. New
  **🧪 Ablation tab**: re-plan without Trend / Auditor / Intel on demand.
  No-valid-plan now shows a **filter funnel** (creators left at each stage)
  plus topics that exist in the data, instead of a dead-end. Latest chat
  exchange shown in the main area. Footer: planning seconds, LLM
  provider/model or fallback label, tokens, cost.
- **planner.py** — `candidates()` also returns raw auditor evidence
  (spike/gap/shift), topic fit, uplift, views-per-₹, creator name/handle when
  present (signature unchanged; `backtest.py` still works). New `funnel()`
  diagnostic and `constraint_check()` helpers.
- **agents.py** — `CONCERN_MEANING` plain-language definitions.
- **collect_youtube.py** — Saves channel `name` + `handle` for new creators;
  `python collect_youtube.py --backfill-names` adds them to creators already
  collected (needs `YT_KEY`).
- **smoke_test.py** (new) — Asserts all brief limits on the default and
  ₹6,00,000 plans, gaming-brief diagnostic path, LLM fallback, and
  Gemini/Groq request parsing with mocked HTTP (no real API calls).
- **run_all.sh** (new — README promised it) — Tuning scores + smoke test.
  Never runs the final-test window.
- **requirements.txt** — Added `altair`, `requests`; removed unused
  `scikit-learn`; `anthropic` kept as optional third provider.
- **README.md** — Setup, free Gemini key + Streamlit Secrets instructions,
  data-note template (source/licence/dates/gaps/splits — fill before Day 3),
  honest still-to-do, AI tools declared (Claude + Muse).

## Test results (actually run, real data, no LLM key)

Data: 380 creators, 98,475 posts, 2009-04-14 to 2026-12-23.
Default brief (skincare, beauty; avoid cure): 156 candidates, 8 agent clashes settled.

- **Default plan (₹10,00,000):** 5 creators, 8 posts, spend ₹10,00,000,
  expected 4,423,905 views (80% range 1,280,657–18,212,068) — all brief
  limits ✓ (≥4 creators, ≤3 posts, ≤35%/creator, ≤2 mega, rate-card prices).
- **Budget-cut plan (₹6,00,000):** 9 creators, 18 posts, spend ₹6,00,000,
  expected 2,002,924 views (80% range 632,419–9,677,208) — all limits ✓.
- **Gaming brief:** no crash; funnel 380 → 291 (enough history/recent) →
  2 (topic match) → 2 (pass avoid) → 0 (affordable); nearest topics shown
  (shorts, skincare, makeup, vlog, grwm, …). This data is skincare/beauty,
  so a gaming brief legitimately has almost no matching creators.
- **LLM layer:** fallback parse/settle/grounded-answer ✓; Gemini-then-Groq
  selection, token + cost tracking ✓ with mocked HTTP. No real API was
  called (no key yet — that's yours to add, see below).
- **Streamlit AppTest (headless):** initial load, Make plan, chat budget cut
  to ₹6,00,000, chat "Why not …?", gaming brief diagnostic, and ablation run
  all completed with no exceptions. Ablation at ₹10L: full / no-Trend /
  no-Auditor all ₹10,00,000, 5 creators, 8 posts, 44.2L expected;
  no-Intel (usual views) ₹9,96,000, 6 creators, 12 posts, 76.3L
  usual-views (not directly comparable — different prediction basis).
- **Tuning scores (`evaluate.py`, not final):** later posts MAE 0.9274 vs
  usual-result 0.9313, improvement 95% CI [-0.0014, 0.0098] (includes zero —
  not yet a clear win); unseen creators MAE 0.8867 vs 0.9073, CI
  [0.0022, 0.0391]; 80% range coverage 78.3% / 79.4%, narrower than baseline
  (2.84/2.88 vs 3.14). Caption features are the obvious next model improvement.
- `py_compile` clean on all files; `bash -n run_all.sh` clean.
  First plan takes ~30s (model training); later interactions are cached.

## Your exact next steps

1. **Update GitHub:** unzip `spend-it-right-updated.zip` over your repo clone,
   commit and push — or upload the 10 files via GitHub web UI, keeping paths.
   (I cannot push to your repo; no access.)
2. **Get the free Gemini key:** https://aistudio.google.com/apikey → sign in
   with your Google account → Create API key → copy it. Do not paste it in
   chat or commit it to GitHub.
3. **Add it to Streamlit:** open your app on share.streamlit.io → Settings →
   Secrets → add exactly:

       GEMINI_API_KEY = "paste-your-key-here"

   Save, then **Reboot app** (also pulls the new code from GitHub).
4. **Verify:** Make plan → footer should read "LLM: Gemini ·
   gemini-3.5-flash-lite". Ask a chat question ("Why not <creator_id>?") →
   tokens in/out should be > 0 and cost ₹0 on free tier. Try
   "Cut the budget to ₹6,00,000" and a gaming brief to see the funnel.
5. **Optional:** `YT_KEY=... python collect_youtube.py --backfill-names`
   locally to add creator names/handles, then commit the updated
   `data/creators.csv`.
6. **Before Day 3:** fill the data note in README (source, licence/terms,
   dates, gaps, split dates, unseen list) — it cannot change later without
   mentor approval.

## Honest limitations

- No real Gemini call has been made yet (no key); request/response parsing is
  unit-tested with mocks only. If Google renames the free model, set
  `GEMINI_MODEL` in Secrets.
- Creator names still blank until backfill (step 5); UI shows short IDs.
- Doubt is still a percentile rank (some creators always near 0.9); UI now
  shows raw evidence and says so, but recalibration is future work.
- Plan low/high still sums per-post ranges (labelled in UI); Monte Carlo
  combination not done.
- Validation page in-app not added; tuning numbers are in this file and from
  `evaluate.py`. 200-post LLM baseline still to do.
