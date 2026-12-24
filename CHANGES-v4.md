# Spend It Right v4 — chat par re-plan band, tokens bachao

## Problem (live observed)
Every chat question re-ran planning: footer "Planned in" changed per question
(7.1s -> 6.3s -> 7.5s) and each question burned ~5,000-10,000 input tokens
(full facts for all chosen+rejected creators + a fresh `llm.settle()` call).
The plan could also drift between questions from LLM settle nondeterminism.

## Changes
- `app.py`
  - Session plan cache keyed by a hash of the plan-relevant cfg (keywords,
    avoid, budget, risk, exclude; goal/audience excluded — wording only).
    Recompute ONLY when that hash changes. Pure questions reuse the cached
    plan/candidates/decisions: no `candidates()`, no planner, no settle call.
    No-valid-plan diagnostic is cached the same way.
  - Plain budget-only chat ("Cut the budget to ₹6,00,000", "budget to 6 lakh")
    is parsed deterministically — no LLM brief-parse call. Repeating the same
    budget replies "No change needed" with no re-plan and no LLM call.
  - Full chat history now shows in an expander in the main area (and the
    Questions tab), not just the latest exchange.
  - Footer: "Planned in Xs" only changes on a real re-plan; cached plans say
    so. Shows session tokens (Indian grouping) plus last-action tokens, e.g.
    `last action (question): +684 in, +100 out`.
  - Indian number formatting for follower counts and small view counts.
- `llm.py`
  - `settle()` decisions cached per clash set + provider/model (deep-copied),
    so budget-only replans reuse decisions instead of re-calling the LLM.
  - `trim_facts()`: a why/why-not question now sends plan summary + that
    creator's full evidence line + weakest-chosen comparison only; generic
    questions get summary + one compact line per creator. Grounding check and
    rich deterministic fallback from v3 are unchanged.
- `planner.py` — Brief-limits checklist in Indian formatting
  (₹40,000/₹1,20,000/₹3,00,000 per post; ₹10,00,000 of ₹10,00,000).
- `smoke_test.py` — settle-cache and trimmed-facts tests with token estimates.

## Test evidence (mocked LLM, real data, AppTest)
Call counts through: Make plan -> why -> why-not -> repeat why -> Make plan
again -> budget cut -> repeat budget cut:
- settle LLM calls: 1 total (first Make plan only; budget cut served from cache)
- planner (MILP) calls: 1 for Make plan + 3 questions + Make plan again,
  +1 exactly for the budget change, +0 for repeating it
- read_brief LLM calls: 0 (deterministic budget parse)
- Metrics identical across all 3 questions (₹10,00,000 / 5 / 8 / 44.2L);
  footer stayed "Planned in 5.8s (cached plan — questions do not re-plan)"
- Why-question prompt: ~684-690 approx input tokens (chars/4, mocked),
  vs ~4,987 and ~9,987 input-token deltas observed live before.
  Smoke synthetic: full facts ~1,848 tokens -> trimmed facts ~350,
  whole prompt ~534 tokens.
- Budget cut: ₹6,00,000 plan, 0 LLM tokens in the mocked test
  (fast-path parse + cached settle decisions).
- smoke_test.py PASSED: default 5 creators/8 posts/₹10,00,000/44.2L and
  ₹6,00,000 9/18/20.0L, all brief limits ✓; gaming diagnostic ✓.

## User steps
1. Unzip `spend-it-right-updated-v4.zip`.
2. Upload `app.py`, `llm.py`, `planner.py`, `smoke_test.py` to the GitHub repo,
   replacing the existing files. (CHANGES-v4.md is just notes.)
3. Reboot the Streamlit app.
4. Make plan, then ask "Why was the first creator picked?" twice and
   "Cut the budget to ₹6,00,000" — footer should show the cached-plan note on
   questions, last-action tokens in the hundreds (not thousands), and the
   plan should not change between questions.

No keys were added or changed; GEMINI_API_KEY stays in Streamlit Secrets only.
