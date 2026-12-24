# Spend It Right — v3: why-answer fix

Problem (seen live): "Why was the first creator picked?" answered
"The first creator (…) was chosen, with 1 posts and an amount of 120000."
No reasoning, bad grammar, unformatted amount.

## What changed
- `app.py` — `plan_context()` + richer `facts()`: every chosen/rejected creator
  now carries row label ("row 1, the first creator in the plan table"),
  followers, ₹/post + amount (Indian format and raw), posts, usual views,
  expected per post + total, 80% range, uplift %, topic fit %, rising topics,
  auditor doubt + concern meaning, views per rupee, disagreement decision,
  precomputed why-evidence bullets (best value, rising topic, low doubt,
  strongest topic fit, largest reach), and for rejected creators a comparison
  vs the weakest chosen creator plus what would change the decision.
  Budget-change chat reply grammar/formatting fixed.
- `llm.py` — stronger answer prompt (3–5 sentences, explain WHY from value /
  topic fit / trend / uplift / doubt / limits, resolve "first creator" via row
  labels, copy numbers exactly, correct plurals). Grounding guard now
  normalises formatting variants of the same number (Indian commas, ₹, %,
  44.2L) while still rejecting invented numbers. Answers that are too thin
  (<40 words or <2 evidence terms), ungrounded, or unavailable fall back to a
  deterministic multi-sentence evidence explanation — never the one-liner.
- `planner.py` — "max 1 post" grammar in the limits checklist.
- `smoke_test.py` — new why-answer tests (below).

## Example answer now (deterministic fallback, real default plan, no key)
"UCFowz51kCYG… (row 1 in the plan table) was picked for 1 post at ₹3,00,000
per post, ₹3,00,000 in total (30% of the budget, inside the 35% per-creator
cap). Influencer Intel predicts about 9.9L views per post against a usual
12.3L (-19% uplift), with an 80% range of 2.3L to 37.2L views, so the value
is about 3.32 expected views per rupee. Topic fit is 10% of recent posts
matching the brief, and Trend Scout flags rising topic(s) #saree. Campaign
Auditor doubt is 0.41 (spike: two posts in a row far above the creator's
usual views). Strongest topic fit in the plan (10% of recent posts match the
brief). Low auditor doubt (0.41), so the history looks clean. Past posts
suggest what may work; they do not prove future results."

With Gemini live, the same evidence is given to the model to phrase; if its
answer invents a number or is too thin, the fallback above is used instead.

## Tests (all run, no real API calls)
- smoke_test.py PASSED, including new tests: rich mocked-LLM answer passes
  grounding; invented number (99.9L) rejected → rich fallback; thin
  "1 posts" answer rejected → rich fallback; no-key why-picked / why-not
  answers contain evidence + ₹ formatting + correct plurals; "first creator"
  resolves to row 1. Default plan 5 creators/8 posts/₹10,00,000/44.2L and
  ₹6,00,000 plan 9/18/20.0L, all limits ✓; gaming diagnostic ✓.
- Streamlit AppTest (fallback mode): Make plan ₹10,00,000/5/8/44.2L, chat
  "Why was the first creator picked?" → rich answer above, chat budget cut →
  "Plan updated. Spend is now ₹6,00,000 on 9 creators and 18 posts, expected
  20.0L views (80% range 6.3L to 96.8L)." Zero exceptions.

## Your steps
1. Unzip `spend-it-right-updated-v3.zip`.
2. Upload the 4 files (`app.py`, `llm.py`, `planner.py`, `smoke_test.py`) to
   the GitHub repo, replacing the existing ones. (CHANGES-v3.md is just notes.)
3. Reboot the app on Streamlit Cloud.
4. Make plan, then ask in chat: "Why was the first creator picked?" and
   "Why not <a rejected creator_id>?" — expect 3–5 evidence sentences with
   ₹ formatting. Footer tokens should still rise (Gemini live).
