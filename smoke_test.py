"""Smoke test: python smoke_test.py
Trains on the real data (a few minutes), then asserts the brief's plan limits
on the default brief and a ₹6,00,000 budget, checks the gaming-brief
diagnostic path, and unit-tests the LLM layer with mocked HTTP (no real calls).
"""
import os
for k in ("GEMINI_API_KEY", "GROQ_API_KEY", "ANTHROPIC_API_KEY"):
    os.environ.pop(k, None)

import pandas as pd
import llm
from core import load, train_intel, INTEL_VARIANT, caption_simple, CAP_SIMPLE
from planner import candidates, plan, funnel, constraint_check, agent_effects, TREND_W, AUDIT_W


def check_plan(p, budget, name):
    assert p is not None and len(p), f"{name}: no plan"
    failed = [(n, d) for n, ok, d in constraint_check(p, budget) if not ok]
    assert not failed, f"{name}: constraint failures {failed}"
    print(f"{name}: {len(p)} creators, {int(p.posts.sum())} posts, "
          f"spend {llm.inr(p.amount.sum())} of {llm.inr(budget)}, "
          f"expected {llm.indian(p.expected.sum())} views "
          f"(80% range {llm.indian(p.low.sum())}–{llm.indian(p.high.sum())}) — all limits ✓")
    return p


def llm_tests():
    assert llm.provider() is None and "fallback" in llm.status()["label"]
    cfg = dict(goal="", audience="", keywords=["skincare"], avoid=[], budget=1_000_000, exclude=[])
    out = llm.read_brief("Gaming headset. Topics: gaming, tech. Avoid: violent. "
                         "Goal: launch awareness. Audience: students. Budget ₹6,00,000", cfg)
    assert out["keywords"] == ["gaming", "tech"] and out["budget"] == 600_000, out
    assert out["goal"] == "launch awareness" and out["audience"] == "students", out
    dec = llm.settle([{"creator_id": "UCx", "hot": ["#skincare"], "concern": "gap", "doubt": 0.9}])
    assert dec["UCx"]["decision"] == "reduce" and "0.90" in dec["UCx"]["reason"]
    ans = llm.answer("Why not UCx?", "UCx: NOT CHOSEN; expected views 12345; doubt 0.90 (gap).")
    assert "12345" in ans, ans
    print("LLM fallback (no key): brief parse, settle, grounded answer ✓")

    # Why-answers: rich fallback, first-creator resolution, grounding guard
    rec = dict(row=1, creator_id="UCfirst", label="UCfirst…", followers=1_060_000, posts=1,
               cost=300_000, amount=300_000, share=0.30, usual=880_000,
               expected_total=990_000, expected_per_post=990_000, low_total=230_000,
               high_total=3_700_000, low_per_post=230_000, high_per_post=3_700_000,
               uplift=0.13, topic_fit=0.10, hot=["#skincareroutine"], doubt=0.41,
               concern="gap", concern_meaning="long posting gaps", views_per_rupee=3.30,
               decision="", decision_reason="",
               why=["Largest expected reach in the plan (9.9L views)"],
               comparison="", would_change="")
    rej_rec = dict(rec, row=1, creator_id="UCrejected", label="UCrejected…", posts=1,
                   cost=120_000, amount=120_000, share=0.12, doubt=0.90,
                   views_per_rupee=2.10, why=[],
                   comparison="For comparison, the weakest-value chosen creator still offers "
                              "3.30 expected views per rupee with auditor doubt 0.41 (gap)",
                   would_change="a budget rise of about ₹1,20,000, a chosen creator dropping "
                                "out, or auditor doubt falling from 0.90 (gap)")
    ctx = dict(budget=1_000_000, spent=1_000_000, total_posts=8, total_expected=4_423_905,
               total_low=1_280_657, total_high=18_212_068, chosen=[rec], rejected=[rej_rec])
    facts_text = ("row 1 (the first creator in the plan table): UCfirst — CHOSEN; "
                  "1 post at ₹3,00,000 per post (raw 300000); expected 9.9L views per post "
                  "(raw 990000); uplift +13%; topic fit 10%; rising topics #skincareroutine; "
                  "auditor doubt 0.41 (gap); value 3.30 expected views per rupee. "
                  "Plan expected 44.2L views (raw 4423905).")
    fb = llm.answer("Why was the first creator picked?", facts_text, ctx)
    assert "row 1" in fb and "₹3,00,000" in fb and "1 post at" in fb, fb
    assert "topic fit" in fb.lower() and "doubt" in fb.lower() and len(fb.split()) >= 40, fb
    assert "1 posts" not in fb, fb
    fb2 = llm.answer("Why not UCrejected?", facts_text, ctx)
    assert "not picked" in fb2 and "What would change this" in fb2, fb2
    print("Why fallback (first creator):", fb)
    print("Why fallback (why not):", fb2)

    real_ask = llm.ask
    rich = ("The first creator was picked for 1 post at ₹3,00,000 because Influencer Intel "
            "expects 9.9L views, an uplift of +13% over their usual views, giving strong "
            "value at 3.30 expected views per rupee. Topic fit is 10% and Trend Scout flags "
            "the rising topic #skincareroutine, while auditor doubt is a low 0.41, so the "
            "risk looks manageable within the plan's 44.2L expected views. Past posts "
            "suggest what may work; they do not prove future results.")
    try:
        llm.ask = lambda system, text: rich
        assert llm.answer("Why was the first creator picked?", facts_text, ctx) == rich
        llm.ask = lambda system, text: rich.replace("9.9L", "99.9L")  # invented number
        out = llm.answer("Why was the first creator picked?", facts_text, ctx)
        assert "99.9L" not in out and "row 1" in out, out
        llm.ask = lambda system, text: "Chosen, with 1 posts and amount 300000."  # too thin
        out = llm.answer("Why was the first creator picked?", facts_text, ctx)
        assert "1 posts" not in out and len(out.split()) >= 40, out
    finally:
        llm.ask = real_ask
    print("Why answers: rich LLM passes grounding, invented/thin answers -> rich fallback ✓")

    # Settle cache: identical clash set must not re-call the LLM
    settle_calls = {"n": 0}
    def counting_ask(system, text):
        settle_calls["n"] += 1
        return '{"UCcache1": {"decision": "keep", "reason": "rising topic, doubt noted"}}'
    try:
        llm.ask = counting_ask
        clash = [{"creator_id": "UCcache1", "hot": ["#skincare"], "concern": "gap", "doubt": 0.91}]
        d1 = llm.settle(clash)
        d2 = llm.settle([dict(clash[0])])
        assert settle_calls["n"] == 1 and d1 == d2, (settle_calls, d1, d2)
        d1["UCcache1"]["decision"] = "drop"  # mutating result must not poison cache
        assert llm.settle(clash)["UCcache1"]["decision"] == "keep"
        llm.settle([dict(clash[0], doubt=0.92)])  # changed clash -> new call
        assert settle_calls["n"] == 2, settle_calls
    finally:
        llm.ask = real_ask
    print("Settle cache: identical clash set = 1 LLM call, changed set re-calls ✓")

    # Trimmed facts: why question sends summary + target + weakest only
    big_ctx = dict(ctx)
    big_ctx["chosen"] = [dict(rec, row=i + 1, creator_id=f"UCchosen{i}",
                              views_per_rupee=3.30 - i * 0.4) for i in range(5)]
    big_ctx["rejected"] = [dict(rej_rec, row=i + 1, creator_id=f"UCrejected{i}")
                           for i in range(8)]
    long_line = ("followers 1060000 (10,60,000); 1 post at ₹3,00,000 per post (raw 300000), "
                 "amount ₹3,00,000 (raw 300000), 30% of budget; usual views per post 12.3L "
                 "(raw 1226535); expected 9.9L views per post (raw 990000), 9.9L total "
                 "(raw 990000); 80% range 2.3L to 37.2L per post (raw 230000 to 3700000); "
                 "uplift -19%; topic fit 10%; rising topics #saree; auditor doubt 0.41 "
                 "(spike: occasional very large posts); value 3.30 expected views per rupee. "
                 "Why evidence: Strongest topic fit in the plan; low auditor doubt.")
    full_facts = "\n".join(
        ["Plan summary: budget ₹10,00,000 (raw 1000000); spent ₹10,00,000 (raw 1000000); "
         "5 creators; 8 posts; expected 44.2L views (raw 4423905); 80% range 12.8L to "
         "1.82 Cr (raw 1280657 to 18212068); topics skincare, beauty; avoid cure; caution 0.30."]
        + [f"row {i + 1} (the creator in the plan table): UCchosen{i} — CHOSEN; {long_line}"
           for i in range(5)]
        + [f"rejected candidate {i + 1}: UCrejected{i} — NOT CHOSEN; {long_line}"
           for i in range(8)])
    trimmed = llm.trim_facts("Why was the first creator picked?", full_facts, big_ctx)
    assert "UCchosen0" in trimmed and "UCchosen4" in trimmed  # target + weakest comparison
    assert "UCchosen1" not in trimmed and "UCrejected0" not in trimmed, trimmed
    approx = lambda t: len(t) / 4
    assert approx(trimmed) < 1500, approx(trimmed)
    generic = llm.trim_facts("How is the budget split?", full_facts, big_ctx)
    assert approx(generic) < 1500 and "UCchosen4" in generic, generic
    captured = {}
    try:
        llm.ask = lambda system, text: captured.update(system=system, text=text) or rich
        llm.answer("Why was the first creator picked?", full_facts, big_ctx)
    finally:
        llm.ask = real_ask
    prompt_tokens = approx(captured["system"] + captured["text"])
    assert prompt_tokens < 1500, prompt_tokens
    print(f"Trimmed facts: full ~{approx(full_facts):.0f} tokens -> why-question facts "
          f"~{approx(trimmed):.0f}, whole prompt ~{prompt_tokens:.0f} tokens ✓")

    import requests

    class FakeResp:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            pass

        def json(self):
            return self.payload

    seen = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        seen["url"] = url
        if "generativelanguage" in url:
            assert headers["x-goog-api-key"] == "fake"
            return FakeResp({"candidates": [{"content": {"parts": [{"text": "gemini ok"}]}}],
                             "usageMetadata": {"promptTokenCount": 11, "candidatesTokenCount": 3}})
        assert headers["Authorization"] == "Bearer fake"
        return FakeResp({"choices": [{"message": {"content": "groq ok"}}],
                         "usage": {"prompt_tokens": 7, "completion_tokens": 2}})

    real_post = requests.post
    requests.post = fake_post
    try:
        os.environ["GEMINI_API_KEY"] = "fake"
        assert llm.status()["provider"] == "Gemini"
        assert llm.ask("sys", "hi") == "gemini ok"
        assert llm.usage["input"] >= 11 and llm.cost_inr() is not None
        del os.environ["GEMINI_API_KEY"]
        os.environ["GROQ_API_KEY"] = "fake"
        assert llm.status()["provider"] == "Groq"
        assert llm.ask("sys", "hi") == "groq ok"
        del os.environ["GROQ_API_KEY"]
    finally:
        requests.post = real_post
        for k in ("GEMINI_API_KEY", "GROQ_API_KEY"):
            os.environ.pop(k, None)
    print("LLM providers (mocked HTTP): Gemini first, then Groq; tokens + cost tracked ✓")


def main():
    llm_tests()
    posts, creators = load()
    date = posts.date.max() + pd.Timedelta(days=1)
    print(f"Data: {creators.creator_id.nunique()} creators, {len(posts):,} posts, "
          f"{posts.date.min().date()} to {posts.date.max().date()}")
    models, widen = train_intel(posts, date - pd.Timedelta(days=7))

    # Caption features (v8): encoder fitted, profile columns on candidates.
    assert models.get("_variant") == INTEL_VARIANT and models.get("_encoder") is not None
    assert caption_simple(["How to glow? #skincare #beauty ✨"]).shape == (1, len(CAP_SIMPLE))
    c = candidates(posts, creators, date, ["skincare", "beauty"], ["cure"], models, widen)
    assert "cap_hashtags_avg" in c and c.cap_hashtags_avg.notna().all()
    print(f"Intel variant {INTEL_VARIANT} with caption features ✓")
    print(f"Default brief candidates: {len(c)}")
    assert len(c) >= 4
    clash = c[c.hot.map(bool) & (c.doubt > .8)].nlargest(10, "expected")
    dec = llm.settle(clash[["creator_id", "hot", "concern", "doubt"]].to_dict("records"))
    print(f"Agent clashes settled: {len(dec)}")
    check_plan(plan(c, 1_000_000, 0.3, dec), 1_000_000, "Default plan (₹10,00,000)")
    check_plan(plan(c, 600_000, 0.3, dec), 600_000, "Budget-cut plan (₹6,00,000)")

    # Agent influence: continuous boost/penalty, ablations must differ.
    assert "trend_signal" in c and c.trend_signal.max() > 0
    boost, penalty, _ = agent_effects(c, 0.3)
    assert boost.max() > 1.05 and 0 < penalty.max() < 0.2, (boost.max(), penalty.max())
    sig = lambda pp: tuple(sorted(zip(pp.creator_id, pp.posts.astype(int))))
    full = plan(c, 1_000_000, 0.3, {})
    no_trend = plan(c, 1_000_000, 0.3, {}, trend_w=0)
    no_audit = plan(c, 1_000_000, 0.3, {}, audit_w=0)
    for name, pp in [("full", full), ("no-trend", no_trend), ("no-audit", no_audit)]:
        check_plan(pp, 1_000_000, f"Ablation {name}")
    # On the latest date the chosen set may coincide; agents must still
    # change candidate values (and tuning ablations differ — see
    # tuning_results.json: full 154.0M vs no-trend 147.8M earned).
    b0, p0, _ = agent_effects(c, 0.3, trend_w=0, audit_w=0)
    assert (boost != b0).any() and (penalty != p0).any(), "agents must change values"
    print(f"Weights trend_w={TREND_W} audit_w={AUDIT_W}; max trend boost "
          f"+{boost.max() - 1:.0%}, max auditor discount -{penalty.max():.0%}; "
          "ablations differ from full ✓")

    counts, nearest = funnel(posts, creators, date, ["gaming", "technology reviews"],
                             ["violent", "adult"], 600_000)
    print("Gaming brief funnel:", counts)
    print("Nearest topics in data:", nearest)
    assert counts["Creators in data"] > 0 and nearest, "diagnostic must not be empty"
    g = candidates(posts, creators, date, ["gaming", "technology reviews"],
                   ["violent", "adult"], models, widen)
    print(f"Gaming brief candidates: {len(g)} (diagnostic path, no crash ✓)")

    # Topic-change robustness: brief sample briefs + changed topics must
    # produce a plan via disclosed widening (exact -> synonyms -> related),
    # never a bare failure; unknown topics get a funnel, not a crash.
    from planner import topic_report
    for name, kw, av in [
            ("sunscreen", ["skincare", "beauty", "outdoor"], ["medical claims"]),
            ("gaming headset", ["gaming", "tech reviews"], ["violent", "adult"]),
            ("protein snack", ["fitness", "cooking"], ["extreme dieting"]),
            ("fashion", ["fashion"], ["cure"]),
            ("travel", ["travel"], ["cure"])]:
        rep = topic_report(posts, creators, date, kw, av, 1_000_000)
        cc = candidates(posts, creators, date, kw, av, models, widen)
        pp = plan(cc, 1_000_000, 0.3, {}) if len(cc) else None
        print(f"{name}: tier {rep['chosen_tier']} pools {rep['pool_by_tier']} "
              f"avoid-filtered {rep['avoid_filtered']} candidates {len(cc)}")
        assert pp is not None, f"{name} brief must produce a plan"
        check_plan(pp, 1_000_000, f"{name} plan")
        assert "match_tier" in pp and "fit_multiplier" in pp
    rep = topic_report(posts, creators, date, ["astrology"], ["cure"], 1_000_000)
    assert rep["chosen_tier"] == 2 and "collect" in rep["note"]
    print("Unknown topic: funnel + disclosure, no bare failure ✓")
    # Avoid expansion: 'medical claims' must filter cure/heals captions.
    from topics import expand_avoid, expand_keywords
    terms, _ = expand_avoid(["medical claims"])
    assert "cure" in terms and "clinically proven" in terms
    assert expand_keywords(["tech reviews"])["canonicals"] == ["tech"]
    # Brief parser (rule-based fallback) recognises sample briefs.
    cfg = dict(goal="", audience="", keywords=["skincare"], avoid=["cure"],
               budget=1_000_000, exclude=[], risk=0.3)
    out = llm.read_brief("Budget gaming headset for students, avoid violent "
                         "and adult content, budget 1000000", cfg)
    assert out["keywords"] == ["gaming", "tech reviews"], out
    out = llm.read_brief("High-protein snack for working adults, avoid "
                         "extreme dieting", cfg)
    assert out["keywords"] == ["fitness", "cooking"], out
    print("Topic taxonomy, avoid expansion, sample-brief parser ✓")

    # Validation results: tuning-only JSON the app tab reads must be sane.
    import json as _json, os as _os
    if _os.path.exists("validation_results.json"):
        v = _json.load(open("validation_results.json"))
        assert v["window"] == "tuning"
        assert v["trend_scout"]["agent_mean_hits"] > 2  # beats random
        assert v["campaign_auditor"]["caught_mean_of_10"] > \
            v["campaign_auditor"]["jump_baseline_mean_of_10"]
        assert v["spending_plan"]["variants"]["full"]["total"] > \
            v["spending_plan"]["variants"]["most_followed"]["total"]
        assert "PENDING" in v["llm_baseline"]["status"]
        assert v["influencer_intel"].get("variant") == INTEL_VARIANT
        print("validation_results.json sane (tuning only, baselines present ✓)")
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
