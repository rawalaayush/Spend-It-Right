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
from core import load, train_intel
from planner import candidates, plan, funnel, constraint_check


def check_plan(p, budget, name):
    assert p is not None and len(p), f"{name}: no plan"
    failed = [(n, d) for n, ok, d in constraint_check(p, budget) if not ok]
    assert not failed, f"{name}: constraint failures {failed}"
    print(f"{name}: {len(p)} creators, {int(p.posts.sum())} posts, "
          f"spend ₹{int(p.amount.sum()):,} of ₹{budget:,}, "
          f"expected {p.expected.sum():,.0f} views "
          f"(80% range {p.low.sum():,.0f}–{p.high.sum():,.0f}) — all limits ✓")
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

    c = candidates(posts, creators, date, ["skincare", "beauty"], ["cure"], models, widen)
    print(f"Default brief candidates: {len(c)}")
    assert len(c) >= 4
    clash = c[c.hot.map(bool) & (c.doubt > .8)].nlargest(10, "expected")
    dec = llm.settle(clash[["creator_id", "hot", "concern", "doubt"]].to_dict("records"))
    print(f"Agent clashes settled: {len(dec)}")
    check_plan(plan(c, 1_000_000, 0.3, dec), 1_000_000, "Default plan (₹10,00,000)")
    check_plan(plan(c, 600_000, 0.3, dec), 600_000, "Budget-cut plan (₹6,00,000)")

    counts, nearest = funnel(posts, creators, date, ["gaming", "technology reviews"],
                             ["violent", "adult"], 600_000)
    print("Gaming brief funnel:", counts)
    print("Nearest topics in data:", nearest)
    assert counts["Creators in data"] > 0 and nearest, "diagnostic must not be empty"
    g = candidates(posts, creators, date, ["gaming", "technology reviews"],
                   ["violent", "adult"], models, widen)
    print(f"Gaming brief candidates: {len(g)} (diagnostic path, no crash ✓)")
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
