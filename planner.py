import re
import numpy as np, pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
from core import *
from agents import *

PRICES = [(10_000, 5_000), (50_000, 12_000), (250_000, 40_000), (1_000_000, 120_000), (np.inf, 300_000)]
RATE_CARD = sorted({p for _, p in PRICES})
price = lambda followers: next(p for limit, p in PRICES if followers < limit)


def _has(text, words):
    return any(re.search(rf"\b{re.escape(w.strip().lower())}\b", text) for w in words if w.strip())


def _eligible(posts, creators, date, doubt=None):
    """Creators with enough usable history, before topic/avoid filtering.
    Pass a precomputed audit() frame as `doubt` to avoid recomputing it
    on every candidates()/funnel() call (the app caches it once)."""
    past = posts[posts.date < date]
    followers = creators.set_index("creator_id").followers
    if doubt is None:
        doubt = audit(past)
    for cid, g in past.groupby("creator_id"):
        seen = g[g.date <= date - pd.Timedelta(days=7)]
        recent = g[g.date >= date - pd.Timedelta(days=28)]
        if len(seen) < 10 or len(recent) < 3 or cid not in doubt.index or cid not in followers.index:
            continue
        yield cid, g, seen, recent, followers, doubt


def candidates(posts, creators, date, keywords, avoid, models, widen, use_trend=True, use_audit=True, use_intel=True, base=(0, 0), hot_topics=None, doubt_df=None):
    # hot_topics/doubt_df: optional precomputed trends()/audit() results.
    # Callers that alter posts (backtest) must NOT pass them.
    hot = set(hot_topics) if (use_trend and hot_topics is not None) else \
        set(trends(posts, date).index) if use_trend else set()
    meta = creators.set_index("creator_id")
    rows = []
    for cid, g, seen, recent, followers, doubt in _eligible(posts, creators, date, doubt_df):
        tail = g.caption.tail(20)
        if not fits(" ".join(tail), keywords, avoid):
            continue
        tags = set(" ".join(recent.caption).lower().split())
        row = dict(history_features(seen, date), creator_id=cid, followers=followers[cid],
                   hot=sorted(hot & tags), concern=doubt.why[cid],
                   spike=float(doubt["spike"][cid]), gap=float(doubt["gap"][cid]),
                   shift=float(doubt["shift"][cid]),
                   topic_fit=float(np.mean([_has(t.lower(), keywords) for t in tail])) if len(tail) else 0.0)
        row["doubt"] = float(doubt.doubt[cid]) if use_audit else 0.0
        for col, src in (("creator_name", "name"), ("handle", "handle")):
            row[col] = meta[src][cid] if src in meta.columns and pd.notna(meta[src][cid]) else ""
        rows.append(row)
    c = pd.DataFrame(rows)
    if c.empty:
        return c
    lo, mid, hi = predict(models, c, widen) if use_intel else (np.full(len(c), base[0]), np.zeros(len(c)), np.full(len(c), base[1]))
    for name, v in [("low", lo), ("expected", mid), ("high", hi)]:
        c[name] = np.maximum(np.expm1(v + c.log_usual), 0)
    c["cost"] = c.followers.map(price)
    c["uplift"] = c.expected / (c.usual + 1) - 1
    c["views_per_rupee"] = c.expected / c.cost
    return c


def funnel(posts, creators, date, keywords, avoid, budget, doubt_df=None):
    """Why a brief produced few/no candidates: counts at each filter stage."""
    counts = {"Creators in data": int(creators.creator_id.nunique())}
    stage = dict.fromkeys(
        ["Enough history + posted in last 28 days", "Match a brief topic",
         "Pass the avoid list", "Affordable (one post ≤ 35% of budget)"], 0)
    for cid, g, seen, recent, followers, doubt in _eligible(posts, creators, date, doubt_df):
        stage["Enough history + posted in last 28 days"] += 1
        text = " ".join(g.caption.tail(20)).lower()
        if not _has(text, keywords):
            continue
        stage["Match a brief topic"] += 1
        if _has(text, avoid):
            continue
        stage["Pass the avoid list"] += 1
        if price(followers[cid]) <= 0.35 * budget:
            stage["Affordable (one post ≤ 35% of budget)"] += 1
    counts.update(stage)
    recent = posts[(posts.date < date) & (posts.date >= date - pd.Timedelta(weeks=8))]
    tags = recent.caption.str.lower().str.findall(r"#\w+").explode().dropna()
    nearest = [t.lstrip("#") for t in tags.value_counts().head(12).index]
    return counts, nearest


def _indian(x):
    """Indian digit grouping: 1000000 -> 10,00,000 (not 1,000,000)."""
    x = int(round(x)); s = str(abs(x))
    if len(s) > 3:
        head, tail, parts = s[:-3], s[-3:], []
        while len(head) > 2:
            parts.insert(0, head[-2:]); head = head[:-2]
        s = ",".join(([head] if head else []) + parts + [tail])
    return ("-" if x < 0 else "") + s


def constraint_check(p, budget):
    """(label, ok, detail) for every brief limit, computed from the actual plan."""
    if p is None or not len(p):
        return [("Plan exists", False, "no creators chosen")]
    per_post = p.amount / p.posts
    return [
        ("At least 4 creators", len(p) >= 4, f"{len(p)} creators"),
        ("At most 3 posts per creator", bool((p.posts <= 3).all()),
         f"max {int(p.posts.max())} post" + ("" if int(p.posts.max()) == 1 else "s")),
        ("At most 35% of budget per creator", bool((p.amount <= 0.35 * budget + 1).all()),
         f"max {p.amount.max() / budget:.0%} of budget"),
        ("At most 2 creators with 10L+ followers", int((p.followers >= 1_000_000).sum()) <= 2,
         f"{int((p.followers >= 1_000_000).sum())} such creators"),
        ("Prices from the rate card", bool(per_post.isin(RATE_CARD).all()),
         "₹" + "/₹".join(_indian(x) for x in sorted(per_post.unique())) + " per post"),
        ("Spend within budget", bool(p.amount.sum() <= budget),
         f"₹{_indian(p.amount.sum())} of ₹{_indian(budget)}"),
    ]


def plan(c, budget, risk=0.3, decisions={}):
    """Integer program: pick (creator, 1-3 posts) to maximise risk-adjusted views."""
    opts = [(i, k) for i in c.index for k in (1, 2, 3) if k * c.cost[i] <= 0.35 * budget]
    if not opts:
        return None
    i = np.array([o[0] for o in opts]); k = np.array([o[1] for o in opts])
    boost = 1 + 0.05 * c.hot.map(bool).loc[i].values          # tune these two weights
    trust = 1 - 0.7 * (c.doubt.loc[i].values > 0.95)
    llm = np.array([{'drop': 0, 'reduce': .6}.get(decisions.get(x, {}).get('decision'), 1) for x in c.creator_id.loc[i]])
    trust = np.where(np.isin(c.creator_id.loc[i], list(decisions)), llm, trust)
    value = k * (c.expected.loc[i].values * boost - risk * (c.high - c.low).loc[i].values / 2) * trust
    cost = k * c.cost.loc[i].values
    one = np.array([(i == j).astype(float) for j in c.index])
    mega = (c.followers.loc[i].values >= 1_000_000).astype(float)
    cons = [LinearConstraint(cost[None, :], 0, budget), LinearConstraint(one, 0, 1),
            LinearConstraint(np.ones((1, len(opts))), 4, np.inf), LinearConstraint(mega[None, :], 0, 2)]
    res = milp(-value, constraints=cons, integrality=np.ones(len(opts)), bounds=Bounds(0, (trust > 0).astype(float)),
               options={"time_limit": 30})
    if res.x is None:
        return None
    chosen = res.x > 0.5
    out = c.loc[i[chosen]].copy()
    out["posts"] = k[chosen]; out["amount"] = cost[chosen]
    for col in ("low", "expected", "high"):
        out[col] *= out.posts
    return out
