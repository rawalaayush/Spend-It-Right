import numpy as np, pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
from core import *
from agents import *

PRICES = [(10_000, 5_000), (50_000, 12_000), (250_000, 40_000), (1_000_000, 120_000), (np.inf, 300_000)]
price = lambda followers: next(p for limit, p in PRICES if followers < limit)

def candidates(posts, creators, date, keywords, avoid, models, widen, use_trend=True, use_audit=True, use_intel=True, base=(0, 0)):
    past = posts[posts.date < date]
    followers = creators.set_index("creator_id").followers
    hot = set(trends(posts, date).index) if use_trend else set()
    doubt = audit(past)
    if not use_audit:
        doubt['doubt'] = 0.0
    rows = []
    for cid, g in past.groupby("creator_id"):
        seen = g[g.date <= date - pd.Timedelta(days=7)]
        recent = g[g.date >= date - pd.Timedelta(days=28)]
        if len(seen) < 10 or len(recent) < 3 or cid not in doubt.index or cid not in followers.index:
            continue
        if not fits(" ".join(g.caption.tail(20)), keywords, avoid):
            continue
        tags = set(" ".join(recent.caption).lower().split())
        rows.append(dict(history_features(seen, date), creator_id=cid, followers=followers[cid],
                         hot=sorted(hot & tags), doubt=doubt.doubt[cid], concern=doubt.why[cid]))
    c = pd.DataFrame(rows)
    if c.empty:
        return c
    lo, mid, hi = predict(models, c, widen) if use_intel else (np.full(len(c), base[0]), np.zeros(len(c)), np.full(len(c), base[1]))
    for name, v in [("low", lo), ("expected", mid), ("high", hi)]:
        c[name] = np.maximum(np.expm1(v + c.log_usual), 0)
    c["cost"] = c.followers.map(price)
    return c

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
