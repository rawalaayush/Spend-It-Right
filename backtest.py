"""Trend, Auditor and spending-plan tests on the final-test window."""
import os, numpy as np, pandas as pd
from core import *
from agents import *
from planner import *

posts, creators = load()
_, test, _, _ = splits(posts)
dates = [test + pd.Timedelta(weeks=i) for i in range(5)]
rng = np.random.default_rng(SEED)
KEY, AVOID, B = ["skincare", "beauty"], ["cure"], 1_000_000
if os.path.exists("data/SYNTHETIC"):
    print("*** SYNTHETIC DATA: code check only, do not report ***")

# Trend Scout
score = {"agent": [], "last month": []}
W = pd.Timedelta(weeks=4)
for d in dates:
    t = posts.assign(tag=posts.caption.str.lower().str.findall(r"#\w+").map(set).map(list)).explode("tag")
    n = lambda a, b: t[(t.date >= a) & (t.date < b)].tag.value_counts()
    pool = n(d - 2 * W, d); pool = pool[pool >= 10].index
    at = lambda a: n(a, a + W).reindex(pool, fill_value=0) + 5
    best = set((at(d) / at(d - W)).nlargest(len(pool) // 5).index)
    score["agent"].append(len(best & set(trends(posts, d).index)))
    score["last month"].append(len(best & set((at(d - W) / at(d - 2 * W)).nlargest(10).index)))
print("Trend hits/10:", {k: np.mean(v) for k, v in score.items()}, "random: 2")

# Campaign Auditor
def alter(p, ids):
    p = p.copy()
    for j, c in enumerate(ids):
        g = p[p.creator_id == c]
        if j % 10 < 3:
            a = g.date.iloc[rng.integers(0, len(g) - 1)]
            p.loc[g.index[(g.date >= a) & (g.date < a + pd.Timedelta(days=14))], "views"] *= 5
        elif j % 10 < 6:
            a = rng.integers(0, len(g) * 2 // 3)
            p = p.drop(g.index[a:a + len(g) // 3])
        else:
            other = p[~p.creator_id.isin(ids)].sample(5, random_state=int(rng.integers(1e9)))
            p.loc[g.index[-5:], ["caption", "views"]] = other[["caption", "views"]].values
    return p

caught, base = [], []
for _ in range(20):
    ids = rng.choice(posts.creator_id.unique(), 50, replace=False)
    p = alter(posts[posts.creator_id.isin(ids)], ids[:10])
    caught.append(len(set(audit(p).doubt.nlargest(10).index) & set(ids[:10])))
    jump = p.groupby("creator_id").views.apply(lambda v: np.minimum(v.values[1:], v.values[:-1]).max() / (v.median() + 1))
    base.append(len(set(jump.nlargest(10).index) & set(ids[:10])))
print(f"Auditor caught/10: {np.mean(caught):.1f} | jump rule: {np.mean(base):.1f}")

# Spending plan
models, widen = train_intel(posts, test)
df = build(posts[posts.date < test]); base_range = tuple(np.quantile(df.y, [.1, .9]))

def earned(p, d, bad=()):
    total = 0
    for c, k in zip(p.creator_id, p.posts):
        if c not in bad:
            total += posts[(posts.creator_id == c) & (posts.date >= d) & (posts.date < d + W)].views.iloc[:k].sum()
    return total

def most_followed(c):
    n, spent = {}, 0
    for _ in range(3):
        for x in c.sort_values("followers", ascending=False).itertuples():
            k = n.get(x.creator_id, 0)
            mega = sum(c.set_index("creator_id").followers[i] >= 1e6 for i in n)
            if spent + x.cost <= B and (k + 1) * x.cost <= .35 * B and not (k == 0 and x.followers >= 1e6 and mega >= 2):
                n[x.creator_id] = k + 1; spent += x.cost
    return pd.DataFrame({"creator_id": list(n), "posts": list(n.values())})

runs = {"full": {}, "no trend": dict(use_trend=False), "no audit": dict(use_audit=False), "no intel": dict(use_intel=False),
        "planner baseline": dict(use_intel=False, use_trend=False, use_audit=False)}
rows, audit_rows = [], []
for d in dates:
    make = lambda p=posts, **kw: candidates(p, creators, d, KEY, AVOID, models, widen, base=base_range, **kw)
    row = {"date": d.date()}
    for name, kw in runs.items():
        c = make(**kw); p = plan(c, B)
        row[name] = 0 if p is None else earned(p, d)
        if name == "full": row["most followed"] = earned(most_followed(c), d)
    rows.append(row)
    elig = make(use_trend=False).creator_id.values
    bad = rng.choice(elig, len(elig) // 5, replace=False)
    old = posts.date < d
    changed = pd.concat([alter(posts[old], bad), posts[~old]]).sort_values(["creator_id", "date"])
    r = {"date": d.date()}
    for name, flag in [("with audit", True), ("without audit", False)]:
        p = plan(make(changed, use_audit=flag), B)
        r[name] = 0 if p is None else earned(p, d, set(bad))
    audit_rows.append(r)
for title, data in [("Plan views", rows), ("With 20% altered creators", audit_rows)]:
    t = pd.DataFrame(data).set_index("date"); t.loc["TOTAL"] = t.sum()
    print(f"\n{title}\n{t.astype(int).to_string()}")
