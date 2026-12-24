"""Tune Trend/Auditor planner weights on the TUNING period only.

    python tune_weights.py            # grid search, writes tuning_results.json
    python tune_weights.py --quick    # fewer dates (smoke check)

Honesty rules (brief appendix):
- Plan dates are weekly inside the tuning window [tune, test); each plan's
  earned-views window [date, date+28d) ends on/before the final-test start,
  so no final-test post is ever scored or tuned on. --final does not exist.
- For each plan date the Intel model is trained only on data available then
  (train_intel up to date-7d, the brief's single-collection-date exception).
- Same brief throughout: skincare/beauty, avoid cure, ₹10,00,000, caution 0.3.
- Earned views = views of the first k posts each bought creator actually
  published in the next 28 days; a bought post never published counts 0.
- LLM settle decisions are excluded (deterministic weights only), so the
  comparison isolates Trend/Auditor influence.
"""
import itertools, json, sys, time
import numpy as np, pandas as pd
from core import load, splits, train_intel
from agents import trends, audit
from planner import candidates, plan, TREND_W, AUDIT_W

KEY, AVOID, BUDGET, RISK = ["skincare", "beauty"], ["cure"], 1_000_000, 0.3
TREND_GRID = [0.0, 0.1, 0.2, 0.3, 0.45, 0.6]
AUDIT_GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.45]


def earned(posts, p, date):
    """Views actually earned by bought posts in [date, date+28d)."""
    if p is None:
        return 0
    total = 0
    future = posts[(posts.date >= date) & (posts.date < date + pd.Timedelta(days=28))]
    by_creator = {cid: g.views.values for cid, g in future.groupby("creator_id")}
    for cid, k in zip(p.creator_id, p.posts):
        total += int(by_creator.get(cid, np.array([]))[:k].sum())
    return total


def plan_dates(posts, quick=False):
    tune, test, end, _ = splits(posts)
    # Weekly dates whose 28-day earned window ends by the final-test start.
    dates, d = [], tune
    while d + pd.Timedelta(days=28) <= test:
        dates.append(d)
        d += pd.Timedelta(weeks=1)
    return (dates[::2] if quick else dates), tune, test


def prepare(posts, creators, dates):
    """Candidates per plan date, built only from data available that day."""
    out = []
    for d in dates:
        models, widen = train_intel(posts, d - pd.Timedelta(days=7))
        tr = trends(posts, d)
        doubt = audit(posts[posts.date < d])
        c = candidates(posts, creators, d, KEY, AVOID, models, widen,
                       hot_topics=tr, doubt_df=doubt)
        # No-Intel variant needs the baseline range in log space.
        base = (float(np.median(np.log((c.low + 1) / (c.usual + 1)))),
                float(np.median(np.log((c.high + 1) / (c.usual + 1)))))
        c_nointel = candidates(posts, creators, d, KEY, AVOID, models, widen,
                               use_intel=False, base=base,
                               hot_topics=tr, doubt_df=doubt)
        out.append((d, c, c_nointel))
        print(f"{d.date()}: {len(c)} candidates, {int(c.hot.map(bool).sum())} on a rising topic")
    return out


def score(prepared, posts, **kw):
    per_date = []
    for d, c, _ in prepared:
        p = plan(c, BUDGET, RISK, {}, **kw)
        per_date.append(earned(posts, p, d))
    return per_date


def main():
    quick = "--quick" in sys.argv
    posts, creators = load()
    dates, tune, test = plan_dates(posts, quick)
    print(f"Tuning window {tune.date()} to {test.date()} (final test starts {test.date()}); "
          f"plan dates {[str(d.date()) for d in dates]}")
    assert all(d + pd.Timedelta(days=28) <= test for d in dates)
    t0 = time.time()
    prepared = prepare(posts, creators, dates)

    results = {}
    legacy = score(prepared, posts, legacy=True)
    results["legacy (flat 5% boost, doubt>0.95 cliff)"] = legacy
    grid = {}
    for tw, aw in itertools.product(TREND_GRID, AUDIT_GRID):
        grid[(tw, aw)] = score(prepared, posts, trend_w=tw, audit_w=aw)
    print(f"\nEarned views by (trend_w, audit_w), total over {len(dates)} tuning plan dates")
    print("trend\\audit " + " ".join(f"{aw:>12}" for aw in AUDIT_GRID))
    for tw in TREND_GRID:
        print(f"{tw:<11} " + " ".join(f"{sum(grid[(tw, aw)]):>12,}" for aw in AUDIT_GRID))
    print(f"legacy total: {sum(legacy):,}  per-date {legacy}")

    chosen = (TREND_W, AUDIT_W)
    ablations = {
        "full (chosen weights)": grid[chosen],
        "without Trend Scout (trend_w=0)": grid[(0.0, chosen[1])],
        "without Campaign Auditor (audit_w=0)": grid[(chosen[0], 0.0)],
        "without either agent": grid[(0.0, 0.0)],
    }
    # Without Intel: usual-views predictions, chosen trend/audit weights.
    nointel = []
    for d, c, c_ni in prepared:
        p = plan(c_ni, BUDGET, RISK, {}, trend_w=chosen[0], audit_w=chosen[1])
        nointel.append(earned(posts, p, d))
    ablations["without Influencer Intel (usual views)"] = nointel
    print("\nAblations at chosen weights (tuning earned views):")
    for name, vals in ablations.items():
        print(f"  {name}: total {sum(vals):,}  per-date {vals}")

    best = max(grid, key=lambda k: sum(grid[k]))
    out = {
        "method": "Weekly plan dates in tuning window; 28d earned window ends "
                  "before final-test start; model retrained per date on data "
                  "available then; LLM settle excluded.",
        "tuning_window": [str(tune.date()), str(test.date())],
        "plan_dates": [str(d.date()) for d in dates],
        "brief": {"keywords": KEY, "avoid": AVOID, "budget": BUDGET, "caution": RISK},
        "chosen_weights": {"trend_w": chosen[0], "audit_w": chosen[1]},
        "legacy_total": sum(legacy), "legacy_per_date": legacy,
        "grid_totals": {f"trend={tw},audit={aw}": sum(v) for (tw, aw), v in grid.items()},
        "best_grid_cell": {"trend_w": best[0], "audit_w": best[1],
                           "total": sum(grid[best])},
        "ablations": {k: {"total": sum(v), "per_date": v} for k, v in ablations.items()},
        "seconds": round(time.time() - t0, 1),
    }
    with open("tuning_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nWrote tuning_results.json")


if __name__ == "__main__":
    main()
