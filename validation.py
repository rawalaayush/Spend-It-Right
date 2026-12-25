"""Tuning-window validation vs baselines -> validation_results.json.

    python validation.py

HONESTY RULES (brief appendix):
- TUNING window only. The final test window is never scored, tuned on, or
  even read for outcomes here; it is run once after freezing (Day 12) via
  evaluate.py --final / backtest.py. Every outcome window below ends on or
  before the final-test start.
- Influencer Intel: MAE on log((views+1)/(usual+1)) vs the usual-result
  baseline (predict 0), later posts + unseen creators, bootstrap 95% CI
  resampling creators, 80% range coverage/width vs baseline range.
- Trend Scout: 5 weekly forecast dates in tuning; top-10 topics vs the
  fastest-growing 20% (growth = (next 4wk + 5)/(last 4wk + 5), topics with
  >=10 posts in previous 8 weeks); baselines last-month growers + random 2/10.
- Campaign Auditor: appendix planted-problem test on histories truncated
  before the final-test start (50 creators, 10 altered, 20 draws, flag 10).
- Spending plan: same 5 tuning plan dates/brief as tune_weights.py; earned
  views in next 28 days; full vs most-followed vs planner baseline (usual
  views + baseline range, no agents) vs ablations. LLM settle excluded.
- The 200-post prompted-LLM baseline is PENDING (see llm_baseline.py); it
  uses final-test posts, so it runs only after freezing, with a key.
"""
import json, time
import numpy as np, pandas as pd
from core import load, splits, build, train_intel, predict, SEED
from agents import trends, audit
from planner import candidates, plan, price, TREND_W, AUDIT_W, _indian

KEY, AVOID, BUDGET, RISK = ["skincare", "beauty"], ["cure"], 1_000_000, 0.3
W4 = pd.Timedelta(weeks=4)


def intel_validation(posts, tune, test, unseen):
    """Same method as evaluate.py tuning mode, returned as data."""
    models, widen = train_intel(posts, tune)
    df = build(posts[posts.date < test], encoder=models.get('_encoder'))
    ev = df[df.date >= tune]
    train_y = df[(df.date < tune) & ~df.creator_id.isin(unseen)].y
    base_lo, base_hi = np.quantile(train_y, [.1, .9])
    rng = np.random.default_rng(SEED)
    out = {}
    for name, part in [("later_posts", ev[~ev.creator_id.isin(unseen)]),
                       ("unseen_creators", ev[ev.creator_id.isin(unseen)])]:
        lo, mid, hi = predict(models, part, widen)
        gain = pd.DataFrame({"c": part.creator_id.values,
                             "g": part.y.abs().values - np.abs(part.y.values - mid)})
        s = gain.groupby("c").g.agg(["sum", "count"]).values
        boot = []
        for _ in range(1000):  # resample creators, brief appendix
            t = s[rng.integers(0, len(s), len(s))].sum(0)
            boot.append(t[0] / t[1])
        mae_model = float(np.abs(part.y.values - mid).mean())
        mae_base = float(part.y.abs().mean())
        out[name] = {
            "n_posts": int(len(part)), "n_creators": int(part.creator_id.nunique()),
            "mae_model": round(mae_model, 4), "mae_usual_baseline": round(mae_base, 4),
            "improvement": round(mae_base - mae_model, 4),
            "improvement_ci95": [round(float(x), 4) for x in np.quantile(boot, [.025, .975])],
            "clear_win_vs_usual": bool(np.quantile(boot, .025) > 0),
            "coverage_80": round(float(((part.y.values >= lo) & (part.y.values <= hi)).mean()), 4),
            "range_width": round(float(np.mean(hi - lo)), 4),
            "baseline_range_width": round(float(base_hi - base_lo), 4),
        }
    out["baseline_range_log"] = [round(float(base_lo), 4), round(float(base_hi), 4)]
    out["variant"] = models.get("_variant", "history")
    out["features"] = ("history + target-caption stats/TF-IDF SVD + creator "
                       "recent-caption profile (planner feeds profile as proxy "
                       "for the unknown future caption); TF-IDF/SVD fitted only "
                       "on training-window captions of seen creators. Variant "
                       "comparison: caption_experiment.py / "
                       "caption_experiment_results.json")
    return out, (float(base_lo), float(base_hi))


def trend_validation(posts, tune, test):
    dates = [tune + pd.Timedelta(weeks=i) for i in range(5)]
    assert all(d + W4 <= test for d in dates), "outcome window must end before final test"
    # Hashtag counts only; outcome counts are tuning-period posts (< test).
    p = posts[posts.date < test]
    tags = p.caption.str.lower().str.findall(r"#\w+").map(lambda x: list(set(x)))
    t = pd.DataFrame({"date": np.repeat(p.date.values, tags.str.len()),
                      "tag": [x for xs in tags for x in xs]})
    def count(a, b):
        return t[(t.date >= a) & (t.date < b)].tag.value_counts()
    rows = []
    for d in dates:
        pool = count(d - 2 * W4, d)
        pool = pool[pool >= 10].index          # >=10 posts in previous 8 weeks
        at = lambda a: count(a, a + W4).reindex(pool, fill_value=0) + 5
        growth = at(d) / at(d - W4)
        best = set(growth.nlargest(max(1, len(pool) // 5)).index)  # fastest 20%
        agent_top10 = list(trends(posts, d).index)
        last_month = list((at(d - W4) / at(d - 2 * W4)).nlargest(10).index)
        rows.append({"date": str(d.date()), "topics_in_pool": int(len(pool)),
                     "agent_hits_of_10": int(len(best & set(agent_top10))),
                     "last_month_hits_of_10": int(len(best & set(last_month))),
                     "agent_top10": agent_top10})
        print(f"trend {d.date()}: pool {len(pool)}, agent {rows[-1]['agent_hits_of_10']}/10, "
              f"last-month {rows[-1]['last_month_hits_of_10']}/10")
    return {"forecast_dates": [r["date"] for r in rows], "per_date": rows,
            "agent_mean_hits": round(float(np.mean([r["agent_hits_of_10"] for r in rows])), 2),
            "last_month_mean_hits": round(float(np.mean([r["last_month_hits_of_10"] for r in rows])), 2),
            "random_mean_hits": 2.0}


def alter(posts50, altered_ids, all_posts, rng):
    """Appendix alterations. Returns (altered frame, {creator: type})."""
    p = posts50.copy()
    kinds = {}
    for j, cid in enumerate(altered_ids):
        g = p[p.creator_id == cid]
        if j < 3:      # spike: x5 views in a random 2-week period, >=2 posts
            kinds[cid] = "spike"
            for _ in range(50):
                a = g.date.iloc[rng.integers(0, len(g) - 1)]
                idx = g.index[(g.date >= a) & (g.date < a + pd.Timedelta(days=14))]
                if len(idx) >= 2:
                    break
            p.loc[idx, "views"] = p.loc[idx, "views"] * 5
        elif j < 6:    # gap: delete one continuous third of the history
            kinds[cid] = "gap"
            a = int(rng.integers(0, max(1, len(g) * 2 // 3)))
            p = p.drop(g.index[a:a + len(g) // 3])
        else:          # shift: last 5 posts replaced by another creator's
            kinds[cid] = "shift"
            donors = [c for c in all_posts.creator_id.unique() if c not in set(altered_ids)]
            donor = all_posts[all_posts.creator_id == donors[rng.integers(len(donors))]]
            other = donor.sample(5, random_state=int(rng.integers(1e9)))
            p.loc[g.index[-5:], ["caption", "views"]] = other[["caption", "views"]].values
    return p, kinds


def auditor_validation(posts, test):
    hist = posts[posts.date < test]           # truncate: no final-test leakage
    rng = np.random.default_rng(SEED)
    counts = hist.groupby("creator_id").size()
    ids_all = counts[counts >= 20].index.values  # need history to alter/audit
    caught, base, by_type, base_by_type = [], [], {}, {}
    for draw in range(20):
        ids = rng.choice(ids_all, 50, replace=False)
        altered = list(ids[:10])
        p, kinds = alter(hist[hist.creator_id.isin(ids)], altered, hist, rng)
        flagged = set(audit(p).doubt.nlargest(10).index)
        jump = p.groupby("creator_id").views.apply(
            lambda v: np.minimum(v.values[1:], v.values[:-1]).max() / (v.median() + 1))
        base_flagged = set(jump.nlargest(10).index)
        caught.append(len(flagged & set(altered)))
        base.append(len(base_flagged & set(altered)))
        for cid, kind in kinds.items():
            by_type.setdefault(kind, []).append(cid in flagged)
            base_by_type.setdefault(kind, []).append(cid in base_flagged)
    # Per-type: mean caught out of that type's count per draw (3/3/4).
    per_type = {k: {"caught_mean": round(float(np.mean(
                        [sum(v[i:i + n]) for i in range(0, len(v), n)])), 2),
                    "of": n,
                    "jump_baseline_mean": round(float(np.mean(
                        [sum(base_by_type[k][i:i + n]) for i in range(0, len(v), n)])), 2)}
                for k, v in by_type.items() for n in [3 if k in ("spike", "gap") else 4]}
    print(f"auditor: caught {np.mean(caught):.2f}/10 vs jump {np.mean(base):.2f}/10; {per_type}")
    return {"draws": 20, "creators_per_draw": 50, "altered_per_draw": 10,
            "caught_mean_of_10": round(float(np.mean(caught)), 2),
            "jump_baseline_mean_of_10": round(float(np.mean(base)), 2),
            "per_draw_caught": [int(x) for x in caught],
            "per_draw_jump_baseline": [int(x) for x in base],
            "by_type": per_type,
            "histories_truncated_before": str(test.date())}


def earned(posts, p, date):
    if p is None:
        return 0
    future = posts[(posts.date >= date) & (posts.date < date + pd.Timedelta(days=28))]
    by_creator = {cid: g.views.values for cid, g in future.groupby("creator_id")}
    return int(sum(by_creator.get(cid, np.array([]))[:k].sum()
                   for cid, k in zip(p.creator_id, p.posts)))


def most_followed(c):
    """Appendix baseline: most-followed first, 1 post each round, limits kept."""
    n, spent = {}, 0
    followers = c.set_index("creator_id").followers
    for _ in range(3):
        for x in c.sort_values("followers", ascending=False).itertuples():
            k = n.get(x.creator_id, 0)
            mega = sum(followers[i] >= 1e6 for i in n)
            if (spent + x.cost <= BUDGET and (k + 1) * x.cost <= .35 * BUDGET
                    and not (k == 0 and x.followers >= 1e6 and mega >= 2)):
                n[x.creator_id] = k + 1
                spent += x.cost
    return pd.DataFrame({"creator_id": list(n), "posts": list(n.values())})


def spending_validation(posts, creators, tune, test, base_range):
    dates, d = [], tune
    while d + pd.Timedelta(days=28) <= test:
        dates.append(d)
        d += pd.Timedelta(weeks=1)
    variants = ["full", "most_followed", "planner_baseline",
                "without_trend", "without_auditor", "without_intel"]
    per_date = {v: [] for v in variants}
    for d in dates:
        models, widen = train_intel(posts, d - pd.Timedelta(days=7))
        tr, doubt = trends(posts, d), audit(posts[posts.date < d])
        c = candidates(posts, creators, d, KEY, AVOID, models, widen,
                       hot_topics=tr, doubt_df=doubt)
        c_base = candidates(posts, creators, d, KEY, AVOID, models, widen,
                            use_trend=False, use_audit=False, use_intel=False,
                            base=base_range, hot_topics=tr, doubt_df=doubt)
        c_nointel = candidates(posts, creators, d, KEY, AVOID, models, widen,
                               use_intel=False, base=base_range,
                               hot_topics=tr, doubt_df=doubt)
        plans = {
            "full": plan(c, BUDGET, RISK, {}),
            "most_followed": most_followed(c),
            "planner_baseline": plan(c_base, BUDGET, RISK, {}, trend_w=0, audit_w=0),
            "without_trend": plan(c, BUDGET, RISK, {}, trend_w=0),
            "without_auditor": plan(c, BUDGET, RISK, {}, audit_w=0),
            "without_intel": plan(c_nointel, BUDGET, RISK, {}),
        }
        for v in variants:
            per_date[v].append(earned(posts, plans[v], d))
        print(f"spending {d.date()}: " +
              ", ".join(f"{v} {per_date[v][-1]:,}" for v in variants))
    return {"plan_dates": [str(x.date()) for x in dates],
            "brief": {"keywords": KEY, "avoid": AVOID, "budget": BUDGET, "caution": RISK},
            "weights": {"trend_w": TREND_W, "audit_w": AUDIT_W},
            "variants": {v: {"total": int(sum(per_date[v])), "per_date": per_date[v]}
                         for v in variants},
            "note": "LLM settle excluded (deterministic). Planner baseline = usual "
                    "views + baseline 80% range, no Trend/Auditor/Intel. "
                    "No-Intel here uses the appendix baseline range, so its total "
                    "can differ slightly from tuning_results.json (median range)."}


def data_summary(posts, creators, tune, test, end, unseen):
    per = posts.groupby("creator_id").agg(n=("views", "size"),
                                          span_days=("date", lambda s: (s.max() - s.min()).days))
    bands = creators.followers.map(price).value_counts().sort_index()
    return {
        "creators": int(creators.creator_id.nunique()),
        "posts": int(len(posts)),
        "posts_date_range": [str(posts.date.min().date()), str(posts.date.max().date())],
        "creators_with_40plus_posts": int((per.n >= 40).sum()),
        "creators_spanning_12plus_months": int((per.span_days >= 365).sum()),
        "price_bands_present": {f"₹{_indian(k)}": int(v) for k, v in bands.items()},
        "result_measure": "views",
        "seed": SEED,
        "unseen_creators": int(len(unseen)),
        "unseen_creator_ids": sorted(unseen),
        "split_dates": {"training_before": str(tune.date()),
                        "tuning": [str(tune.date()), str(test.date())],
                        "final_test": [str(test.date()), str(end.date())],
                        "note": "end = last post date - 30 days (single-collection-date rule)"},
        "collected": (sorted(creators["collected"].astype(str).unique())
                      if "collected" in creators else []),
        "leakage_rules": [
            "Features use only posts published >=7 days before the prediction date",
            "Follower count used for rate card / most-followed baseline only, never a model input",
            "Unseen creators (10%, seed 42) excluded from Intel training and calibration",
            "All validation outcome windows end on/before the final-test start",
        ],
    }


LLM_BASELINE_PROMPT = (
    "You predict a creator's next post views. Given the caption, date, and the "
    "creator's 10 earlier post view counts (oldest to newest), reply with ONLY "
    "one number: log((predicted views + 1) / (usual views + 1)), where usual "
    "views is the median of the 10 earlier counts. No other text.\n"
    "Caption: {caption}\nDate: {date}\nEarlier views: {earlier}")


def main():
    t0 = time.time()
    posts, creators = load()
    tune, test, end, unseen = splits(posts)
    print(f"Tuning {tune.date()}..{test.date()} | final test {test.date()}..{end.date()} "
          f"(NOT used) | unseen {len(unseen)} creators")
    intel, base_range = intel_validation(posts, tune, test, unseen)
    for k in ("later_posts", "unseen_creators"):
        r = intel[k]
        print(f"intel {k}: MAE {r['mae_model']} vs usual {r['mae_usual_baseline']} "
              f"CI {r['improvement_ci95']} coverage {r['coverage_80']:.1%}")
    out = {
        "window": "tuning",
        "disclaimer": "Tuning window only — final test is run once after freezing "
                      "(Day 12). Do not report these as final-test scores.",
        "generated_by": "validation.py",
        "data": data_summary(posts, creators, tune, test, end, unseen),
        "influencer_intel": intel,
        "trend_scout": trend_validation(posts, tune, test),
        "campaign_auditor": auditor_validation(posts, test),
        "spending_plan": spending_validation(posts, creators, tune, test, base_range),
        "llm_baseline": {
            "status": "PENDING — runs after freeze with an LLM key (llm_baseline.py)",
            "plan": "200 final-test posts (100 seen + 100 unseen creators, seed 42); "
                    "prompt gives caption, date and 10 earlier results, never the "
                    "creator name; publish model name, prompt and all answers.",
            "prompt": LLM_BASELINE_PROMPT,
        },
        "seconds": round(time.time() - t0, 1),
    }
    with open("validation_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote validation_results.json in {out['seconds']}s")


if __name__ == "__main__":
    main()
