"""Caption-feature experiment for Influencer Intel — TUNING window only.

    python caption_experiment.py            # prediction variants + spending
    python caption_experiment.py --no-spending

Variants (core.FEAT_SETS):
  history          current model (6 history features)
  caption_simple   + target post caption stats/keywords
  caption          + caption stats + TF-IDF SVD (24)
  profile          + creator recent-caption profile (planner-known proxy)
  caption_profile  + both

Honesty rules:
- Final test window never scored/tuned on; eval = tuning window only.
- TF-IDF/SVD fitted only on seen creators' captions before tune-8 weeks
  (the training window for this evaluation); unseen creators transform-only.
- Same train/calibrate split as train_intel(posts, tune): fit before
  tune-8wk, calibrate 80% range on [tune-8wk, tune), evaluate [tune, test).
- Target caption is known at publish time (appendix LLM baseline also gets
  it). Planner cannot know the future sponsored caption, so spending plans
  feed the recent-caption profile into cap_* slots (proxy) — tested as-is.
- Spending: 5 weekly tuning plan dates, model retrained per date on data
  available then (encoder refit per date on its training window), earned
  views in next 28 days ending before final-test start. LLM settle excluded.
Writes caption_experiment_results.json.
"""
import json, sys, time
import numpy as np, pandas as pd
from core import (load, splits, build, fit, predict, train_intel, CaptionSVD,
                  FEAT_SETS, SEED)
from agents import trends, audit
from planner import candidates, plan
from validation import earned, most_followed, KEY, AVOID, BUDGET, RISK

VARIANTS = ["history", "caption_simple", "caption", "profile", "caption_profile"]


def boot_ci(part, gain_values, rng, n=1000):
    """Creator-resampled bootstrap CI for mean per-post gain."""
    s = pd.DataFrame({"c": part.creator_id.values, "g": gain_values}) \
        .groupby("c").g.agg(["sum", "count"]).values
    boot = []
    for _ in range(n):
        t = s[rng.integers(0, len(s), len(s))].sum(0)
        boot.append(t[0] / t[1])
    return [round(float(x), 4) for x in np.quantile(boot, [.025, .975])]


def prediction_experiment(posts, tune, test, unseen):
    cut = tune - pd.Timedelta(weeks=8)
    encoder = CaptionSVD().fit(
        posts[(posts.date < cut) & ~posts.creator_id.isin(unseen)].caption.values)
    df = build(posts[posts.date < test], encoder=encoder)
    train = df[(df.date < cut) & ~df.creator_id.isin(unseen)]
    cal = df[(df.date >= cut) & (df.date < tune) & ~df.creator_id.isin(unseen)]
    ev = df[df.date >= tune]
    base_lo, base_hi = np.quantile(
        df[(df.date < tune) & ~df.creator_id.isin(unseen)].y, [.1, .9])
    rng = np.random.default_rng(SEED)
    preds, out, fitted = {}, {}, {}
    for variant in VARIANTS:
        t0 = time.time()
        models = fit(train, FEAT_SETS[variant])
        models["_feats"] = FEAT_SETS[variant]
        lo_c, _, hi_c = predict(models, cal)
        widen = float(np.quantile(np.maximum(lo_c - cal.y, cal.y - hi_c), 0.8))
        lo, mid, hi = predict(models, ev, widen)
        preds[variant] = mid
        fitted[variant] = models
        out[variant] = {"widen": round(widen, 4), "seconds": round(time.time() - t0, 1)}
        print(f"{variant}: trained in {out[variant]['seconds']}s, widen {widen:.4f}")
    for name, mask in [("later_posts", ~ev.creator_id.isin(unseen)),
                       ("unseen_creators", ev.creator_id.isin(unseen))]:
        part = ev[mask]
        idx = np.flatnonzero(mask.values)
        mae_base = float(part.y.abs().mean())
        for variant in VARIANTS:
            mid = preds[variant][idx]
            err = np.abs(part.y.values - mid)
            mae = float(err.mean())
            row = {
                "n_posts": int(len(part)),
                "mae": round(mae, 4),
                "mae_usual_baseline": round(mae_base, 4),
                "improvement_vs_usual": round(mae_base - mae, 4),
                "ci95_vs_usual": boot_ci(part, part.y.abs().values - err, rng),
            }
            if variant != "history":
                err_hist = np.abs(part.y.values - preds["history"][idx])
                row["improvement_vs_history"] = round(float(err_hist.mean() - mae), 4)
                row["ci95_vs_history"] = boot_ci(part, err_hist - err, rng)
            out[variant][name] = row
            print(f"  {name} {variant}: MAE {mae:.4f} vs usual {mae_base:.4f} "
                  f"CI {row['ci95_vs_usual']}" +
                  (f" vs history {row['improvement_vs_history']:+.4f} "
                   f"CI {row['ci95_vs_history']}" if variant != "history" else ""))
    # Coverage/width per variant (recompute lo/hi with each widen).
    for variant in VARIANTS:
        models = fitted[variant]
        widen = out[variant]["widen"]
        for name, mask in [("later_posts", ~ev.creator_id.isin(unseen)),
                           ("unseen_creators", ev.creator_id.isin(unseen))]:
            part = ev[mask]
            lo, _, hi = predict(models, part, widen)
            out[variant][name]["coverage_80"] = round(
                float(((part.y.values >= lo) & (part.y.values <= hi)).mean()), 4)
            out[variant][name]["range_width"] = round(float(np.mean(hi - lo)), 4)
            out[variant][name]["baseline_range_width"] = round(float(base_hi - base_lo), 4)
    return out


def spending_experiment(posts, creators, tune, test, variants):
    """Earned views per Intel variant (planner proxy for cap_* slots)."""
    dates, d = [], tune
    while d + pd.Timedelta(days=28) <= test:
        dates.append(d)
        d += pd.Timedelta(weeks=1)
    per_date = {v: [] for v in variants + ["planner_baseline", "most_followed"]}
    for d in dates:
        tr, doubt = trends(posts, d), audit(posts[posts.date < d])
        # Baseline range from history model calibration window, as validation.py.
        models_h, widen_h = train_intel(posts, d - pd.Timedelta(days=7), variant="history")
        df_h = build(posts[posts.date < d - pd.Timedelta(days=7)])
        _, _, _, unseen = splits(posts)
        base_range = tuple(np.quantile(
            df_h[~df_h.creator_id.isin(unseen)].y, [.1, .9]))
        for variant in variants:
            models, widen = (models_h, widen_h) if variant == "history" else \
                train_intel(posts, d - pd.Timedelta(days=7), variant=variant)
            c = candidates(posts, creators, d, KEY, AVOID, models, widen,
                           hot_topics=tr, doubt_df=doubt)
            per_date[variant].append(earned(posts, plan(c, BUDGET, RISK, {}), d))
            if variant == variants[0]:
                c_base = candidates(posts, creators, d, KEY, AVOID, models, widen,
                                    use_trend=False, use_audit=False, use_intel=False,
                                    base=base_range, hot_topics=tr, doubt_df=doubt)
                per_date["planner_baseline"].append(
                    earned(posts, plan(c_base, BUDGET, RISK, {}, trend_w=0, audit_w=0), d))
                per_date["most_followed"].append(earned(posts, most_followed(c), d))
        print(f"spending {d.date()}: " +
              ", ".join(f"{v} {per_date[v][-1]:,}" for v in per_date))
    return {"plan_dates": [str(x.date()) for x in dates],
            "variants": {v: {"total": int(sum(per_date[v])), "per_date": per_date[v]}
                         for v in per_date},
            "note": "cap_* slots fed with recent-caption profile proxy at plan "
                    "time; LLM settle excluded; encoder refit per date on its "
                    "training window only."}


def main():
    t0 = time.time()
    posts, creators = load()
    tune, test, end, unseen = splits(posts)
    print(f"Tuning {tune.date()}..{test.date()} | final test {test.date()}.."
          f"{end.date()} (NOT used) | unseen {len(unseen)}")
    out = {"window": "tuning",
           "disclaimer": "Tuning window only — final test never used.",
           "prediction": prediction_experiment(posts, tune, test, unseen)}
    if "--no-spending" not in sys.argv:
        spend_variants = ["history", "caption", "profile", "caption_profile"]
        out["spending"] = spending_experiment(posts, creators, tune, test, spend_variants)
    out["seconds"] = round(time.time() - t0, 1)
    with open("caption_experiment_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote caption_experiment_results.json in {out['seconds']}s")


if __name__ == "__main__":
    main()
