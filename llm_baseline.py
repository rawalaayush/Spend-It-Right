"""200-post prompted-LLM baseline (brief appendix) — PENDING until freeze.

    python llm_baseline.py                      # dry run: prints the plan only
    python llm_baseline.py --final-after-freeze # actually calls the LLM

Why gated: the sample is final-test posts. Running it before the Day-12
freeze would spend the final test. The dry run touches no final-test post.

Method (appendix): 200 final-test posts at random (seed 42) — 100 from
creators used in training, 100 from unseen creators. The LLM gets the
caption, the date and the same 10 earlier results used for the usual
result, never the creator's name. It predicts
log((views+1)/(usual+1)); MAE is compared with Influencer Intel and the
usual-result baseline on exactly these 200 posts. Model name, prompt and
every answer are saved to llm_baseline_results.json for the report.
Needs one of GEMINI_API_KEY / GROQ_API_KEY / ANTHROPIC_API_KEY (see llm.py).
"""
import json, re, sys
import numpy as np, pandas as pd
from core import load, splits, build, train_intel, predict, SEED
from validation import LLM_BASELINE_PROMPT
import llm


def sample(posts):
    """100 seen + 100 unseen final-test posts with 10 earlier results each."""
    tune, test, end, unseen = splits(posts)
    df = build(posts[posts.date < end])
    ev = df[(df.date >= test) & (df.date < end)].copy()
    # Attach caption + the 10 earlier view counts (posts >=7 days before).
    by_creator = {cid: g for cid, g in posts.groupby("creator_id")}
    captions = {(r.creator_id, r.date): r.caption for r in posts.itertuples()}
    rows = []
    for r in ev.itertuples():
        g = by_creator[r.creator_id]
        earlier = g[g.date <= r.date - pd.Timedelta(days=7)].views.values[-10:]
        if len(earlier) < 10:
            continue
        rows.append(dict(creator_id=r.creator_id, date=r.date, y=r.y,
                         usual=r.usual, caption=captions.get((r.creator_id, r.date), ""),
                         earlier=[int(x) for x in earlier],
                         unseen=r.creator_id in unseen))
    ev = pd.DataFrame(rows)
    rng = np.random.default_rng(SEED)
    parts = []
    for flag in (False, True):
        part = ev[ev.unseen == flag]
        parts.append(part.iloc[rng.choice(len(part), 100, replace=False)])
    return pd.concat(parts).reset_index(drop=True), (tune, test, end, unseen)


def main():
    if "--final-after-freeze" not in sys.argv:
        print("PENDING: 200-post prompted-LLM baseline (100 seen + 100 unseen "
              "final-test posts, seed 42). Runs only after the Day-12 freeze, "
              "with an LLM key:\n  python llm_baseline.py --final-after-freeze\n"
              f"Prompt:\n{LLM_BASELINE_PROMPT}")
        return
    if llm.provider() is None:
        sys.exit("Set GEMINI_API_KEY (or GROQ_/ANTHROPIC_) first — see README.")
    posts, _ = load()
    samp, (tune, test, end, unseen) = sample(posts)
    models, widen = train_intel(posts, test)
    df = build(posts[posts.date < end], encoder=models.get("_encoder")).set_index(["creator_id", "date"])
    feats = df.loc[list(zip(samp.creator_id, samp.date))].reset_index()
    _, intel_mid, _ = predict(models, feats, widen)
    answers = []
    for i, r in enumerate(samp.itertuples()):
        prompt = LLM_BASELINE_PROMPT.format(
            caption=r.caption, date=str(pd.Timestamp(r.date).date()),
            earlier=", ".join(map(str, r.earlier)))
        raw = llm.ask("Reply with only one number.", prompt)
        m = re.search(r"-?\d+\.?\d*", raw or "")
        answers.append({"creator_id": r.creator_id, "date": str(pd.Timestamp(r.date).date()),
                        "unseen": bool(r.unseen), "caption": r.caption,
                        "earlier_views": r.earlier, "actual_log_ratio": round(float(r.y), 4),
                        "llm_raw_answer": raw,
                        "llm_prediction": float(m.group()) if m else None,
                        "intel_prediction": round(float(intel_mid[i]), 4)})
        print(f"{i + 1}/200 {answers[-1]['llm_prediction']}")
    ok = [a for a in answers if a["llm_prediction"] is not None]
    mae = lambda key: round(float(np.mean([abs(a["actual_log_ratio"] - a[key]) for a in ok])), 4)
    out = {"model": llm.status()["label"], "prompt": LLM_BASELINE_PROMPT,
           "n_answered": len(ok), "mae_llm": mae("llm_prediction"),
           "mae_intel_same_posts": mae("intel_prediction"),
           "mae_usual_baseline": round(float(np.mean([abs(a["actual_log_ratio"]) for a in ok])), 4),
           "tokens": dict(llm.usage), "answers": answers}
    with open("llm_baseline_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"MAE LLM {out['mae_llm']} | Intel {out['mae_intel_same_posts']} | "
          f"usual {out['mae_usual_baseline']} -> llm_baseline_results.json")


if __name__ == "__main__":
    main()
