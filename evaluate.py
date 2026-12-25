"""python evaluate.py          -> tuning scores (use until Day 12)
   python evaluate.py --final  -> final test (run once, after freezing)"""
import sys, numpy as np, pandas as pd
from core import *

posts, _ = load()
tune, test, end, unseen = splits(posts)
start, stop = (test, end) if "--final" in sys.argv else (tune, test)
models, widen = train_intel(posts, start)
df = build(posts[posts.date < stop], encoder=models.get('_encoder'))
ev = df[df.date >= start]
base_lo, base_hi = np.quantile(df[(df.date < tune) & ~df.creator_id.isin(unseen)].y, [.1, .9])
rng = np.random.default_rng(SEED)

for name, part in [("later posts", ev[~ev.creator_id.isin(unseen)]),
                   ("unseen creators", ev[ev.creator_id.isin(unseen)])]:
    lo, mid, hi = predict(models, part, widen)
    gain = pd.DataFrame({"c": part.creator_id, "g": part.y.abs() - (part.y - mid).abs()})
    s = gain.groupby("c").g.agg(["sum", "count"]).values
    boot = []
    for _ in range(1000):
        t = s[rng.integers(0, len(s), len(s))].sum(0)
        boot.append(t[0] / t[1])
    print(f"\n{name}: n={len(part)}")
    print(f"  MAE model {np.abs(part.y - mid).mean():.4f} | usual-result {part.y.abs().mean():.4f}")
    print(f"  improvement 95% CI {np.quantile(boot, [.025, .975]).round(4)}")
    print(f"  coverage {((part.y >= lo) & (part.y <= hi)).mean():.1%}, "
          f"width {np.mean(hi - lo):.3f} vs baseline {base_hi - base_lo:.3f}")
