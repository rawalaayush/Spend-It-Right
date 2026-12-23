"""SYNTHETIC data for checking that the code runs. Never report results from it."""
import os, sys, numpy as np, pandas as pd
if os.path.exists("data/posts.csv") and "--force" not in sys.argv:
    sys.exit("data/posts.csv exists, keeping it")
r = np.random.default_rng(0)
niches = {n: [f"#{n}{i}" for i in range(20)] + [f"#{n}"] for n in ["skincare","beauty","gaming","tech","fitness","cooking"]}
P, C = [], []
for c in range(330):
    n = list(niches)[c % 6]
    f = int(10 ** r.uniform(3, 6.4)); C.append((f"demo{c}", f, n))
    days = np.sort(r.choice(420, 80, replace=False)); level = f * r.uniform(.05, .4); m = 0
    for d in days:
        m = .7 * m + r.normal(0, .3)
        tags = r.choice(niches[n], 2, replace=False)
        P.append((f"demo{c}", pd.Timestamp("2025-09-01") + pd.Timedelta(days=int(d)),
                  f"{n} video {' '.join(tags)} #{n}", int(level * np.exp(m + r.normal(0, .4)))))
os.makedirs("data", exist_ok=True)
pd.DataFrame(P, columns="creator_id date caption views".split()).to_csv("data/posts.csv", index=False)
pd.DataFrame(C, columns="creator_id followers niche".split()).to_csv("data/creators.csv", index=False)
open("data/SYNTHETIC", "w").write("demo data\n")
