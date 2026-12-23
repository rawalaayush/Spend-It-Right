"""Data loading, leak-free features, and the Influencer Intel model.
Input: data/posts.csv (creator_id,date,caption,views), data/creators.csv (creator_id,followers)"""
import numpy as np, pandas as pd, lightgbm as lgb

SEED = 42
FEATS = ["log_usual", "n_hist", "recent3", "spread", "gap_days", "dow"]

def load(d="data"):
    p = pd.read_csv(f"{d}/posts.csv", parse_dates=["date"]).dropna(subset=["date", "views"])
    p["caption"] = p.caption.fillna("")
    return p.sort_values(["creator_id", "date"]), pd.read_csv(f"{d}/creators.csv")

def history_features(h, date):
    """h: one creator's posts that are allowed to be seen (at least 7 days old)."""
    v = h.views.values
    usual = np.median(v[-10:])
    return dict(usual=usual, log_usual=np.log1p(usual), n_hist=len(v),
                recent3=np.log((np.median(v[-3:]) + 1) / (usual + 1)),
                spread=np.std(np.log1p(v[-10:])),
                gap_days=(date - h.date.iloc[-1]).days, dow=date.dayofweek)

def build(posts):
    rows = []
    for cid, g in posts.groupby("creator_id"):
        dates = g.date.values
        for i in range(len(g)):
            d = g.date.iloc[i]
            n = np.searchsorted(dates, np.datetime64(d - pd.Timedelta(days=7)), "right")
            if n < 10:
                continue
            f = history_features(g.iloc[:n], d)
            f.update(creator_id=cid, date=d,
                     y=np.log((g.views.iloc[i] + 1) / (f["usual"] + 1)))
            rows.append(f)
    return pd.DataFrame(rows)

def splits(posts):
    end = posts.date.max() - pd.Timedelta(days=30)   # single collection date rule
    test = end - pd.Timedelta(weeks=8)
    tune = test - pd.Timedelta(weeks=8)
    ids = np.sort(posts.creator_id.unique())
    unseen = set(np.random.default_rng(SEED).choice(ids, len(ids) // 10, replace=False))
    return tune, test, end, unseen

def fit(train):
    return {q: lgb.train(dict(objective="quantile", alpha=q, learning_rate=0.03,
                              num_leaves=15, min_data_in_leaf=100, seed=SEED, verbose=-1),
                         lgb.Dataset(train[FEATS], train.y), 400)
            for q in (0.1, 0.5, 0.9)}

def predict(models, X, widen=0.0):
    p = np.sort(np.column_stack([models[q].predict(X[FEATS]) for q in (0.1, 0.5, 0.9)]), axis=1)
    return p[:, 0] - widen, p[:, 1], p[:, 2] + widen

def train_intel(posts, upto):
    """Fit on data before upto-8 weeks, calibrate the 80% range on the 8 weeks before upto."""
    tune, _, _, unseen = splits(posts)
    df = build(posts[posts.date < upto])
    df = df[~df.creator_id.isin(unseen)]
    cut = upto - pd.Timedelta(weeks=8)
    models = fit(df[df.date < cut])
    cal = df[df.date >= cut]
    lo, _, hi = predict(models, cal)
    widen = float(np.quantile(np.maximum(lo - cal.y, cal.y - hi), 0.8))
    return models, widen
