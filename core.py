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
    last = h.date.values[-1]
    return dict(usual=usual, log_usual=np.log1p(usual), n_hist=len(v),
                recent3=np.log((np.median(v[-3:]) + 1) / (usual + 1)),
                spread=np.std(np.log1p(v[-10:])),
                gap_days=int((np.datetime64(date) - last) / np.timedelta64(1, "D")),
                dow=date.dayofweek)

def build(posts):
    """Same features/target as a per-post loop, computed with numpy windows.

    For each post i, history = posts published at least 7 days earlier
    (n = searchsorted(dates, date_i - 7d)); features use the last 10 / last 3
    of that history. Rolling medians/std over sliding windows give every
    history summary in O(len) per creator instead of slicing a DataFrame
    for every post (that was ~18s locally, minutes on Streamlit Cloud).
    """
    from numpy.lib.stride_tricks import sliding_window_view
    frames = []
    for cid, g in posts.groupby("creator_id", sort=True):
        v = g.views.values.astype(float)
        dates = g.date.values
        if len(v) < 11:
            continue
        days = dates.astype("datetime64[D]").astype(np.int64)
        n = np.searchsorted(dates, dates - np.timedelta64(7, "D"), "right")  # history size
        keep = n >= 10
        if not keep.any():
            continue
        med10 = np.median(sliding_window_view(v, 10), axis=1)        # med10[j] = median v[j:j+10]
        med3 = np.median(sliding_window_view(v, 3), axis=1)
        spread = np.std(np.log1p(sliding_window_view(v, 10)), axis=1)
        idx = np.flatnonzero(keep)
        nn = n[idx]
        usual = med10[nn - 10]
        frames.append(pd.DataFrame(dict(
            usual=usual, log_usual=np.log1p(usual), n_hist=nn,
            recent3=np.log((med3[nn - 3] + 1) / (usual + 1)),
            spread=spread[nn - 10],
            gap_days=(dates[idx] - dates[nn - 1]) // np.timedelta64(1, "D"),
            dow=(days[idx] + 3) % 7,          # 1970-01-01 was a Thursday (Mon=0)
            creator_id=cid, date=dates[idx],
            y=np.log((v[idx] + 1) / (usual + 1)))))
    if not frames:
        return pd.DataFrame(columns=["usual", "log_usual", "n_hist", "recent3", "spread",
                                     "gap_days", "dow", "creator_id", "date", "y"])
    return pd.concat(frames, ignore_index=True)

def splits(posts):
    end = posts.date.max() - pd.Timedelta(days=30)   # single collection date rule
    test = end - pd.Timedelta(weeks=8)
    tune = test - pd.Timedelta(weeks=8)
    ids = np.sort(posts.creator_id.unique())
    unseen = set(np.random.default_rng(SEED).choice(ids, len(ids) // 10, replace=False))
    return tune, test, end, unseen

def fit(train):
    # num_threads=1: faster than default threading for these small trees
    # (3.5s vs 6.3s locally) and avoids OpenMP oversubscription on the
    # 1-CPU Streamlit Cloud container, where it can stall for minutes.
    return {q: lgb.train(dict(objective="quantile", alpha=q, learning_rate=0.03, num_threads=1,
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
