import re, numpy as np, pandas as pd, lightgbm as lgb

def tfidf(docs):
    """Small numpy TF-IDF, so scikit-learn is not needed."""
    words = [re.findall(r"\b\w\w+\b", d.lower()) for d in docs]
    flat = np.array([w for d in words for w in d], dtype=object)
    if not len(flat):
        raise ValueError("empty captions")
    codes, vocab = pd.factorize(flat, sort=True)
    X = np.zeros((len(docs), len(vocab)))
    np.add.at(X, (np.repeat(np.arange(len(docs)), [len(d) for d in words]), codes), 1)
    X *= np.log((1 + len(docs)) / (1 + (X > 0).sum(0))) + 1
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)

# ---------- Trend Scout ----------
def trends(posts, date, top=10):
    """Forecast log growth per hashtag. Same windows/targets as before, but
    weekly counts are built ONCE into a topic x week matrix: bin i holds
    posts in [date-(i+1) weeks, date-i weeks). Training row k (forecast made
    k weeks ago) reads bins k..k+7 as features and bins k-4..k-1 as the
    realised next-4-weeks count. Previously every window re-filtered and
    re-counted the exploded hashtag frame (~300 value_counts calls)."""
    p = posts[posts.date < date]
    tags = p.caption.str.lower().str.findall(r"#\w+").map(lambda x: list(set(x)))
    t = pd.DataFrame({"date": np.repeat(p.date.values, tags.str.len()),
                      "tag": [x for xs in tags for x in xs]})
    if t.empty:
        return pd.Series(dtype=float)
    topics = t.tag.value_counts().head(200).index
    t = t[t.tag.isin(topics)]
    # bin i <=> date-(i+1)W <= post < date-iW  <=>  i = ceil((date-post)/W)-1
    age_ns = (np.datetime64(date) - t.date.values).astype("timedelta64[ns]").astype(np.int64)
    week_ns = 7 * 24 * 3600 * 1_000_000_000
    bins = (age_ns - 1) // week_ns
    keep = (bins >= 0) & (bins < 47)            # training needs bins up to 39+7
    counts = np.zeros((len(topics), 47), dtype=np.int64)
    np.add.at(counts, (pd.Categorical(t.tag[keep], categories=topics).codes, bins[keep]), 1)
    def feats(k):                               # forecast made k weeks before `date`
        X = pd.DataFrame(counts[:, k:k + 8], index=topics,
                         columns=[f"w{i}" for i in range(8)])
        return X[X.sum(axis=1) >= 10]
    Xs, ys = [], []
    for k in range(4, 40):                      # targets all end before `date`
        X = feats(k)
        realised = pd.Series(counts[:, k - 4:k].sum(axis=1), index=topics)[X.index]
        g = (realised + 5) / (X[["w0", "w1", "w2", "w3"]].sum(axis=1) + 5)
        Xs.append(X); ys.append(np.log(g))
    now = feats(0)
    X, y = pd.concat(Xs), pd.concat(ys)
    if len(X) == 0 or len(now) == 0:
        return pd.Series(dtype=float)
    m = lgb.train(dict(objective="huber", num_leaves=15, learning_rate=.03, verbose=-1,
                       seed=42, num_threads=1),
                  lgb.Dataset(X, y), 300)
    return pd.Series(m.predict(now), index=now.index).nlargest(top)

# ---------- Campaign Auditor ----------
def audit(posts):
    rows = {}
    for cid, g in posts.groupby("creator_id"):
        if len(g) < 12:
            continue
        v = g.views.values.astype(float)
        r = v / (np.median(v) + 1)
        gaps = np.diff(g.date.values) // np.timedelta64(1, "D")
        try:
            X = tfidf(list(g.caption))
            old, new = X[:-5].mean(0), X[-5:].mean(0)
            shift = 1 - old @ new / (np.linalg.norm(old) * np.linalg.norm(new) + 1e-9)
        except ValueError:
            shift = 0.0
        rows[cid] = dict(spike=np.minimum(r[1:], r[:-1]).max(),
                         gap=gaps.max() / (np.median(gaps) + 1), shift=shift)
    a = pd.DataFrame.from_dict(rows, orient="index")
    ranks = a.rank(pct=True)
    a["doubt"], a["why"] = ranks.max(axis=1), ranks.idxmax(axis=1)
    return a

def fits(caption_text, keywords, avoid):
    text = caption_text.lower()
    has = lambda words: any(re.search(rf"\b{re.escape(w.strip().lower())}\b", text) for w in words if w.strip())
    return has(keywords) and not has(avoid)

CONCERN_MEANING = {
    "spike": "two posts in a row far above the creator's usual views (possible bought/inflated views)",
    "gap": "an unusually long silence between posts compared with their normal posting gap",
    "shift": "recent captions read very differently from their older captions (topic/audience change)",
    "none": "no unusual pattern found",
}
