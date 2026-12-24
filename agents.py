import re, numpy as np, pandas as pd, lightgbm as lgb

def tfidf(docs):
    """Small numpy TF-IDF, so scikit-learn is not needed."""
    words = [re.findall(r"\b\w\w+\b", d.lower()) for d in docs]
    vocab = {w: i for i, w in enumerate(sorted({w for d in words for w in d}))}
    if not vocab:
        raise ValueError("empty captions")
    X = np.zeros((len(docs), len(vocab)))
    for r, d in enumerate(words):
        for w in d:
            X[r, vocab[w]] += 1
    X *= np.log((1 + len(docs)) / (1 + (X > 0).sum(0))) + 1
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)

# ---------- Trend Scout ----------
def trends(posts, date, top=10):
    p = posts[posts.date < date]
    t = p.assign(tag=p.caption.str.lower().str.findall(r"#\w+").map(lambda x: list(set(x)))).explode("tag").dropna(subset=["tag"])
    topics = t.tag.value_counts().head(200).index
    W = pd.Timedelta(weeks=1)
    def count(a, b):
        return t[(t.date >= a) & (t.date < b)].tag.value_counts().reindex(topics, fill_value=0)
    def feats(d):
        X = pd.DataFrame({f"w{i}": count(d - (i + 1) * W, d - i * W) for i in range(8)})
        return X[X.sum(axis=1) >= 10]
    Xs, ys = [], []
    for k in range(4, 40):                      # targets all end before `date`
        d = date - k * W
        X = feats(d)
        g = (count(d, d + 4 * W)[X.index] + 5) / (X[["w0", "w1", "w2", "w3"]].sum(axis=1) + 5)
        Xs.append(X); ys.append(np.log(g))
    now = feats(date)
    X, y = pd.concat(Xs), pd.concat(ys)
    if len(X) == 0 or len(now) == 0:
        return pd.Series(dtype=float)
    m = lgb.train(dict(objective="huber", num_leaves=15, learning_rate=.03, verbose=-1, seed=42),
                  lgb.Dataset(X, y), 300)
    return pd.Series(m.predict(now), index=now.index).nlargest(top)

# ---------- Campaign Auditor ----------
def audit(posts):
    rows = {}
    for cid, g in posts.groupby("creator_id"):
        if len(g) < 12:
            continue
        r = g.views.values / (np.median(g.views) + 1)
        gaps = g.date.diff().dt.days.dropna()
        try:
            X = tfidf(list(g.caption))
            old, new = X[:-5].mean(0), X[-5:].mean(0)
            shift = 1 - old @ new / (np.linalg.norm(old) * np.linalg.norm(new) + 1e-9)
        except ValueError:
            shift = 0.0
        rows[cid] = dict(spike=np.minimum(r[1:], r[:-1]).max(),
                         gap=gaps.max() / (gaps.median() + 1), shift=shift)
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
