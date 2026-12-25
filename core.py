"""Data loading, leak-free features, and the Influencer Intel model.
Input: data/posts.csv (creator_id,date,caption,views), data/creators.csv (creator_id,followers)

Caption features (v8): a post's caption/title is known at publish time, so
the appendix prediction task may use the target post's own caption
(`cap_*`). At plan time the future sponsored caption does not exist yet, so
the planner feeds the creator's recent-caption profile (`prof_*`: mean over
the last 10 allowed posts, the same window as `usual`) into those slots.
That train/serve difference is deliberate and documented; the profile
variant is also trained/evaluated on its own (see caption_experiment.py).
TF-IDF/SVD is fitted ONLY on training-window captions of seen creators.
"""
import os, re
# Single-thread BLAS: multi-thread QR/SVD in CaptionSVD gave run-to-run
# component differences (MAE wobbling in the 3rd decimal). Must be set
# before numpy loads its BLAS.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np, pandas as pd, lightgbm as lgb

SEED = 42
FEATS = ["log_usual", "n_hist", "recent3", "spread", "gap_days", "dow"]

# ---- caption simple features -------------------------------------------
_KEYWORD_GROUPS = {
    "commerce": "shop buy link discount offer sale price amazon flipkart deal code order",
    "tutorial": "how tutorial routine tips guide steps review honest tried versus best top",
    "beauty": "skincare makeup hair skin glow serum sunscreen lipstick facial acne dark",
    "viral": "viral trending shorts reels fyp challenge ytshorts",
    "personal": "my day life vlog morning night routine",
    "hook": "stop never secret mistake warning avoid dont truth nobody",
    "question_word": "why how what when which",
}
CAP_SIMPLE = ["len_log", "words_log", "hashtags", "hashtag_frac", "emoji",
              "question", "exclaim", "caps_ratio", "digits", "pipe",
              "devanagari_frac", "nonascii_frac"] + [f"kw_{k}" for k in _KEYWORD_GROUPS]
N_SVD = 24
CAP_FEATS = [f"cap_{c}" for c in CAP_SIMPLE] + [f"cap_svd{i}" for i in range(N_SVD)]
PROF_FEATS = [f"prof_{c}" for c in CAP_SIMPLE] + [f"prof_svd{i}" for i in range(N_SVD)]

# Feature variants compared on the tuning window (caption_experiment.py).
FEAT_SETS = {
    "history": FEATS,
    "caption_simple": FEATS + [f"cap_{c}" for c in CAP_SIMPLE],
    "caption": FEATS + CAP_FEATS,
    "profile": FEATS + PROF_FEATS,
    "caption_profile": FEATS + CAP_FEATS + PROF_FEATS,
}
# Shipped variant: chosen by tuning-window experiment, never final test.
# (Updated after caption_experiment.py results; see CHANGES-v8.md.)
INTEL_VARIANT = "caption_profile"


def caption_simple(captions):
    """Vectorised caption/title statistics. Returns float ndarray
    (n, len(CAP_SIMPLE)) in CAP_SIMPLE order."""
    s = pd.Series(list(captions)).fillna("").astype(str)
    low = s.str.lower()
    chars = s.str.len().clip(lower=1)
    words = low.str.count(r"\b\w+\b").clip(lower=1)
    hashtags = low.str.count(r"#\w+")
    cols = [
        np.log1p(chars), np.log1p(words), hashtags, hashtags / words,
        s.str.count(r"[^\x00-\x7F]"),          # emoji / non-ASCII proxy
        s.str.contains(r"\?", regex=True).astype(float),
        s.str.count("!").clip(upper=3),
        s.str.count(r"[A-Z]") / chars,
        s.str.count(r"\d").clip(upper=10),
        s.str.contains(r"\|", regex=True).astype(float),
        s.str.count(r"[\u0900-\u097F]") / chars,
        s.str.count(r"[^\x00-\x7F]") / chars,
    ]
    for group_words in _KEYWORD_GROUPS.values():
        pat = r"\b(?:" + "|".join(group_words.split()) + r")\b"
        cols.append(low.str.count(pat).clip(upper=3).astype(float))
    return np.column_stack([np.asarray(c, dtype=float) for c in cols])


_TOKEN = re.compile(r"#?\w\w+")


class CaptionSVD:
    """TF-IDF (word unigrams+bigrams, top vocab) -> truncated SVD.
    Fit on training-window captions only; transform is stateless after."""

    def __init__(self, n_components=N_SVD, max_vocab=5000, min_df=5):
        self.k, self.max_vocab, self.min_df = n_components, max_vocab, min_df

    def _tokens(self, captions):
        out = []
        for c in captions:
            toks = _TOKEN.findall(str(c).lower())
            out.append(toks + [f"{a} {b}" for a, b in zip(toks, toks[1:])])
        return out

    def fit(self, captions):
        docs = self._tokens(captions)
        df = {}
        for toks in docs:
            for t in set(toks):
                df[t] = df.get(t, 0) + 1
        vocab = sorted((t for t, n in df.items() if n >= self.min_df),
                       key=lambda t: (-df[t], t))[:self.max_vocab]
        self.vocab_ = {t: i for i, t in enumerate(vocab)}
        n = len(docs)
        self.idf_ = np.log((1 + n) / (1 + np.array([df[t] for t in vocab], float))) + 1
        X = self._matrix(docs)
        # Deterministic randomized SVD (fixed seed): ARPACK svds gave
        # run-to-run component swaps; this reproduces exactly.
        rng = np.random.default_rng(SEED)
        k = min(self.k, min(X.shape) - 2)
        omega = rng.standard_normal((X.shape[1], k + 10))
        q, _ = np.linalg.qr(X @ omega)
        q, _ = np.linalg.qr(X @ (X.T @ q))               # one power iteration
        _, _, vt = np.linalg.svd(q.T @ X, full_matrices=False)
        self.components_ = vt[:k]                        # descending singular values
        if k < self.k:                                   # pad, keeps shapes stable
            self.components_ = np.vstack(
                [self.components_, np.zeros((self.k - k, len(vocab)))])
        return self

    def _matrix(self, docs):
        from scipy import sparse
        rows, cols, vals = [], [], []
        for r, toks in enumerate(docs):
            counts = {}
            for t in toks:
                j = self.vocab_.get(t)
                if j is not None:
                    counts[j] = counts.get(j, 0) + 1
            for j, n in counts.items():
                rows.append(r); cols.append(j)
                vals.append((1 + np.log(n)) * self.idf_[j])
        X = sparse.csr_matrix((vals, (rows, cols)),
                              shape=(len(docs), len(self.vocab_)))
        norms = np.sqrt(X.multiply(X).sum(axis=1)).A.ravel()
        norms[norms == 0] = 1.0
        return X.multiply(1 / norms[:, None]).tocsr()

    def transform(self, captions):
        return self._matrix(self._tokens(captions)) @ self.components_.T


def caption_matrix(captions, encoder):
    """Simple + SVD features for captions, columns = CAP_FEATS order."""
    simple = caption_simple(captions)
    svd = encoder.transform(captions) if encoder is not None \
        else np.zeros((len(simple), N_SVD))
    return np.hstack([simple, np.asarray(svd, dtype=float)])


def load(d="data"):
    p = pd.read_csv(f"{d}/posts.csv", parse_dates=["date"]).dropna(subset=["date", "views"])
    p["caption"] = p.caption.fillna("")
    return p.sort_values(["creator_id", "date"], kind="mergesort"), pd.read_csv(f"{d}/creators.csv")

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

def build(posts, encoder=None):
    """Same features/target as a per-post loop, computed with numpy windows.

    For each post i, history = posts published at least 7 days earlier
    (n = searchsorted(dates, date_i - 7d)); features use the last 10 / last 3
    of that history. Rolling medians/std over sliding windows give every
    history summary in O(len) per creator instead of slicing a DataFrame
    for every post (that was ~18s locally, minutes on Streamlit Cloud).

    With `encoder` (a fitted CaptionSVD) also adds cap_* (target post's own
    caption, known at publish time) and prof_* (mean caption features over
    the last 10 allowed history posts — what the planner can know).
    """
    from numpy.lib.stride_tricks import sliding_window_view
    cap_all = caption_matrix(posts.caption.values, encoder) \
        if encoder is not None else None
    pos = {idx: i for i, idx in enumerate(posts.index)} if encoder is not None else None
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
        frame = dict(
            usual=usual, log_usual=np.log1p(usual), n_hist=nn,
            recent3=np.log((med3[nn - 3] + 1) / (usual + 1)),
            spread=spread[nn - 10],
            gap_days=(dates[idx] - dates[nn - 1]) // np.timedelta64(1, "D"),
            dow=(days[idx] + 3) % 7,          # 1970-01-01 was a Thursday (Mon=0)
            creator_id=cid, date=dates[idx],
            y=np.log((v[idx] + 1) / (usual + 1)))
        if encoder is not None:
            rows = np.array([pos[i] for i in g.index])
            cap = cap_all[rows]                       # this creator, date order
            csum = np.vstack([np.zeros((1, cap.shape[1])), np.cumsum(cap, axis=0)])
            prof = (csum[nn] - csum[nn - 10]) / 10.0  # mean of last 10 allowed
            for j, name in enumerate(CAP_FEATS):
                frame[name] = cap[idx, j]
            for j, name in enumerate(PROF_FEATS):
                frame[name] = prof[:, j]
        frames.append(pd.DataFrame(frame))
    if not frames:
        cols = ["usual", "log_usual", "n_hist", "recent3", "spread",
                "gap_days", "dow", "creator_id", "date", "y"]
        if encoder is not None:
            cols += CAP_FEATS + PROF_FEATS
        return pd.DataFrame(columns=cols)
    return pd.concat(frames, ignore_index=True)

def splits(posts):
    end = posts.date.max() - pd.Timedelta(days=30)   # single collection date rule
    test = end - pd.Timedelta(weeks=8)
    tune = test - pd.Timedelta(weeks=8)
    ids = np.sort(posts.creator_id.unique())
    unseen = set(np.random.default_rng(SEED).choice(ids, len(ids) // 10, replace=False))
    return tune, test, end, unseen

def fit(train, feats=None):
    # num_threads=1: faster than default threading for these small trees
    # (3.5s vs 6.3s locally) and avoids OpenMP oversubscription on the
    # 1-CPU Streamlit Cloud container, where it can stall for minutes.
    feats = feats or FEATS
    return {q: lgb.train(dict(objective="quantile", alpha=q, learning_rate=0.03, num_threads=1,
                              num_leaves=15, min_data_in_leaf=100, seed=SEED, verbose=-1,
                              deterministic=True, force_row_wise=True),
                         lgb.Dataset(train[feats], train.y), 400)
            for q in (0.1, 0.5, 0.9)}

def predict(models, X, widen=0.0):
    feats = models.get("_feats", FEATS) if isinstance(models, dict) else FEATS
    p = np.sort(np.column_stack([models[q].predict(X[feats]) for q in (0.1, 0.5, 0.9)]), axis=1)
    return p[:, 0] - widen, p[:, 1], p[:, 2] + widen

def train_intel(posts, upto, variant=None):
    """Fit on data before upto-8 weeks, calibrate the 80% range on the 8 weeks before upto.

    Caption encoder is fitted only on seen creators' captions from the
    training window (before upto-8 weeks). The returned models dict carries
    `_feats`, `_encoder` and `_variant` so planner/evaluate stay in sync.
    """
    variant = variant or INTEL_VARIANT
    feats = FEAT_SETS[variant]
    tune, _, _, unseen = splits(posts)
    cut = upto - pd.Timedelta(weeks=8)
    encoder = None
    if variant != "history":
        train_caps = posts[(posts.date < cut) & ~posts.creator_id.isin(unseen)].caption
        encoder = CaptionSVD().fit(train_caps.values)
    df = build(posts[posts.date < upto], encoder=encoder)
    df = df[~df.creator_id.isin(unseen)]
    models = fit(df[df.date < cut], feats)
    cal = df[df.date >= cut]
    models["_feats"] = feats
    lo, _, hi = predict(models, cal)
    widen = float(np.quantile(np.maximum(lo - cal.y, cal.y - hi), 0.8))
    models["_encoder"] = encoder
    models["_variant"] = variant
    return models, widen

# ---- pre-trained Intel artifacts (v11 speed) ----------------------------
# Training Intel from scratch takes ~30s locally / ~45s on Streamlit
# Cloud (LightGBM quantile x3 + caption TF-IDF/SVD + feature build),
# which the first visitor pays. Instead the shipped app loads artifacts
# produced by train_models.py from the SAME train_intel() call the app
# used to make, so predictions/numbers are unchanged. If artifacts are
# missing or don't match the data on disk, load returns None and the
# app falls back to training (correct, just slow).
ARTIFACT_DIR = "models"


def _artifact_meta(posts, upto, variant):
    return dict(variant=variant, feats=FEAT_SETS[variant],
                upto=str(pd.Timestamp(upto).date()),
                posts_rows=int(len(posts)),
                posts_max_date=str(posts.date.max().date()),
                creators=int(posts.creator_id.nunique()), seed=SEED)


def save_intel_artifact(models, widen, posts, upto, out=ARTIFACT_DIR):
    """Write boosters + caption encoder + metadata to `out/`."""
    import json
    os.makedirs(out, exist_ok=True)
    for q in (0.1, 0.5, 0.9):
        models[q].save_model(os.path.join(out, f"intel_q{int(q * 100)}.txt"))
    enc = models.get("_encoder")
    if enc is not None:
        vocab = [None] * len(enc.vocab_)
        for term, i in enc.vocab_.items():
            vocab[i] = term
        np.savez_compressed(os.path.join(out, "caption_encoder.npz"),
                            vocab=np.array(vocab), idf=enc.idf_,
                            components=enc.components_)
    meta = _artifact_meta(posts, upto, models.get("_variant", INTEL_VARIANT))
    meta["widen"] = float(widen)
    meta["lightgbm"] = lgb.__version__
    with open(os.path.join(out, "intel_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def load_intel_artifact(posts, upto, variant=None, src=ARTIFACT_DIR):
    """(models, widen) from artifacts, or None if missing/mismatched."""
    import json
    variant = variant or INTEL_VARIANT
    try:
        with open(os.path.join(src, "intel_meta.json")) as f:
            meta = json.load(f)
        want = _artifact_meta(posts, upto, variant)
        if any(meta.get(k) != v for k, v in want.items()):
            return None
        models = {q: lgb.Booster(model_file=os.path.join(
            src, f"intel_q{int(q * 100)}.txt")) for q in (0.1, 0.5, 0.9)}
        encoder = None
        if variant != "history":
            z = np.load(os.path.join(src, "caption_encoder.npz"),
                        allow_pickle=False)
            encoder = CaptionSVD()
            encoder.vocab_ = {t: i for i, t in enumerate(z["vocab"].tolist())}
            encoder.idf_ = z["idf"]
            encoder.components_ = z["components"]
            if encoder.components_.shape != (N_SVD, len(encoder.vocab_)):
                return None
        models["_feats"] = meta["feats"]
        models["_encoder"] = encoder
        models["_variant"] = variant
        return models, float(meta["widen"])
    except Exception:
        return None
