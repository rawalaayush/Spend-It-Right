import re
import numpy as np, pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
from core import *
from agents import *
from topics import (MIN_POOL, expand_keywords, expand_avoid,
                    matched_terms, has_any)

PRICES = [(10_000, 5_000), (50_000, 12_000), (250_000, 40_000), (1_000_000, 120_000), (np.inf, 300_000)]
RATE_CARD = sorted({p for _, p in PRICES})
price = lambda followers: next(p for limit, p in PRICES if followers < limit)

# Agent-influence weights, tuned on the TUNING period only (see
# tune_weights.py / tuning_results.json; never the final test window).
# Trend: value boost = TREND_W x forecast growth (capped at +100% growth).
# Auditor: expected views discounted by AUDIT_W x (0.5 + caution) x doubt^2.
TREND_W = 0.6   # re-tuned 2026-12-25 on multi-topic data (tuning grid)
AUDIT_W = 0.05  # best grid cell with both agents active: 154.0M earned


def _has(text, words):
    return has_any(text.lower(), [str(w).strip().lower() for w in words if str(w).strip()])


TIER_NAMES = ["exact", "synonym", "related"]


def _classify(posts, creators, date, keywords, avoid, doubt_df=None):
    """Eligible creators classified by topic-match tier + avoid status.

    Tier 0 exact brief words, tier 1 topic synonyms, tier 2 related
    topics (see topics.py). The chosen tier is the smallest whose pool
    (passing the expanded avoid list) reaches MIN_POOL; if none does,
    tier 2 is used and the shortfall is disclosed, not hidden."""
    exp = expand_keywords(keywords)
    avoid_terms, avoid_groups = expand_avoid(avoid)
    tiers = [exp["exact"], exp["synonym"], exp["related"]]
    entries = []
    for cid, g, seen, recent, followers, doubt in _eligible(
            posts, creators, date, doubt_df):
        tail = g.caption.tail(20)
        text = " ".join(tail).lower()
        tier = next((i for i, terms in enumerate(tiers)
                     if has_any(text, terms)), None)
        entries.append(dict(cid=cid, g=g, seen=seen, recent=recent,
                            followers=followers, doubt=doubt, tail=tail,
                            text=text, tier=tier,
                            avoid_hits=matched_terms(text, avoid_terms)))
    pool = [sum(1 for e in entries if e["tier"] is not None
                and e["tier"] <= t and not e["avoid_hits"])
            for t in range(3)]
    chosen = next((t for t in range(3) if pool[t] >= MIN_POOL), 2)
    info = dict(expansion=exp, avoid_terms=avoid_terms,
                avoid_groups=avoid_groups, pool_by_tier=pool,
                chosen_tier=chosen, eligible=len(entries),
                avoid_filtered=sum(1 for e in entries
                                   if e["tier"] is not None
                                   and e["tier"] <= chosen and e["avoid_hits"]))
    return entries, tiers, info


def _eligible(posts, creators, date, doubt=None):
    """Creators with enough usable history, before topic/avoid filtering.
    Pass a precomputed audit() frame as `doubt` to avoid recomputing it
    on every candidates()/funnel() call (the app caches it once)."""
    past = posts[posts.date < date]
    followers = creators.set_index("creator_id").followers
    if doubt is None:
        doubt = audit(past)
    for cid, g in past.groupby("creator_id"):
        seen = g[g.date <= date - pd.Timedelta(days=7)]
        recent = g[g.date >= date - pd.Timedelta(days=28)]
        if len(seen) < 10 or len(recent) < 3 or cid not in doubt.index or cid not in followers.index:
            continue
        yield cid, g, seen, recent, followers, doubt


def candidates(posts, creators, date, keywords, avoid, models, widen, use_trend=True, use_audit=True, use_intel=True, base=(0, 0), hot_topics=None, doubt_df=None):
    # hot_topics/doubt_df: optional precomputed trends()/audit() results.
    # Callers that alter posts (backtest) must NOT pass them.
    # hot_topics may be a trends() Series (tag -> forecast log growth), a
    # dict, or a plain list of tags (growth then unknown -> signal 0).
    if use_trend and hot_topics is None:
        hot_topics = trends(posts, date)
    growth = {}
    if use_trend and hot_topics is not None:
        growth = hot_topics.to_dict() if hasattr(hot_topics, "to_dict") else \
            dict(hot_topics) if isinstance(hot_topics, dict) else {t: 0.0 for t in hot_topics}
    hot = set(growth)
    meta = creators.set_index("creator_id")
    # Caption profile: future sponsored caption is unknown at plan time, so
    # Intel's cap_* slots get the creator's recent-caption profile (mean over
    # last 10 allowed posts) as proxy; prof_* gets the same values.
    encoder = models.get("_encoder") if isinstance(models, dict) else None
    # Tiered topic matching (topics.py): exact words first; widen to
    # synonyms, then related topics, only if the exact pool is too small
    # to plan from. Default skincare/beauty brief stays tier 0, so its
    # candidates/plan/validation numbers are unchanged. Each row records
    # how it matched (match_tier / matched_terms) for disclosure.
    entries, tiers, info = _classify(posts, creators, date, keywords,
                                     avoid, doubt_df)
    chosen_terms = tiers[info["chosen_tier"]]
    rows = []
    for e in entries:
        cid, seen, recent = e["cid"], e["seen"], e["recent"]
        followers, doubt, tail = e["followers"], e["doubt"], e["tail"]
        if e["tier"] is None or e["tier"] > info["chosen_tier"] or e["avoid_hits"]:
            continue
        tags = set(" ".join(recent.caption).lower().split())
        hot_tags = sorted(hot & tags)
        # Strongest rising topic this creator actually posted about recently.
        best_growth = max((float(growth[t]) for t in hot_tags), default=0.0)
        row = dict(history_features(seen, date), creator_id=cid, followers=followers[cid],
                   hot=hot_tags, trend_growth=best_growth,
                   trend_signal=float(np.clip(np.expm1(best_growth), 0, 1)) if hot_tags else 0.0,
                   concern=doubt.why[cid],
                   spike=float(doubt["spike"][cid]), gap=float(doubt["gap"][cid]),
                   shift=float(doubt["shift"][cid]),
                   topic_fit=float(np.mean([_has(t.lower(), chosen_terms) for t in tail])) if len(tail) else 0.0,
                   exact_topic_fit=float(np.mean([_has(t.lower(), tiers[0]) for t in tail])) if len(tail) else 0.0,
                   match_tier=TIER_NAMES[e["tier"]],
                   matched_terms=", ".join(matched_terms(e["text"], chosen_terms)[:4]))
        row["doubt"] = float(doubt.doubt[cid]) if use_audit else 0.0
        for col, src in (("creator_name", "name"), ("handle", "handle")):
            row[col] = meta[src][cid] if src in meta.columns and pd.notna(meta[src][cid]) else ""
        if encoder is not None:
            prof = caption_matrix(seen.caption.tail(10).values, encoder).mean(axis=0)
            for j, name in enumerate(CAP_FEATS):
                row[name] = float(prof[j])
            for j, name in enumerate(PROF_FEATS):
                row[name] = float(prof[j])
            # Human-readable caption signals for evidence text.
            row["cap_hashtags_avg"] = float(prof[CAP_SIMPLE.index("hashtags")])
            row["cap_words_avg"] = float(np.expm1(prof[CAP_SIMPLE.index("words_log")]))
        rows.append(row)
    c = pd.DataFrame(rows)
    if c.empty:
        return c
    lo, mid, hi = predict(models, c, widen) if use_intel else (np.full(len(c), base[0]), np.zeros(len(c)), np.full(len(c), base[1]))
    for name, v in [("low", lo), ("expected", mid), ("high", hi)]:
        c[name] = np.maximum(np.expm1(v + c.log_usual), 0)
    # Widened briefs: discount planner value (not displayed expected
    # views) for weak/incidental topic matches, so a beauty creator who
    # mentioned "game" once does not beat a real gaming/tech creator on
    # raw views alone. Tier-0 briefs get multiplier 1 — unchanged.
    if info["chosen_tier"] == 0:
        c["fit_multiplier"] = 1.0
    else:
        fit = np.clip(c.topic_fit / 0.25, 0, 1)
        mult = 0.35 + 0.65 * fit
        mult = np.where(c.match_tier == "exact", 1.0, mult)
        mult = np.where(c.match_tier == "related", mult * 0.8, mult)
        c["fit_multiplier"] = mult
    c["cost"] = c.followers.map(price)
    c["uplift"] = c.expected / (c.usual + 1) - 1
    c["views_per_rupee"] = c.expected / c.cost
    return c


def topic_report(posts, creators, date, keywords, avoid, budget,
                 doubt_df=None):
    """Disclosure for a brief: how topic matching went, tier by tier.

    The app shows this whenever matching widened beyond the exact brief
    words (or failed), so a changed topic/avoid term never silently
    produces a plan from different creators than the manager asked for."""
    entries, tiers, info = _classify(posts, creators, date, keywords,
                                     avoid, doubt_df)
    exp = info["expansion"]
    affordable = sum(1 for e in entries if e["tier"] is not None
                     and e["tier"] <= info["chosen_tier"]
                     and not e["avoid_hits"]
                     and price(e["followers"][e["cid"]]) <= 0.35 * budget)
    topics = ", ".join(keywords) or "—"
    if info["chosen_tier"] == 0:
        note = (f"{info['pool_by_tier'][0]} creators match '{topics}' "
                f"exactly in the current data; no widening needed.")
    elif info["chosen_tier"] == 1:
        note = (f"Only {info['pool_by_tier'][0]} creators match '{topics}' "
                f"exactly in the current data, so matching widened to "
                f"synonyms of the same topic ({info['pool_by_tier'][1]} "
                f"creators). Treat topic fit as approximate.")
    else:
        related = ", ".join(exp["related_topics"]) or "none known"
        note = (f"Only {info['pool_by_tier'][0]} creators match '{topics}' "
                f"exactly and {info['pool_by_tier'][1]} with synonyms, so "
                f"matching widened to related topics ({related}; "
                f"{info['pool_by_tier'][2]} creators). This is a closest-"
                f"feasible pool, not true '{topics}' creators — collecting "
                f"{topics} creators (collect_youtube.py, needs a YouTube "
                f"API key) is what fixes it properly.")
    if exp["unknown"]:
        note += (f" No taxonomy entry for: {', '.join(exp['unknown'])} "
                 f"(matched literally only).")
    return dict(**info, affordable=affordable, note=note,
                exact_pool=info["pool_by_tier"][0])


def funnel(posts, creators, date, keywords, avoid, budget, doubt_df=None):
    """Why a brief produced few/no candidates: counts at each filter stage,
    including every widening tier and the expanded avoid list."""
    entries, tiers, info = _classify(posts, creators, date, keywords,
                                     avoid, doubt_df)
    counts = {
        "Creators in data": int(creators.creator_id.nunique()),
        "Enough history + posted in last 28 days": info["eligible"],
        "Match brief topic exactly": sum(
            1 for e in entries if e["tier"] == 0),
        "Match with topic synonyms": sum(
            1 for e in entries if e["tier"] is not None and e["tier"] <= 1),
        "Match incl. related topics": sum(
            1 for e in entries if e["tier"] is not None),
        "Pass the avoid list (expanded)": info["pool_by_tier"][info["chosen_tier"]],
        "Filtered by avoid list": info["avoid_filtered"],
        "Affordable (one post ≤ 35% of budget)": sum(
            1 for e in entries if e["tier"] is not None
            and e["tier"] <= info["chosen_tier"] and not e["avoid_hits"]
            and price(e["followers"][e["cid"]]) <= 0.35 * budget),
    }
    recent = posts[(posts.date < date) & (posts.date >= date - pd.Timedelta(weeks=8))]
    tags = recent.caption.str.lower().str.findall(r"#\w+").explode().dropna()
    nearest = [t.lstrip("#") for t in tags.value_counts().head(12).index]
    return counts, nearest


def _indian(x):
    """Indian digit grouping: 1000000 -> 10,00,000 (not 1,000,000)."""
    x = int(round(x)); s = str(abs(x))
    if len(s) > 3:
        head, tail, parts = s[:-3], s[-3:], []
        while len(head) > 2:
            parts.insert(0, head[-2:]); head = head[:-2]
        s = ",".join(([head] if head else []) + parts + [tail])
    return ("-" if x < 0 else "") + s


def constraint_check(p, budget):
    """(label, ok, detail) for every brief limit, computed from the actual plan."""
    if p is None or not len(p):
        return [("Plan exists", False, "no creators chosen")]
    per_post = p.amount / p.posts
    return [
        ("At least 4 creators", len(p) >= 4, f"{len(p)} creators"),
        ("At most 3 posts per creator", bool((p.posts <= 3).all()),
         f"max {int(p.posts.max())} post" + ("" if int(p.posts.max()) == 1 else "s")),
        ("At most 35% of budget per creator", bool((p.amount <= 0.35 * budget + 1).all()),
         f"max {p.amount.max() / budget:.0%} of budget"),
        ("At most 2 creators with 10L+ followers", int((p.followers >= 1_000_000).sum()) <= 2,
         f"{int((p.followers >= 1_000_000).sum())} such creators"),
        ("Prices from the rate card", bool(per_post.isin(RATE_CARD).all()),
         "₹" + "/₹".join(_indian(x) for x in sorted(per_post.unique())) + " per post"),
        ("Spend within budget", bool(p.amount.sum() <= budget),
         f"₹{_indian(p.amount.sum())} of ₹{_indian(budget)}"),
    ]


def agent_effects(c, risk=0.3, decisions=None, trend_w=TREND_W, audit_w=AUDIT_W,
                  legacy=False):
    """Per-creator (trend_boost, trust_penalty, settle_multiplier) arrays.

    New value function (continuous, interpretable):
      trend_boost   = 1 + trend_w * min(forecast growth, +100%)
      trust_penalty = audit_w * (0.5 + caution) * doubt^2   (fraction of
                      expected views discounted; doubt is a percentile
                      rank, so doubt^2 concentrates the penalty on the
                      worst histories instead of taxing everyone equally)
      settle        = LLM disagreement decision: keep 1, reduce 0.6, drop 0
    legacy=True reproduces the old flat 5% hot boost + doubt>0.95 cliff,
    only so tune_weights.py can compare against it on tuning data."""
    decisions = decisions or {}
    doubt = c.doubt.values.astype(float)
    settle = np.array([{"drop": 0.0, "reduce": 0.6}.get(
        decisions.get(x, {}).get("decision"), 1.0) for x in c.creator_id])
    if legacy:
        boost = 1 + 0.05 * c.hot.map(bool).values.astype(float)
        penalty = 0.7 * (doubt > 0.95)
        # Old code let the settle decision REPLACE the trust factor.
        trust = np.where(np.isin(c.creator_id.values, list(decisions)),
                         settle, 1 - penalty)
        return boost, 1 - trust, np.ones(len(c))
    signal = c.trend_signal.values.astype(float) if "trend_signal" in c else \
        c.hot.map(bool).values.astype(float) * 0.3
    boost = 1 + trend_w * signal
    penalty = np.clip(audit_w * (0.5 + risk) * doubt ** 2, 0, 0.85)
    return boost, penalty, settle


def plan(c, budget, risk=0.3, decisions={}, trend_w=TREND_W, audit_w=AUDIT_W,
         legacy=False):
    """Integer program: pick (creator, 1-3 posts) to maximise
    trend-boosted, auditor-discounted, range-penalised expected views."""
    opts = [(i, k) for i in c.index for k in (1, 2, 3) if k * c.cost[i] <= 0.35 * budget]
    if not opts:
        return None
    i = np.array([o[0] for o in opts]); k = np.array([o[1] for o in opts])
    pos = {idx: n for n, idx in enumerate(c.index)}
    rows = np.array([pos[x] for x in i])
    boost, penalty, settle = agent_effects(c, risk, decisions, trend_w, audit_w, legacy)
    expected = c.expected.values[rows]
    # Auditor penalty discounts expected views only (not the range penalty),
    # so a doubtful creator with a negative core value is never rewarded.
    if legacy:  # exact old formula, for tuning comparison only
        value = k * (expected * boost[rows]
                     - risk * (c.high.values[rows] - c.low.values[rows]) / 2) \
            * (1 - penalty[rows])
    else:
        fit_mult = c.fit_multiplier.values[rows] \
            if "fit_multiplier" in c else 1.0
        core = expected * boost[rows] * (1 - penalty[rows]) * fit_mult \
            - risk * (c.high.values[rows] - c.low.values[rows]) / 2
        value = k * core * settle[rows]
    cost = k * c.cost.loc[i].values
    one = np.array([(i == j).astype(float) for j in c.index])
    mega = (c.followers.loc[i].values >= 1_000_000).astype(float)
    cons = [LinearConstraint(cost[None, :], 0, budget), LinearConstraint(one, 0, 1),
            LinearConstraint(np.ones((1, len(opts))), 4, np.inf), LinearConstraint(mega[None, :], 0, 2)]
    res = milp(-value, constraints=cons, integrality=np.ones(len(opts)),
               bounds=Bounds(0, ((settle[rows] > 0) & (penalty[rows] < 1)).astype(float)),
               options={"time_limit": 30})
    if res.x is None:
        return None
    chosen = res.x > 0.5
    out = c.loc[i[chosen]].copy()
    out["posts"] = k[chosen]; out["amount"] = cost[chosen]
    chosen_rows = rows[chosen]
    out["trend_boost"] = boost[chosen_rows]
    out["trust_penalty"] = penalty[chosen_rows]
    out["settle_multiplier"] = settle[chosen_rows]
    for col in ("low", "expected", "high"):
        out[col] *= out.posts
    return out
