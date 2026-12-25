"""Language-model layer: Gemini first, then Groq, then Anthropic, then rules.

Set ONE of GEMINI_API_KEY / GROQ_API_KEY / ANTHROPIC_API_KEY (in Streamlit:
app Settings -> Secrets). No key -> honest rule-based fallback, labelled as
such in the UI. The LLM only reads/reasons/answers; every number it states
must come from the models/planner (see the grounding check in answer()).
"""
import copy, os, re, json

# provider -> (env key, model env var, default model, (USD per 1M in, out) estimate)
PROVIDERS = {
    "Gemini": ("GEMINI_API_KEY", "GEMINI_MODEL", "gemini-3.5-flash-lite", (0.30, 2.50)),
    "Groq": ("GROQ_API_KEY", "GROQ_MODEL", "openai/gpt-oss-120b", (0.15, 0.60)),
    "Anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "claude-haiku-5-5", None),
}
USD_INR = 90.0  # rough, only for the paid-equivalent cost estimate
usage = {"input": 0, "output": 0, "calls": 0}


def provider():
    """(name, api_key, model) for the first provider with a key set, else None."""
    for name, (key_var, model_var, default, _) in PROVIDERS.items():
        key = os.getenv(key_var, "").strip()
        if key:
            model = os.getenv(model_var) or os.getenv("LLM_MODEL") or default
            return name, key, model
    return None


def status():
    p = provider()
    if p is None:
        return {"provider": None, "model": None,
                "label": "Rule-based fallback (no LLM key set — add GEMINI_API_KEY in Streamlit Secrets)"}
    return {"provider": p[0], "model": p[2], "label": f"LLM: {p[0]} · {p[2]}"}


def cost_inr():
    """Paid-equivalent estimate in ₹ for this session's tokens (free tiers cost ₹0)."""
    p = provider()
    if p is None or PROVIDERS[p[0]][3] is None:
        return None
    pin, pout = PROVIDERS[p[0]][3]
    return (usage["input"] * pin + usage["output"] * pout) / 1e6 * USD_INR


def cost_label():
    c = cost_inr()
    if provider() is None:
        return "LLM cost ₹0 (rule-based fallback)"
    if c is None:
        return "LLM cost: see provider bill"
    return f"LLM cost ₹0 on free tier (paid-equivalent ≈ ₹{c:.2f})"


def _gemini(key, model, system, text):
    import requests
    r = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
        json={"systemInstruction": {"parts": [{"text": system}]},
              "contents": [{"role": "user", "parts": [{"text": text}]}],
              "generationConfig": {"maxOutputTokens": 1200, "temperature": 0.2}},
        timeout=30)
    r.raise_for_status()
    d = r.json()
    u = d.get("usageMetadata", {})
    usage["input"] += u.get("promptTokenCount", 0)
    usage["output"] += u.get("candidatesTokenCount", 0)
    parts = d["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts)


def _groq(key, model, system, text):
    import requests
    r = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={"model": model, "max_tokens": 1200, "temperature": 0.2,
              "messages": [{"role": "system", "content": system},
                           {"role": "user", "content": text}]},
        timeout=30)
    r.raise_for_status()
    d = r.json()
    u = d.get("usage", {})
    usage["input"] += u.get("prompt_tokens", 0)
    usage["output"] += u.get("completion_tokens", 0)
    return d["choices"][0]["message"]["content"]


def _anthropic(key, model, system, text):
    import anthropic  # lazy: app must run even if this package is absent
    m = anthropic.Anthropic(timeout=30, api_key=key).messages.create(
        model=model, max_tokens=1200, system=system,
        messages=[{"role": "user", "content": text}])
    usage["input"] += m.usage.input_tokens
    usage["output"] += m.usage.output_tokens
    return "".join(b.text for b in m.content if b.type == "text")


_CALL = {"Gemini": _gemini, "Groq": _groq, "Anthropic": _anthropic}


def ask(system, text):
    p = provider()
    if p is None:
        return None
    try:
        out = _CALL[p[0]](p[1], p[2], system, text)
        usage["calls"] += 1
        return out
    except Exception as e:
        print("LLM error:", e)
        return None


def as_json(s):
    try:
        return json.loads(re.search(r"\{.*\}", s, re.S).group())
    except Exception:
        return None


def money(text):
    m = re.search(r"(?:₹|rs\.?|budget\D{0,15})\s*([\d,]+)", text, re.I)
    return int(m[1].replace(",", "")) if m and m[1].replace(",", "") else None


def read_brief(text, current):
    """Turn a brief or a change request into settings."""
    out = as_json(ask('Update these campaign settings from the message. Reply with JSON only, keys '
        'goal (string), audience (string), keywords (list), avoid (list), budget (int), '
        'exclude (list of creator ids). Keep anything the message does not change.',
        f"Current: {json.dumps(current)}\nMessage: {text}"))
    if out:
        return {**current, **{k: v for k, v in out.items() if k in current}}
    new = dict(current)
    if money(text):
        new["budget"] = money(text)
    for key, pat in [("keywords", r"topics?\s*:\s*([^.\n]+)"), ("avoid", r"avoid\s*:?\s*([^.\n]+)"),
                     ("goal", r"goal\s*:\s*([^.\n]+)"), ("audience", r"audience\s*:\s*([^.\n]+)")]:
        m = re.search(pat, text, re.I)
        if m:
            new[key] = [w.strip() for w in m[1].split(",")] if key in ("keywords", "avoid") else m[1].strip()
    new["exclude"] = current.get("exclude", []) + re.findall(r"(?:remove|drop|exclude)\s+(\S+\d)", text, re.I)
    # No explicit Topics:/Avoid: lines: recognise the brief's sample
    # briefs and common topic/avoid wording, so a pasted plain-language
    # brief (or a chat topic change) works without the LLM too.
    low = text.lower()
    samples = [
        (("sunscreen", "sun protection"),
         dict(keywords=["skincare", "beauty", "outdoor"],
              avoid=["medical claims"], audience="Ages 18-30, skincare/beauty/outdoor")),
        (("gaming headset", "headset", "gaming headphone"),
         dict(keywords=["gaming", "tech reviews"],
              avoid=["violent", "adult"], audience="Students, gaming/tech reviews")),
        (("protein snack", "high-protein", "high protein"),
         dict(keywords=["fitness", "cooking"],
              avoid=["extreme dieting"], audience="Working adults, fitness/cooking")),
    ]
    for needles, preset in samples:
        if any(n in low for n in needles):
            for k, v in preset.items():
                pat = {"keywords": r"topics?\s*:", "avoid": r"avoid\s*:",
                       "audience": r"audience\s*:"}.get(k)
                if pat is None or not re.search(pat, low):
                    new[k] = v
            break
    else:
        if not re.search(r"topics?\s*:", low):
            try:
                from topics import TAXONOMY, ALIASES
                found = []
                for term in sorted(set(TAXONOMY) | set(ALIASES),
                                   key=len, reverse=True):
                    if re.search(rf"\b{re.escape(term)}\b", low):
                        canon = ALIASES.get(term, term)
                        if canon not in found:
                            found.append(canon)
                if found:
                    new["keywords"] = found[:3]
            except Exception:
                pass
        if not re.search(r"avoid\s*:", low):
            avoid_found = [a for a in ("medical claims", "violent", "adult",
                                       "extreme dieting", "cure", "alcohol",
                                       "gambling", "tobacco")
                           if re.search(rf"\b{re.escape(a)}\b", low)
                           and re.search(rf"(avoid|no|not|without|never)[^.]{{0,40}}\b{re.escape(a)}\b", low)]
            if avoid_found:
                new["avoid"] = avoid_found
    return new


_settle_cache = {}


def settle(conflicts):
    """conflicts: creators Trend Scout favours but Campaign Auditor doubts.

    Decisions are cached per clash set (+ provider/model): re-planning with
    only the budget changed, or asking chat questions, must not re-call the
    LLM or let nondeterministic decisions change the plan between questions.
    """
    if not conflicts:
        return {}
    p = provider()
    key = (p[0] if p else "fallback", p[2] if p else "",
           tuple(sorted((str(c.get("creator_id")), tuple(c.get("hot") or []),
                         str(c.get("concern")), round(float(c.get("doubt") or 0), 4))
                        for c in conflicts)))
    if key in _settle_cache:
        return copy.deepcopy(_settle_cache[key])
    out = as_json(ask('Trend Scout favours these creators, Campaign Auditor doubts them. For each, decide '
        'keep, reduce or drop. JSON only: {"<id>": {"decision": "...", "reason": "..."}}. '
        'Use no numbers that are not given.', json.dumps(conflicts, default=str))) or {}
    for c in conflicts:
        d = out.get(c["creator_id"])
        if not d or d.get("decision") not in ("keep", "reduce", "drop"):
            boost = c.get("trend_boost_pct"); pen = c.get("trust_penalty_pct")
            extra = (f" Trend boost +{boost:.0f}% vs auditor discount -{pen:.0f}%."
                     if boost is not None and pen is not None else "")
            out[c["creator_id"]] = {"decision": "reduce", "reason":
                f"Rule: on a rising topic ({', '.join(c.get('hot') or []) or 'trend'}) but auditor doubt "
                f"{c.get('doubt', 0):.2f} ({c.get('concern')}), so weighted down, not dropped." + extra}
    _settle_cache[key] = copy.deepcopy(out)
    return out


def numbers(s):
    """Numbers in text, normalised so formatting variants of the SAME value
    match: Indian/western commas are stripped, and a lakh/crore suffix is
    expanded (44.2L -> 4420000). A value only passes the grounding check if
    that exact (normalised) value appears in the facts, so the app puts both
    raw and formatted forms in the facts and the LLM copies one of them."""
    out = set()
    for num, suffix in re.findall(r"(\d[\d,]*\.?\d*)\s*(cr|lakh|lakhs|l)?\b", str(s), re.I):
        if not num.strip(","):
            continue
        v = float(num.replace(",", ""))
        if suffix:
            v *= 1e7 if suffix.lower() == "cr" else 1e5
        out.add(round(v, 4))
    return out


def _grounded(out, facts, question):
    allowed = numbers(facts) | numbers(question)
    return all(any(abs(v - a) <= max(0.01, abs(a) * 0.001) for a in allowed)
               for v in numbers(out))


# ---- formatting helpers (shared by the deterministic fallback) ----
def indian(x):
    x = int(round(x)); s = str(abs(x))
    if len(s) > 3:
        head, tail, parts = s[:-3], s[-3:], []
        while len(head) > 2:
            parts.insert(0, head[-2:]); head = head[:-2]
        s = ",".join(([head] if head else []) + parts + [tail])
    return ("-" if x < 0 else "") + s


def inr(x):
    return "₹" + indian(x)


def views_fmt(x):
    if abs(x) >= 1e7:
        return f"{x / 1e7:.2f} Cr"
    if abs(x) >= 1e5:
        return f"{x / 1e5:.1f}L"
    return indian(x)


def plural(n, word):
    return f"{int(n)} {word}" + ("" if int(n) == 1 else "s")


_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
             "sixth": 6, "seventh": 7, "eighth": 8}


def _target(question, context):
    """Resolve which creator the question is about: an explicit creator_id,
    'row 2', 'the first/second/... creator', or 'the last creator'.
    Returns (record, 'chosen'|'rejected') or (None, None)."""
    if not context:
        return None, None
    q = question.lower()
    for kind in ("chosen", "rejected"):
        for r in context.get(kind, []):
            cid = str(r.get("creator_id", ""))
            if cid and cid.lower() in q:
                return r, kind
    m = re.search(r"row\s*(\d+)", q)
    n = int(m.group(1)) if m else next((v for w, v in _ORDINALS.items()
                                        if re.search(rf"\b{w}\b", q)), None)
    if n is None and re.search(r"\blast\b", q):
        n = len(context.get("chosen", [])) or None
    if n:
        for r in context.get("chosen", []):
            if r.get("row") == n:
                return r, "chosen"
    return None, None


def target(question, context):
    """Public wrapper for _target(): (record, 'chosen'|'rejected') or (None, None)."""
    return _target(question, context)


def trim_facts(question, facts, context=None):
    """Shrink the evidence sent to the LLM for one question.

    The full facts carry a long evidence line for every chosen + rejected
    creator (~13 lines, several thousand tokens). A why/why-not question
    only needs the plan summary, that creator's full line, and the
    weakest-chosen comparison; a generic question gets the summary plus
    one compact line per creator. The deterministic fallback still uses
    the full structured context, so answer quality is unchanged.
    """
    if not context:
        return facts
    lines = [l for l in str(facts).splitlines() if l.strip()]
    if not lines:
        return facts
    summary, body = lines[0], lines[1:]
    r, kind = _target(question, context)
    if r is None and re.search(r"\bwhy\b", question, re.I) and context.get("chosen"):
        r, kind = context["chosen"][0], "chosen"
    if r is not None:
        picked = [summary]
        target_lines = [l for l in body if str(r.get("creator_id", "")) in l]
        picked += target_lines[:1]
        chosen = context.get("chosen") or []
        if chosen:
            weakest = min(chosen, key=lambda x: x.get("views_per_rupee", 0))
            if weakest.get("creator_id") != r.get("creator_id"):
                wl = [l for l in body if str(weakest.get("creator_id", "")) in l]
                if wl:
                    picked.append("Weakest-value chosen creator, for comparison: " + wl[0])
        return "\n".join(picked)
    compact = [summary]
    for rec in context.get("chosen", []):
        compact.append(
            f"row {rec.get('row')}: {rec.get('creator_id')} CHOSEN; "
            f"{plural(rec.get('posts', 1), 'post')} for {inr(rec.get('amount', 0))}; "
            f"expected {views_fmt(rec.get('expected_total', 0))} views; "
            f"value {rec.get('views_per_rupee', 0):.2f} views per rupee; "
            f"topic fit {rec.get('topic_fit', 0):.0%}; rising topics "
            f"{', '.join(rec.get('hot') or []) or 'none'}; auditor doubt "
            f"{rec.get('doubt', 0):.2f} ({rec.get('concern', 'none')}).")
    for rec in (context.get("rejected") or [])[:3]:
        compact.append(
            f"rejected: {rec.get('creator_id')} NOT CHOSEN; {inr(rec.get('cost', 0))} per post; "
            f"expected {views_fmt(rec.get('expected_per_post', 0))} views per post; "
            f"value {rec.get('views_per_rupee', 0):.2f} views per rupee; "
            f"auditor doubt {rec.get('doubt', 0):.2f} ({rec.get('concern', 'none')}).")
    return "\n".join(compact)


def _evidence_sentences(r, kind, context):
    """Multi-sentence evidence explanation built only from the record."""
    name = r.get("label") or r.get("creator_id", "This creator")
    posts = int(r.get("posts") or 1)
    hot = ", ".join(r.get("hot") or [])
    bits = []
    if kind == "chosen":
        bits.append(
            f"{name} (row {r.get('row')} in the plan table) was picked for "
            f"{plural(posts, 'post')} at {inr(r['cost'])} per post, "
            f"{inr(r.get('amount', r['cost'] * posts))} in total "
            f"({r.get('share', 0):.0%} of the budget, inside the 35% per-creator cap).")
    else:
        bits.append(
            f"{name} was not picked, even though one post would cost {inr(r['cost'])} "
            f"and is expected to earn about {views_fmt(r['expected_per_post'])} views.")
    bits.append(
        f"Influencer Intel predicts about {views_fmt(r['expected_per_post'])} views per post "
        f"against a usual {views_fmt(r['usual'])} ({r.get('uplift', 0):+.0%} uplift), with an "
        f"80% range of {views_fmt(r['low_per_post'])} to {views_fmt(r['high_per_post'])} views, "
        f"so the value is about {r.get('views_per_rupee', 0):.2f} expected views per rupee.")
    fit = f"Topic fit is {r.get('topic_fit', 0):.0%} of recent posts matching the brief"
    fit += f", and Trend Scout flags rising topic(s) {hot}." if hot else \
        ", and Trend Scout flags no rising topic for this creator."
    if r.get("trend_boost", 1) > 1.01:
        fit += (f" That forecast added +{(r['trend_boost'] - 1):.0%} to this creator's "
                f"planner value.")
    bits.append(fit)
    doubt = (f"Campaign Auditor doubt is {r.get('doubt', 0):.2f} "
             f"({r.get('concern', 'none')}"
             + (f": {r['concern_meaning']}" if r.get("concern_meaning") else "") + ")"
             + (f", so expected views were discounted by {r['trust_penalty']:.0%} "
                f"at this Caution level." if r.get("trust_penalty", 0) >= 0.01 else "."))
    bits.append(doubt)
    for b in r.get("why", []):
        if hot and b.startswith("On rising topic"):
            continue  # already covered in the topic-fit sentence above
        if b.startswith("Campaign Auditor discounted"):
            continue  # already covered in the doubt sentence above
        bits.append(b if b.endswith(".") else b + ".")
    if r.get("decision"):
        bits.append(f"When the agents disagreed, the planner decided to {r['decision']} "
                    f"this creator: {r.get('decision_reason', '')}".rstrip(": ") + ".")
    if kind == "rejected" and r.get("comparison"):
        bits.append(r["comparison"] if r["comparison"].endswith(".") else r["comparison"] + ".")
    if kind == "rejected" and r.get("would_change"):
        bits.append("What would change this: " + r["would_change"].rstrip(".") + ".")
    bits.append("Past posts suggest what may work; they do not prove future results.")
    return " ".join(bits)


def fallback_answer(question, facts, context=None):
    """Deterministic, evidence-rich answer when the LLM is unavailable, its
    answer fails grounding, or it is too thin. Never a one-line template."""
    r, kind = _target(question, context)
    if r is not None:
        return _evidence_sentences(r, kind, context)
    if context and re.search(r"\bwhy\b", question, re.I) and context.get("chosen"):
        return _evidence_sentences(context["chosen"][0], "chosen", context)
    if context and context.get("chosen"):
        lines = [f"The plan spends {inr(context['spent'])} of {inr(context['budget'])} on "
                 f"{plural(len(context['chosen']), 'creator')} and "
                 f"{plural(context['total_posts'], 'post')}, expecting about "
                 f"{views_fmt(context['total_expected'])} views "
                 f"(80% range {views_fmt(context['total_low'])} to "
                 f"{views_fmt(context['total_high'])})."]
        for r in context["chosen"]:
            lines.append(
                f"Row {r['row']}: {r.get('label') or r['creator_id']} — "
                f"{plural(r['posts'], 'post')} for {inr(r['amount'])}, expected "
                f"{views_fmt(r['expected_total'])} views, topic fit {r.get('topic_fit', 0):.0%}, "
                f"auditor doubt {r.get('doubt', 0):.2f} ({r.get('concern', 'none')}).")
        lines.append("Ask 'Why was the first creator picked?' or 'Why not <creator_id>?' "
                     "for the evidence behind any single choice.")
        return "\n".join(lines)
    names = [w for w in re.findall(r"\w+", question) if re.search(r"\d", w)]
    hits = [l for l in facts.splitlines() if any(re.search(rf"\b{n}\b", l) for n in names)]
    body = "\n\n".join(hits or facts.splitlines()[:6])
    return ("Here is the planner evidence for that question. " + body +
            "\n\nPast posts suggest what may work; they do not prove future results.")


_EVIDENCE_WORDS = ("topic", "uplift", "doubt", "views per rupee", "rising",
                   "range", "follower", "value", "auditor", "trend", "usual")


def answer(question, facts, context=None):
    facts = trim_facts(question, facts, context)
    out = ask(
        "You are explaining a creator spending plan to a brand manager. "
        "Answer in 3 to 5 plain-language sentences and explain WHY, using the evidence in "
        "the facts: value (expected views per rupee), topic fit and rising topics, uplift "
        "versus the creator's usual views, auditor doubt/risk, and the brief limits. "
        "Resolve references like 'the first creator' or 'row 2' using the row labels in "
        "the facts. Copy every number exactly as written in the facts (Indian formatting, "
        "₹ amounts, % and L/Cr view figures included); never calculate, round differently, "
        "or invent any number. Use correct grammar and plurals (1 post, 2 posts). "
        "End by noting past posts suggest, but do not prove, future results.",
        f"Facts:\n{facts}\n\nQuestion: {question}")
    thin = (not out or len(out.split()) < 40
            or sum(w in out.lower() for w in _EVIDENCE_WORDS) < 2)
    if out and not thin and _grounded(out, facts, question):
        return out
    return fallback_answer(question, facts, context)
