"""Language-model layer: Gemini first, then Groq, then Anthropic, then rules.

Set ONE of GEMINI_API_KEY / GROQ_API_KEY / ANTHROPIC_API_KEY (in Streamlit:
app Settings -> Secrets). No key -> honest rule-based fallback, labelled as
such in the UI. The LLM only reads/reasons/answers; every number it states
must come from the models/planner (see the grounding check in answer()).
"""
import os, re, json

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
    return new


def settle(conflicts):
    """conflicts: creators Trend Scout favours but Campaign Auditor doubts."""
    if not conflicts:
        return {}
    out = as_json(ask('Trend Scout favours these creators, Campaign Auditor doubts them. For each, decide '
        'keep, reduce or drop. JSON only: {"<id>": {"decision": "...", "reason": "..."}}. '
        'Use no numbers that are not given.', json.dumps(conflicts, default=str))) or {}
    for c in conflicts:
        d = out.get(c["creator_id"])
        if not d or d.get("decision") not in ("keep", "reduce", "drop"):
            out[c["creator_id"]] = {"decision": "reduce", "reason":
                f"Rule: on a rising topic ({', '.join(c.get('hot') or []) or 'trend'}) but auditor doubt "
                f"{c.get('doubt', 0):.2f} ({c.get('concern')}), so weighted down, not dropped."}
    return out


def numbers(s):
    return {float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*\.?\d*", s) if x.strip(",")}


def answer(question, facts):
    out = ask("Answer the brand manager in plain language using only these facts. Copy numbers exactly; "
              "never calculate or invent any.", f"Facts:\n{facts}\n\nQuestion: {question}")
    if out and numbers(out) <= numbers(facts + question):
        return out
    names = [w for w in re.findall(r"\w+", question) if re.search(r"\d", w)]
    hits = [l for l in facts.splitlines() if any(re.search(rf"\b{n}\b", l) for n in names)]
    return "From the planner:\n\n" + "\n\n".join(hits or facts.splitlines()[:6])
