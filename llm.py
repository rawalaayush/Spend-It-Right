"""Language model layer. Set ANTHROPIC_API_KEY; without it, simple rules are used."""
import os, re, json, anthropic
MODEL = os.getenv("LLM_MODEL", "claude-haiku-5-5")
usage = {"input": 0, "output": 0}

def ask(system, text):
    if not os.getenv("ANTHROPIC_API_KEY"):
        return None
    try:
        m = anthropic.Anthropic().messages.create(model=MODEL, max_tokens=1200, system=system,
                                                  messages=[{"role": "user", "content": text}])
        usage["input"] += m.usage.input_tokens; usage["output"] += m.usage.output_tokens
        return "".join(b.text for b in m.content if b.type == "text")
    except Exception as e:
        print("LLM error:", e)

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
        'goal (string), keywords (list), avoid (list), budget (int), exclude (list of creator ids). '
        'Keep anything the message does not change.', f"Current: {json.dumps(current)}\nMessage: {text}"))
    if out:
        return {**current, **{k: v for k, v in out.items() if k in current}}
    new = dict(current)
    if money(text): new["budget"] = money(text)
    for key, pat in [("keywords", r"topics?\s*:\s*([^.\n]+)"), ("avoid", r"avoid\s*:?\s*([^.\n]+)")]:
        m = re.search(pat, text, re.I)
        if m: new[key] = [w.strip() for w in m[1].split(",")]
    new["exclude"] = current["exclude"] + re.findall(r"(?:remove|drop|exclude)\s+(\S+\d)", text, re.I)
    return new

def settle(conflicts):
    """conflicts: list of dicts where Trend Scout likes and Auditor doubts a creator."""
    if not conflicts:
        return {}
    out = as_json(ask('Trend Scout favours these creators, Campaign Auditor doubts them. For each, decide '
        'keep, reduce or drop. JSON only: {"<id>": {"decision": "...", "reason": "..."}}. '
        'Use no numbers that are not given.', json.dumps(conflicts, default=str))) or {}
    for c in conflicts:
        d = out.get(c["creator_id"])
        if not d or d.get("decision") not in ("keep", "reduce", "drop"):
            out[c["creator_id"]] = {"decision": "reduce", "reason":
                f"Rule: on a rising topic but flagged for {c['concern']}, so weighted down."}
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
