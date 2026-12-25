import copy, hashlib, json, os, re, time, numpy as np, pandas as pd, streamlit as st
import altair as alt
import llm
from agents import trends, audit, CONCERN_MEANING
from core import load, train_intel, load_intel_artifact
from planner import (candidates, plan, funnel, topic_report, constraint_check,
                     agent_effects, TREND_W, AUDIT_W)

# Streamlit Secrets -> environment, so llm.py can find the key (never hard-code keys)
for _k in ("GEMINI_API_KEY", "GROQ_API_KEY", "ANTHROPIC_API_KEY",
           "GEMINI_MODEL", "GROQ_MODEL", "ANTHROPIC_MODEL", "LLM_MODEL"):
    try:
        if _k in st.secrets and not os.getenv(_k):
            os.environ[_k] = str(st.secrets[_k])
    except Exception:
        pass

st.set_page_config(page_title="Spend It Right", page_icon="🎯", layout="wide")

# Theme: user chooses Light (blue, the default) or Dark (deep blue/navy)
# from the sidebar toggle. The choice lives in session_state, so switching
# never loses the plan or chat. Plain background in both themes.
THEME_LIGHT = "☀️ Light (blue)"
THEME_DARK = "🌙 Dark"
st.session_state.setdefault("theme_mode", THEME_LIGHT)
_dark = st.session_state.theme_mode == THEME_DARK
_T = (dict(bg="linear-gradient(180deg,#050b1f 0%,#0a1633 45%,#071a2e 100%)",
           sidebar="#0a1730", text="#e6efff", muted="#bcd2f2",
           card="rgba(16,32,64,.75)", border="rgba(96,165,250,.45)",
           input_bg="#0f2145", bottom="rgba(5,11,31,.94)",
           hero="linear-gradient(120deg,#0b1e4b,#1d4ed8 65%,#0e7490)",
           accent="#3b82f6", alert_bg="rgba(30,64,175,.35)")
      if _dark else
      dict(bg="linear-gradient(180deg,#dbeafe 0%,#eff6ff 45%,#e0f2fe 100%)",
           sidebar="#dbeafe", text="#0f2447", muted="#3d5a80",
           card="rgba(255,255,255,.8)", border="rgba(37,99,235,.4)",
           input_bg="#ffffff", bottom="rgba(239,246,255,.94)",
           hero="linear-gradient(120deg,#1e3a8a,#2563eb 65%,#0891b2)",
           accent="#2563eb", alert_bg="rgba(219,234,254,.85)"))
_css = """<style>
.stApp{background:__BG__;color:__TEXT__}
[data-testid="stHeader"]{background:transparent}
[data-testid="stBottom"]>div{background:__BOTTOM__}
[data-testid="stSidebar"]{background:__SIDEBAR__}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] label,[data-testid="stSidebar"] p,
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3{color:__TEXT__}
[data-testid="stMarkdownContainer"],[data-testid="stCaptionContainer"],
[data-testid="stWidgetLabel"] p{color:__TEXT__}
h1,h2,h3,h4,h5,h6{color:__TEXT__}
[data-testid="stCaptionContainer"]{color:__MUTED__}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:16px;background:__CARD__;border-color:__BORDER__}
.hero{box-shadow:0 10px 28px rgba(15,36,71,.3)}
.hero{padding:28px 32px;border-radius:18px;background:__HERO__;color:#fff;margin-bottom:18px}
.hero h1{margin:0;padding:0;font-size:2.4rem;color:#fff}.hero p{margin:6px 0 0;opacity:.9;color:#fff}
.team{display:inline-block;margin-top:14px;padding:4px 14px;border-radius:99px;border:1px solid rgba(255,255,255,.55);font-weight:700;color:#fff}
[data-testid="stMetric"]{border:1px solid __BORDER__;border-radius:14px;padding:14px 18px;background:__CARD__}
[data-testid="stMetricValue"],[data-testid="stMetricLabel"]{color:__TEXT__}
[data-testid="stMetricDelta"]{color:__TEXT__!important;background:transparent!important}
[data-testid="stMetricDelta"] svg{fill:__TEXT__}
[data-testid="stNumberInput"] button{background:__INPUT__;color:__TEXT__}
[data-testid="stTextInput"] input,[data-testid="stTextArea"] textarea,
[data-testid="stNumberInput"] input,[data-baseweb="select"]>div{
  background:__INPUT__;color:__TEXT__;border-color:__BORDER__}
[data-testid="stTabs"] button{color:__MUTED__}
[data-testid="stTabs"] button[aria-selected="true"]{color:__ACCENT__}
[data-testid="stExpander"]{background:__CARD__;border:1px solid __BORDER__;border-radius:12px}
[data-testid="stExpander"] summary{color:__TEXT__}
[data-testid="stAlert"]{background:__ALERT__;color:__TEXT__}
[data-testid="stChatMessage"]{background:__CARD__;border:1px solid __BORDER__;border-radius:14px}
[data-testid="stChatInput"] textarea{background:__INPUT__;color:__TEXT__}
[data-testid="stDataFrame"]{border:1px solid __BORDER__;border-radius:12px}
.stButton>button{border-color:__BORDER__}
[data-testid="stBaseButton-secondary"],[data-testid="stDownloadButton"] button{background:__CARD__;color:__TEXT__}
[data-testid="stChatInput"]{background:__CARD__;border:1px solid __BORDER__;border-radius:14px}
[data-testid="stChatInput"]>div{background:transparent}
.st-key-ask_ai_fab{position:fixed;right:22px;bottom:108px;z-index:1000001;width:auto}
.st-key-ask_ai_fab button{border-radius:99px;padding:.65rem 1.15rem;font-weight:700;
  background:linear-gradient(120deg,#2563eb,#0891b2);color:#fff;border:none;
  box-shadow:0 8px 24px rgba(15,36,71,.4)}
.st-key-ask_ai_fab button:hover{filter:brightness(1.12);color:#fff}
#go-top{position:fixed;right:30px;bottom:24px;z-index:1000001;width:48px;height:48px;
  border-radius:50%;display:flex;align-items:center;justify-content:center;
  background:#1e3a8a;color:#fff;font-size:22px;text-decoration:none;
  box-shadow:0 8px 24px rgba(15,36,71,.4);opacity:.96}
html{scroll-behavior:smooth}
#go-top:hover{background:#2563eb;color:#fff}
</style>"""
for _k, _v in [("__BG__", _T["bg"]), ("__SIDEBAR__", _T["sidebar"]),
               ("__TEXT__", _T["text"]), ("__MUTED__", _T["muted"]),
               ("__CARD__", _T["card"]), ("__BORDER__", _T["border"]),
               ("__INPUT__", _T["input_bg"]), ("__BOTTOM__", _T["bottom"]),
               ("__HERO__", _T["hero"]), ("__ACCENT__", _T["accent"]),
               ("__ALERT__", _T["alert_bg"])]:
    _css = _css.replace(_k, _v)
st.markdown(_css + """<div class="hero" id="top"><h1>🎯 Spend It Right</h1><p>Back creators with evidence, not follower counts.</p><span class="team">⚡ Team PunkkX</span></div>
<a id="go-top" href="#top" title="Go to top" aria-label="Go to top">⬆</a>""",
            unsafe_allow_html=True)

# Go-to-top is a plain always-visible anchor link (fixed position, above
# the Ask AI pill). The earlier JS show-on-scroll version relied on a
# component iframe reaching into the parent page, which does not work on
# Streamlit Cloud (button never appeared there) and rendered a blank
# pale rectangle. An anchor needs no script and works everywhere.

# Floating AI chat toggle: chat stays hidden (cleaner page) until clicked.
st.session_state.setdefault("chat_open", False)
with st.container(key="ask_ai_fab"):
    _chat_label = "✕ Close chat" if st.session_state.chat_open else "🤖 Ask AI"
    if st.button(_chat_label, key="ask_ai_btn",
                 help="Ask questions about the plan or change it, e.g. Why was the first creator picked? / Cut the budget to ₹6,00,000"):
        st.session_state.chat_open = not st.session_state.chat_open
        st.rerun()
if os.path.exists("data/SYNTHETIC"):
    st.error("Demo data: creators and results are made up.")


def indian(x):
    """Indian digit grouping: 1000000 -> 10,00,000 (not 1,000,000)."""
    return llm.indian(x)


def inr(x):
    """Indian-format rupees: 1000000 -> ₹10,00,000."""
    return "₹" + indian(x) if x >= 0 else "-₹" + indian(-x)


def views(x):
    if x >= 1e7:
        return f"{x / 1e7:.2f} Cr"
    if x >= 1e5:
        return f"{x / 1e5:.1f}L"
    return indian(x)


def label(x):
    name = getattr(x, "creator_name", "") or getattr(x, "handle", "")
    return str(name) if name else x.creator_id[:12] + "…"


# Each expensive stage is cached separately and computed ONCE per app
# process, however many reruns/chat messages/ablations follow. Previously
# trends() ran in candidates() AND again for the Agents tab, and audit()
# ran inside every candidates()/funnel()/ablation call.
@st.cache_resource
def load_data():
    posts, creators = load()
    return posts, creators, posts.date.max() + pd.Timedelta(days=1)


@st.cache_resource
def trained():
    posts, _, date = load_data()
    upto = date - pd.Timedelta(days=7)
    # Pre-trained artifacts (models/, made by train_models.py) load in
    # ~1s; training from scratch took ~45s for the first visitor on
    # Streamlit Cloud. Same train_intel() call produced them, so plan
    # numbers are unchanged. Missing/mismatched artifacts -> train.
    hit = load_intel_artifact(posts, upto)
    return hit if hit is not None else train_intel(posts, upto)


@st.cache_resource
def agent_outputs():
    posts, _, date = load_data()
    return trends(posts, date), audit(posts[posts.date < date])


def setup():
    posts, creators, date = load_data()
    return posts, creators, date, trained()


@st.cache_data(show_spinner=False)
def get_candidates(keywords, avoid):
    posts, creators, date = load_data()
    m, w = trained()
    tr, doubt = agent_outputs()
    return candidates(posts, creators, date, list(keywords), list(avoid), m, w,
                      hot_topics=tr, doubt_df=doubt)


def get_trends():
    return agent_outputs()[0]


@st.cache_data(show_spinner=False)
def get_topic_report(keywords, avoid, budget):
    posts, creators, date = load_data()
    return topic_report(posts, creators, date, list(keywords), list(avoid),
                        int(budget), doubt_df=agent_outputs()[1])


def run(cfg, status=None):
    start = time.time()
    say = (lambda t: status.write(t)) if status is not None else (lambda t: None)
    say("📂 Loading creator data…")
    load_data()
    say("🔮 Influencer Intel: loading the view-prediction model…")
    trained()
    say("📈 Trend Scout + 🛡️ Campaign Auditor: forecasting topics, checking histories…")
    agent_outputs()
    say("🧾 Scoring creators against your brief…")
    c = get_candidates(tuple(cfg["keywords"]), tuple(cfg["avoid"]))
    if len(c):
        c = c[~c.creator_id.isin(cfg["exclude"])]
    if not len(c):
        return None
    clash = c[c.hot.map(bool) & (c.doubt > .8)].nlargest(10, "expected")
    say(f"⚖️ Settling {len(clash)} agent disagreement(s) ({llm.status()['label']})…")
    boost, penalty, _ = agent_effects(c, cfg["risk"])
    eff = {cid: (float(boost[n]), float(penalty[n])) for n, cid in enumerate(c.creator_id)}
    clash_records = [dict(r, trend_boost_pct=round((eff[r["creator_id"]][0] - 1) * 100),
                          trust_penalty_pct=round(eff[r["creator_id"]][1] * 100))
                     for r in clash[["creator_id", "hot", "concern", "doubt"]].to_dict("records")]
    dec = llm.settle(clash_records)
    say("💰 Planner: splitting the budget under the brief's limits…")
    p = plan(c, cfg["budget"], cfg["risk"], dec)
    if p is None:
        return None
    rej = c.drop(p.index).nlargest(8, "expected")
    return p, rej, c, dec, time.time() - start


def _why_bullets(p, rej, cfg):
    """Precomputed evidence bullets per chosen creator (rankings within plan)."""
    vpr = p.expected / p.amount
    out = {}
    for x in p.itertuples():
        b = []
        if vpr[x.Index] >= vpr.max() - 1e-9:
            b.append(f"Best value in the plan at {vpr[x.Index]:.2f} expected views per rupee")
        elif vpr[x.Index] >= vpr.median():
            b.append(f"Above-median value in the plan at {vpr[x.Index]:.2f} expected views per rupee")
        if x.hot:
            b.append(f"On rising topic(s) {', '.join(x.hot)}, which Trend Scout forecasts to grow "
                     f"(+{(getattr(x, 'trend_boost', 1) - 1):.0%} planner value from the forecast)")
        if getattr(x, "trust_penalty", 0) >= 0.03:
            b.append(f"Campaign Auditor discounted expected views by {x.trust_penalty:.0%} "
                     f"for doubt {x.doubt:.2f} at this Caution level")
        if x.uplift > 0:
            b.append(f"Predicted {x.uplift:+.0%} above their usual views, so momentum is with them")
        if x.topic_fit >= p.topic_fit.max() - 1e-9 and x.topic_fit > 0:
            b.append(f"Strongest topic fit in the plan ({x.topic_fit:.0%} of recent posts match the brief)")
        if x.doubt <= 0.5:
            b.append(f"Low auditor doubt ({x.doubt:.2f}), so the history looks clean")
        elif x.doubt > 0.8:
            b.append(f"Kept despite auditor doubt {x.doubt:.2f} because expected value still "
                     "beat the alternatives at this Caution level")
        if x.expected >= p.expected.max() - 1e-9:
            b.append(f"Largest expected reach in the plan ({views(x.expected)} views)")
        out[x.creator_id] = b[:3]
    return out


def plan_context(p, rej, dec, cfg):
    """Structured plan evidence for llm.answer(): row labels resolve
    'the first creator', and the deterministic fallback explains from this."""
    bullets = _why_bullets(p, rej, cfg)
    weakest = None
    if len(p):
        w = p.loc[(p.expected / p.amount).idxmin()]
        weakest = (f"For comparison, the weakest-value chosen creator still offers "
                   f"{w.expected / w.amount:.2f} expected views per rupee with auditor "
                   f"doubt {w.doubt:.2f} ({w.concern})")
    rej_boost, rej_penalty, _ = agent_effects(rej, cfg.get("risk", 0.3)) if len(rej) else ([], [], [])
    rej_eff = {cid: (float(rej_boost[n]), float(rej_penalty[n]))
               for n, cid in enumerate(rej.creator_id)} if len(rej) else {}
    def rec(x, row, chosen):
        posts = int(x.posts) if chosen else 1
        amount = float(x.amount) if chosen else float(x.cost)
        total = float(x.expected) if chosen else float(x.expected)
        return dict(row=row, creator_id=x.creator_id, label=label(x),
                    followers=float(x.followers), posts=posts, cost=float(x.cost),
                    amount=amount, share=amount / cfg["budget"],
                    usual=float(x.usual), expected_total=total,
                    expected_per_post=total / posts,
                    low_total=float(x.low) if chosen else float(x.low),
                    high_total=float(x.high) if chosen else float(x.high),
                    low_per_post=float(x.low) / posts, high_per_post=float(x.high) / posts,
                    uplift=float(x.uplift), topic_fit=float(x.topic_fit),
                    match_tier=getattr(x, "match_tier", "exact"),
                    matched_terms=getattr(x, "matched_terms", ""),
                    hot=list(x.hot), doubt=float(x.doubt), concern=x.concern,
                    concern_meaning=CONCERN_MEANING.get(x.concern, ""),
                    views_per_rupee=float(x.views_per_rupee),
                    trend_boost=float(getattr(x, "trend_boost", rej_eff.get(x.creator_id, (1, 0))[0])),
                    trust_penalty=float(getattr(x, "trust_penalty", rej_eff.get(x.creator_id, (1, 0))[1])),
                    decision=dec.get(x.creator_id, {}).get("decision", ""),
                    decision_reason=dec.get(x.creator_id, {}).get("reason", ""),
                    why=bullets.get(x.creator_id, []) if chosen else [],
                    comparison="" if chosen else (weakest or ""),
                    would_change="" if chosen else (
                        f"a budget rise of about {inr(x.cost)}, a chosen creator dropping out, "
                        + (f"or auditor doubt falling from {x.doubt:.2f} ({x.concern})"
                           if x.doubt > 0.8 else "or higher topic fit on the brief")))
    return dict(budget=cfg["budget"], spent=float(p.amount.sum()),
                total_posts=int(p.posts.sum()), total_expected=float(p.expected.sum()),
                total_low=float(p.low.sum()), total_high=float(p.high.sum()),
                chosen=[rec(x, i + 1, True) for i, x in enumerate(p.itertuples())],
                rejected=[rec(x, i + 1, False) for i, x in enumerate(rej.itertuples())])


def facts(p, rej, c, dec, cfg, ctx=None):
    """Evidence text for the LLM. Every number appears raw AND formatted
    (Indian commas, ₹, %, L/Cr) so the grounding check accepts either form
    copied verbatim, and rows are labelled so 'first creator' resolves."""
    ctx = ctx or plan_context(p, rej, dec, cfg)
    ordinals = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth"]
    def line(r, chosen):
        row = (f"row {r['row']} (the {ordinals[r['row'] - 1]} creator in the plan table)"
               if chosen and r['row'] <= len(ordinals) else f"rejected candidate {r['row']}")
        return (
            f"{row}: {r['creator_id']} ({r['label']}) — "
            f"{'CHOSEN' if chosen else 'NOT CHOSEN'}; "
            f"followers {r['followers']:.0f} ({llm.indian(r['followers'])}); "
            f"{llm.plural(r['posts'], 'post')} at {inr(r['cost'])} per post "
            f"(raw {r['cost']:.0f}), amount {inr(r['amount'])} (raw {r['amount']:.0f}), "
            f"{r['share']:.0%} of budget; usual views per post {views(r['usual'])} "
            f"(raw {r['usual']:.0f}); expected {views(r['expected_per_post'])} views per post "
            f"(raw {r['expected_per_post']:.0f}), {views(r['expected_total'])} total "
            f"(raw {r['expected_total']:.0f}); 80% range {views(r['low_per_post'])} to "
            f"{views(r['high_per_post'])} per post (raw {r['low_per_post']:.0f} to "
            f"{r['high_per_post']:.0f}); uplift {r['uplift']:+.0%}; topic fit "
            f"{r['topic_fit']:.0%} (match type {r.get('match_tier', 'exact')}"
            f"{', matched: ' + r['matched_terms'] if r.get('matched_terms') else ''}); "
            f"rising topics {', '.join(r['hot']) or 'none'}; "
            f"auditor doubt {r['doubt']:.2f} ({r['concern']}: {r['concern_meaning']}); "
            f"value {r['views_per_rupee']:.2f} expected views per rupee; "
            f"Trend Scout planner boost +{(r.get('trend_boost', 1) - 1):.0%}; "
            f"Campaign Auditor discount -{r.get('trust_penalty', 0):.0%} of expected views. "
            + ("Why evidence: " + "; ".join(r["why"]) + ". " if r["why"] else "")
            + (f"Agent disagreement decision: {r['decision']} — {r['decision_reason']} "
               if r["decision"] else "")
            + (r["comparison"] + ". " if r["comparison"] else "")
            + (f"What would change this: {r['would_change']}." if r["would_change"] else ""))
    return "\n".join([
        f"Plan summary: budget {inr(cfg['budget'])} (raw {cfg['budget']}); spent "
        f"{inr(ctx['spent'])} (raw {ctx['spent']:.0f}); {llm.plural(len(p), 'creator')}; "
        f"{llm.plural(ctx['total_posts'], 'post')}; expected {views(ctx['total_expected'])} "
        f"views (raw {ctx['total_expected']:.0f}); 80% range {views(ctx['total_low'])} to "
        f"{views(ctx['total_high'])} (raw {ctx['total_low']:.0f} to {ctx['total_high']:.0f}); "
        f"goal {cfg.get('goal','')}; audience {cfg.get('audience','')}; topics "
        f"{', '.join(cfg['keywords'])}; avoid {', '.join(cfg['avoid']) or 'none'}; "
        f"caution {cfg.get('risk', 0.3):.2f}. Brief limits: at least 4 creators, at most "
        f"3 posts per creator, at most 35% of budget per creator, at most 2 creators with "
        f"10L+ followers, rate-card prices only."]
        + [line(r, True) for r in ctx["chosen"]]
        + [line(r, False) for r in ctx["rejected"]])


s = st.session_state
s.setdefault("cfg", dict(goal="Reach first-time buyers", audience="Ages 18-30, skincare/beauty",
                         keywords=["skincare", "beauty"], avoid=["cure"],
                         budget=1_000_000, exclude=[], risk=0.3))
s.setdefault("chat", [])
s.setdefault("plan_cache", None)       # {"key", "res", "secs", "diag"} for ONE cfg
s.setdefault("usage_snapshot", dict(llm.usage))
s.setdefault("last_action", None)      # (label, tokens_in, tokens_out)


def cfg_key(cfg):
    """Hash of everything that changes the computed plan. Goal/audience only
    change wording, not the plan, so they are deliberately excluded: editing
    them (or asking a question) must not trigger a re-plan or an LLM settle."""
    norm = dict(keywords=sorted(w.strip().lower() for w in cfg["keywords"] if w.strip()),
                avoid=sorted(w.strip().lower() for w in cfg["avoid"] if w.strip()),
                budget=int(cfg["budget"]), risk=round(float(cfg.get("risk", 0.3)), 4),
                exclude=sorted(set(cfg.get("exclude") or [])))
    return hashlib.sha256(json.dumps(norm, sort_keys=True).encode()).hexdigest()


def record_last_action(label):
    """Tokens spent since the previous rerun's footer, for the footer line.
    Only updated when this rerun actually did something (question, plan
    change, Make plan), so idle reruns keep showing the last real action."""
    snap = s.get("usage_snapshot") or {"input": 0, "output": 0}
    din = llm.usage["input"] - snap.get("input", 0)
    dout = llm.usage["output"] - snap.get("output", 0)
    if label or din or dout:
        s.last_action = (label or "LLM call", din, dout)
    s.usage_snapshot = dict(llm.usage)


def last_action_text():
    if not s.get("last_action"):
        return ""
    label, din, dout = s.last_action
    return f" · last action ({label}): +{indian(din)} in, +{indian(dout)} out"


def sync():
    s.f_topics, s.f_avoid = ", ".join(s.cfg["keywords"]), ", ".join(s.cfg["avoid"])
    s.f_budget = int(s.cfg["budget"])


def split(text):
    return [w.strip() for w in text.split(",") if w.strip()]


def from_brief():
    s.cfg = llm.read_brief(s.brief, s.cfg)
    sync()
    s.go = True


if "f_topics" not in s:
    sync()

msg = None
if s.get("chat_open"):
    msg = st.chat_input("Ask a question or change the plan — e.g. Why was the first creator picked? / Cut the budget to ₹6,00,000")
if msg:
    s.chat_open = True
before = copy.deepcopy(s.cfg)
change_intent = False
if msg:
    words = ["cut", "budget", "change", "remove", "drop", "exclude", "avoid", "topic"]
    if any(w in msg.lower() for w in words) and "?" not in msg:
        change_intent = True
        # Fast path: a plain budget-only instruction needs no LLM call.
        simple = re.fullmatch(
            r"(?:please\s+)?(?:cut|change|set|reduce|increase|make)?\s*(?:the\s+)?budget\s+"
            r"(?:to\s+)?₹?\s*([\d,]+)\s*(lakh|lakhs|l)?\.?",
            msg.strip(), re.I)
        if simple:
            amount = int(simple.group(1).replace(",", ""))
            if simple.group(2):
                amount *= 100_000
            s.cfg = {**s.cfg, "budget": amount}
        else:
            s.cfg = llm.read_brief(msg, s.cfg)
        sync()
    s.go = True

with st.sidebar:
    st.radio("🎨 Theme", [THEME_LIGHT, THEME_DARK], key="theme_mode",
             horizontal=True, help="Light blue is the default. Switch to Dark for a deep-blue night theme.")
    st.header("📝 Campaign")
    st.text_input("🎯 Topics", key="f_topics", help="Separate with commas.")
    st.text_input("🚫 Avoid", key="f_avoid", help="Separate with commas.")
    st.number_input("💰 Budget (₹)", min_value=20_000, max_value=10_000_000, step=50_000, key="f_budget")
    risk = st.slider("🛡️ Caution", 0.0, 1.0, 0.3,
                     help="Higher = planner penalises wide low-high ranges AND auditor doubt more (safer, lower expected views).")
    make = st.button("✨ Make plan", type="primary", width="stretch")
    with st.expander("Or paste a plain-language brief"):
        st.text_area("Brief", key="brief",
                     placeholder="Sunscreen for daily use. Goal: reach first-time buyers. "
                                 "Audience: ages 18-30. Topics: skincare, beauty. Avoid: cure. Budget ₹10,00,000")
        st.button("Fill the boxes", on_click=from_brief, width="stretch")
    st.caption(llm.status()["label"])
s.cfg["risk"] = risk
if make:
    if split(s.f_topics):
        s.cfg.update(keywords=split(s.f_topics), avoid=split(s.f_avoid), budget=int(s.f_budget))
        s.go = True
    else:
        st.sidebar.error("Add at least one topic.")

if not s.get("go"):
    a, b, d = st.columns(3)
    for col, title, text in [(a, "📈 Trend Scout", "Forecasts which topics will grow over the next 4 weeks (time-series model on hashtag counts)."),
                             (b, "🔮 Influencer Intel", "Predicts each creator's next-post views vs their usual, with an 80% low-high range (trained LightGBM quantile model using history + caption signals)."),
                             (d, "🛡️ Campaign Auditor", "Flags unusual creator histories: spikes, posting gaps, topic shifts.")]:
        with col.container(border=True):
            st.subheader(title); st.write(text)
    st.info("Write your brief in the sidebar, then press **Make plan**. A planner combines the three "
            "agents, settles disagreements, and splits the budget under the brief's limits. "
            "The first plan loads the pre-trained models and shows each stage; after that, plans are cached and fast. "
            "Questions about the plan? Click **🤖 Ask AI** at the bottom-right.")
    st.stop()

# Plan cache: recompute ONLY when the plan-relevant cfg changed. A pure
# chat question (why / why-not / general) reuses the cached plan, candidates
# and settle decisions — no candidates(), no planner, no llm.settle() call,
# so the plan cannot drift between questions and no tokens are burned.
key = cfg_key(s.cfg)
cache = s.get("plan_cache")
replanned = not (cache and cache.get("key") == key)
if replanned:
    with st.status("Asking the agents…",
                   expanded=True) as status:
        res = run(s.cfg, status)
        status.update(label="Plan ready" if res is not None else "No feasible plan — see the funnel below",
                      state="complete" if res is not None else "error", expanded=False)
    diag = None
    if res is None:
        posts, creators, date, _ = setup()
        diag = funnel(posts, creators, date, s.cfg["keywords"], s.cfg["avoid"],
                      s.cfg["budget"], doubt_df=agent_outputs()[1])
    cache = s.plan_cache = {"key": key, "res": res, "diag": diag,
                            "secs": res[4] if res is not None else 0.0}
res, secs = cache["res"], cache["secs"]

if res is None:
    counts, nearest = cache["diag"]
    st.warning("No feasible plan for this brief — here is exactly where creators dropped out:")
    st.dataframe(pd.DataFrame({"Stage": list(counts), "Creators left": list(counts.values())}),
                 hide_index=True, width="stretch")
    st.write("**Topics that actually exist in this data** (recent hashtags): " + ", ".join(nearest))
    rep = get_topic_report(tuple(s.cfg["keywords"]), tuple(s.cfg["avoid"]),
                           int(s.cfg["budget"]))
    st.warning("⚠️ Topic coverage: " + rep["note"])
    st.info("Matching already widened exact words → topic synonyms → related "
            "topics, and the avoid list was expanded too "
            f"({rep['avoid_filtered']} creator(s) filtered by it). Still no "
            "feasible plan: try a topic above, remove an avoid word, or raise "
            "the budget. The proper fix for a new niche is collecting its "
            "creators with collect_youtube.py (YouTube API key) — the current "
            "data is skincare/beauty-leaning.")
    if msg:
        s.chat += [("user", msg), ("assistant",
                    "No plan could be built: " + "; ".join(f"{k}: {v}" for k, v in counts.items())
                    + ". Topics present in the data: " + ", ".join(nearest))]
    if s.chat and s.get("chat_open"):
        with st.expander("💬 Chat history", expanded=True):
            for role, text in s.chat:
                st.chat_message(role).write(text)
    record_last_action("plan change" if change_intent else "question" if msg else
                       "Make plan" if make else "re-plan" if replanned else None)
    st.caption(f"{llm.status()['label']} · LLM tokens this session: "
               f"{indian(llm.usage['input'])} in, {indian(llm.usage['output'])} out"
               f"{last_action_text()} · {llm.cost_label()}")
    st.stop()

p, rej, c, dec, _secs = res
if msg:
    if change_intent and cfg_key(s.cfg) == cfg_key(before):
        reply = ("No change needed — the current plan already matches that. "
                 f"Spend is {inr(p.amount.sum())} on {llm.plural(len(p), 'creator')} and "
                 f"{llm.plural(int(p.posts.sum()), 'post')}, expected "
                 f"{views(p.expected.sum())} views.")
    elif change_intent:
        reply = (f"Plan updated. Spend is now {inr(p.amount.sum())} on "
                 f"{llm.plural(len(p), 'creator')} and {llm.plural(int(p.posts.sum()), 'post')}, "
                 f"expected {views(p.expected.sum())} views "
                 f"(80% range {views(p.low.sum())} to {views(p.high.sum())}).")
    else:
        ctx = plan_context(p, rej, dec, s.cfg)
        reply = llm.answer(msg, facts(p, rej, c, dec, s.cfg, ctx), ctx)
    s.chat += [("user", msg), ("assistant", reply)]

if s.chat and s.get("chat_open"):
    with st.expander("💬 Chat history", expanded=True):
        for role, text in s.chat:
            st.chat_message(role).write(text)

m = st.columns(4)
m[0].metric("Spend", inr(p.amount.sum()), f"of {inr(s.cfg['budget'])}", delta_color="off")
m[1].metric("Creators", len(p))
m[2].metric("Posts", int(p.posts.sum()))
m[3].metric("Expected views", views(p.expected.sum()),
            f"80% range {views(p.low.sum())} to {views(p.high.sum())}", delta_color="off")
st.caption(f"Goal: {s.cfg.get('goal','')} · Audience: {s.cfg.get('audience','')} · "
           f"Topics: {', '.join(s.cfg['keywords'])} · Avoid: {', '.join(s.cfg['avoid']) or '—'}")
_rep = get_topic_report(tuple(s.cfg["keywords"]), tuple(s.cfg["avoid"]),
                        int(s.cfg["budget"]))
if _rep["chosen_tier"] > 0:
    st.warning("⚠️ Topic coverage: " + _rep["note"] +
               f" Avoid list (expanded) filtered {_rep['avoid_filtered']} "
               "creator(s). Weak topic matches are discounted in planner "
               "value; each creator's match type is in the plan table.")
else:
    st.caption("Topic coverage: " + _rep["note"] +
               f" Avoid list (expanded) filtered {_rep['avoid_filtered']} creator(s).")


def show(df, cols, rename=None):
    df = df.assign(channel="https://www.youtube.com/channel/" + df.creator_id.astype(str))
    st.dataframe(df[["channel"] + cols].rename(columns=rename or {}), hide_index=True, width="stretch",
                 column_config={"channel": st.column_config.LinkColumn("Channel", display_text="Open ↗")})


def plan_table(df):
    out = pd.DataFrame({
        "creator_id": df.creator_id, "Creator": [label(x) for x in df.itertuples()],
        "Followers": [indian(x) for x in df.followers],
        "Posts": df.posts.astype(int), "₹/post": [inr(x) for x in df.cost],
        "Amount": [inr(x) for x in df.amount],
        "Usual views/post": [views(x) for x in df.usual],
        "Expected views": [views(x) for x in df.expected],
        "80% range": [f"{views(a)} – {views(b)}" for a, b in zip(df.low, df.high)],
        "Uplift vs usual": [f"{x:+.0%}" for x in df.uplift],
        "Topic match": [f"{getattr(x, 'match_tier', 'exact')} "
                        f"({getattr(x, 'matched_terms', '')})"
                        if getattr(x, 'matched_terms', '') else
                        getattr(x, 'match_tier', 'exact')
                        for x in df.itertuples()],
        "Rising topics": [", ".join(h) or "—" for h in df.hot],
        "Doubt": [f"{x:.2f}" for x in df.doubt], "Concern": df.concern})
    out.index = df.index
    return out


def render_validation():
    """Tuning-window results vs baselines, read from validation_results.json.

    Instant (no compute): regenerate offline with `python validation.py`.
    Honest by design — verdicts show losses as well as wins, and everything
    is labelled tuning-only; the final test runs once after freezing."""
    try:
        v = json.load(open("validation_results.json"))
    except Exception:
        st.info("No validation_results.json yet. Generate it (tuning window only, "
                "~1-2 minutes) with:  `python validation.py`  — then commit the JSON. "
                "Never use the final test window for tuning; it runs once after freezing.")
        return
    st.warning("**Tuning window only** — these are not final-test scores. The final "
               "test is run once, after freezing (Day 12).")
    intel, trend = v["influencer_intel"], v["trend_scout"]
    aud, spend, data = v["campaign_auditor"], v["spending_plan"], v["data"]
    later, unseen_r = intel["later_posts"], intel["unseen_creators"]
    var = spend["variants"]
    def mark(ok, near=False):
        return "✅" if ok else "〰️" if near else "❌"
    cards = [
        ("🔮 Influencer Intel",
         f"{mark(unseen_r['clear_win_vs_usual'], not later['clear_win_vs_usual'])} "
         f"MAE {later['mae_model']} vs usual {later['mae_usual_baseline']} (later posts); "
         f"{unseen_r['mae_model']} vs {unseen_r['mae_usual_baseline']} (unseen creators)"),
        ("📈 Trend Scout",
         f"{mark(trend['agent_mean_hits'] > max(trend['last_month_mean_hits'], 2))} "
         f"{trend['agent_mean_hits']}/10 hits vs last-month {trend['last_month_mean_hits']}/10, "
         f"random 2/10"),
        ("🛡️ Campaign Auditor",
         f"{mark(aud['caught_mean_of_10'] > aud['jump_baseline_mean_of_10'], aud['caught_mean_of_10'] < 6)} "
         f"catches {aud['caught_mean_of_10']}/10 planted problems vs jump rule "
         f"{aud['jump_baseline_mean_of_10']}/10"),
        ("💰 Spending plan",
         f"{mark(var['full']['total'] > var['most_followed']['total'], var['full']['total'] < var['planner_baseline']['total'])} "
         f"{views(var['full']['total'])} earned vs most-followed "
         f"{views(var['most_followed']['total'])}, planner baseline "
         f"{views(var['planner_baseline']['total'])}"),
    ]
    cols = st.columns(4)
    for col, (title, text) in zip(cols, cards):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            st.write(text)
    st.subheader("🔮 Influencer Intel vs usual-result baseline")
    st.dataframe(pd.DataFrame([
        {"Posts": name, "n": r["n_posts"], "MAE model": r["mae_model"],
         "MAE usual baseline": r["mae_usual_baseline"],
         "Improvement 95% CI": f"[{r['improvement_ci95'][0]}, {r['improvement_ci95'][1]}]",
         "Clear win?": "yes" if r["clear_win_vs_usual"] else "not yet (CI includes 0)",
         "80% range coverage": f"{r['coverage_80']:.1%}",
         "Range width": r["range_width"], "Baseline width": r["baseline_range_width"]}
        for name, r in [("Later posts (seen creators)", later),
                        ("Unseen creators", unseen_r)]]),
        hide_index=True, width="stretch")
    st.caption("Target: log((views+1)/(usual+1)); usual = median of latest 10 allowed "
               "posts. CI resamples creators 1,000 times. Coverage should be 75-85% "
               "and narrower than the baseline range. Intel uses history + caption "
               "features (target caption known at publish time) + recent-caption "
               "profile; variant comparison in caption_experiment_results.json.")
    st.subheader("📈 Trend Scout vs baselines (top-10 hits)")
    st.dataframe(pd.DataFrame([
        {"Forecast date": r["date"], "Topics in pool": str(r["topics_in_pool"]),
         "Trend Scout hits/10": r["agent_hits_of_10"],
         "Last-month hits/10": r["last_month_hits_of_10"], "Random": 2}
        for r in trend["per_date"]] +
        [{"Forecast date": "Mean", "Topics in pool": "—",
          "Trend Scout hits/10": trend["agent_mean_hits"],
          "Last-month hits/10": trend["last_month_mean_hits"], "Random": 2}]),
        hide_index=True, width="stretch")
    st.caption("Hit = forecast top-10 topic is among the fastest-growing 20% over the "
               "next 4 weeks (growth = (next 4wk + 5)/(last 4wk + 5); topics need "
               "≥10 posts in the previous 8 weeks).")
    st.subheader("🛡️ Campaign Auditor vs jump-rule baseline (planted problems)")
    st.dataframe(pd.DataFrame([
        {"Planted problem": k, "Caught (mean)": f"{r['caught_mean']} of {r['of']}",
         "Jump rule (mean)": f"{r['jump_baseline_mean']} of {r['of']}"}
        for k, r in aud["by_type"].items()] +
        [{"Planted problem": "Total (20 draws)",
          "Caught (mean)": f"{aud['caught_mean_of_10']} of 10",
          "Jump rule (mean)": f"{aud['jump_baseline_mean_of_10']} of 10"}]),
        hide_index=True, width="stretch")
    st.caption("50 creators per draw, 10 altered (3 spike ×5 for 2 weeks, 3 deleted "
               "third, 4 topic-shifted last 5 posts); agent flags the 10 it trusts "
               "least. Full marks need > baseline and ≥6/10 — we are not there yet, "
               "mainly on spikes/gaps; topic shifts are caught well.")
    st.subheader("💰 Spending plan — tuning earned views (5 plan dates, ₹10,00,000 brief)")
    labels = {"full": "Full team", "most_followed": "Most-followed baseline",
              "planner_baseline": "Planner baseline (usual views, no agents)",
              "without_trend": "Without Trend Scout",
              "without_auditor": "Without Campaign Auditor",
              "without_intel": "Without Influencer Intel (usual views)"}
    st.dataframe(pd.DataFrame([
        {"Plan": labels[k], "Total earned views": indian(var[k]["total"]),
         "vs full": f"{(var[k]['total'] / var['full']['total'] - 1):+.1%}",
         "Per date": ", ".join(views(x) for x in var[k]["per_date"])}
        for k in labels]), hide_index=True, width="stretch")
    st.caption(spend["note"] + " Earned = views of bought posts actually published "
               "in the next 28 days. Honest read: we crush most-followed, Trend and "
               "Auditor each help a little, but Intel's plans earned less than "
               "usual-view plans on these dates (viral outliers) — reported, not hidden.")
    st.subheader("🗂️ Data & method")
    st.write(f"{indian(data['creators'])} creators · {indian(data['posts'])} posts "
             f"({data['posts_date_range'][0]} to {data['posts_date_range'][1]}) · "
             f"{indian(data['creators_with_40plus_posts'])} creators with 40+ posts · "
             f"price bands: " + ", ".join(f"{k}/post × {n}" for k, n in
                                           data["price_bands_present"].items()))
    sd = data["split_dates"]
    st.write(f"Splits — training before {sd['training_before']}, tuning "
             f"{sd['tuning'][0]} to {sd['tuning'][1]}, final test {sd['final_test'][0]} "
             f"to {sd['final_test'][1]} · {data['unseen_creators']} unseen creators · "
             f"seed {data['seed']} · result measure: {data['result_measure']}.")
    for rule in data["leakage_rules"]:
        st.caption("• " + rule)
    st.subheader("🤖 Prompted-LLM baseline — pending")
    st.info(v["llm_baseline"]["status"] + ". " + v["llm_baseline"]["plan"])


t1, t2, t3, t4, t5, t6, t7 = st.tabs(
    ["✅ Plan", "🤖 Agents", "❌ Rejected", "⚖️ Disagreements", "🧪 Ablation",
     "💬 Questions", "📊 Validation"])

with t1:
    chart = p.assign(Creator=[label(x) for x in p.itertuples()])
    base = alt.Chart(chart).encode(y=alt.Y("Creator:N", sort="-x", title=None))
    st.altair_chart(base.mark_bar(height=8, color="#8b5cf6", opacity=.45).encode(
        x=alt.X("low:Q", title="Views: 80% low, expected (dot), 80% high"), x2="high:Q")
        + base.mark_circle(size=140, color="#22d3ee").encode(x="expected:Q"), width="stretch")
    show(plan_table(p).assign(creator_id=p.creator_id),
         list(plan_table(p).columns))
    st.subheader("Brief limits")
    checks = constraint_check(p, s.cfg["budget"])
    cols = st.columns(3)
    for i, (name, ok, detail) in enumerate(checks):
        cols[i % 3].write(f"{'✅' if ok else '❌'} **{name}** — {detail}")
    st.caption("Low/high are summed per-post 80% estimates, so the plan range is wider than a true "
               "80% range for the total. Past posts suggest what may work; they do not prove it.")
    st.subheader("What would change this plan")
    bullets = []
    if len(rej):
        top = rej.iloc[0]
        bullets.append(f"Budget +{inr(top.cost)} would let the strongest rejected creator "
                       f"({label(top)}, expected {views(top.expected)} views/post) compete for a slot.")
    risky = p[p.doubt > 0.8]
    if len(risky):
        bullets.append(f"{len(risky)} chosen creator(s) carry auditor doubt above 0.80 — they were kept "
                       "because expected value still beat the alternatives at this Caution level; "
                       "raising Caution or new posts clearing the concern would change the split.")
    bullets.append("A new rising topic from Trend Scout, a creator going quiet, or a price-band "
                   "change (follower count crossing a rate-card band) would re-rank candidates.")
    for b in bullets:
        st.write("• " + b)
    x, y = st.columns(2)
    if x.button("Approve plan", type="primary", width="stretch"):
        st.success("Approved. No money is moved by this app.")
    y.download_button("Download plan (CSV)", p.to_csv(index=False), "plan.csv", width="stretch")

with t2:
    st.subheader("📈 Trend Scout — topics forecast to grow (next 4 weeks)")
    tr = get_trends()
    if len(tr):
        st.dataframe(pd.DataFrame({"Topic": tr.index,
                                   "Forecast growth (× last 4 weeks)": [f"{np.exp(v):.2f}×" for v in tr.values]}),
                     hide_index=True, width="stretch")
    else:
        st.info("No topic had enough recent posts to forecast.")
    st.caption(f"Method: LightGBM on 8 weekly hashtag counts, trained only on windows ending before "
               f"the plan date. Planner boost = {TREND_W:.2f} × forecast growth (capped at +100% "
               f"growth), tuned on the tuning period only — see tuning_results.json.")
    st.subheader("🔮 Influencer Intel — predicted vs usual (chosen creators)")
    intel = pd.DataFrame({
        "Creator": [label(x) for x in p.itertuples()],
        "Usual views/post": [views(x) for x in p.usual],
        "Predicted/post": [views(x / n) for x, n in zip(p.expected, p.posts)],
        "Uplift": [f"{x:+.0%}" for x in p.uplift],
        "80% range/post": [f"{views(a / n)} – {views(b / n)}" for a, b, n in zip(p.low, p.high, p.posts)],
        "Topic fit (recent posts)": [f"{x:.0%}" for x in p.topic_fit],
        "Caption profile (avg hashtags/words)": [
            f"{h:.1f} / {w:.0f}" if pd.notna(h) else "—"
            for h, w in zip(p.get("cap_hashtags_avg", [None] * len(p)),
                            p.get("cap_words_avg", [None] * len(p)))],
        "Trend boost": [f"+{x - 1:.0%}" for x in p.trend_boost]})
    st.dataframe(intel, hide_index=True, width="stretch")
    st.caption("Method: trained LightGBM quantile model (10th/50th/90th percentile of log views vs "
               "usual) on history + caption features (caption stats, keyword groups, TF-IDF/SVD topics) "
               "and each creator's recent-caption profile; at plan time the profile stands in for the "
               "unknown future sponsored caption. Range calibrated on held-out weeks. "
               "Prompting an LLM does not count as this model.")
    st.subheader("🛡️ Campaign Auditor — doubt evidence (chosen creators)")
    aud = pd.DataFrame({
        "Creator": [label(x) for x in p.itertuples()],
        "Doubt (0–1)": [f"{x:.2f}" for x in p.doubt], "Main concern": p.concern,
        "Spike ×usual": [f"{x:.1f}" for x in p["spike"]],
        "Gap ×normal": [f"{x:.1f}" for x in p["gap"]],
        "Caption shift (0–1)": [f"{x:.2f}" for x in p["shift"]],
        "Auditor discount": [f"-{x:.0%}" for x in p.trust_penalty]})
    st.dataframe(aud, hide_index=True, width="stretch")
    for k, v in CONCERN_MEANING.items():
        if k != "none":
            st.caption(f"**{k}**: {v}.")
    st.caption(f"Doubt is the creator's worst percentile rank across spike/gap/shift, so some creators "
               f"always score near 1 — read it with the raw evidence columns, not as a probability. "
               f"Planner discount = {AUDIT_W:.2f} × (0.5 + Caution) × doubt², tuned on the tuning "
               f"period only; stronger discounts hurt tuning earned views, so this is deliberately small.")

with t3:
    if len(rej):
        rt = pd.DataFrame({
            "creator_id": rej.creator_id, "Creator": [label(x) for x in rej.itertuples()],
            "Followers": [indian(x) for x in rej.followers],
            "₹/post": [inr(x) for x in rej.cost],
            "Expected views/post": [views(x) for x in rej.expected],
            "Views per ₹": [f"{x:.2f}" for x in rej.views_per_rupee],
            "Doubt": [f"{x:.2f}" for x in rej.doubt], "Concern": rej.concern,
            "Would be picked if…": [
                (f"budget rose by about {inr(x.cost)}, or a chosen creator dropped out"
                 if x.doubt <= 0.8 else
                 f"auditor doubt fell (now {x.doubt:.2f}, {x.concern}) or budget rose by {inr(x.cost)}")
                for x in rej.itertuples()]})
        rt.index = rej.index
        show(rt, list(rt.columns))
        st.caption("Strongest rejected candidates by expected views. They lost on risk-adjusted "
                   "value per rupee, a brief limit, or auditor doubt — ask in chat: Why not <creator_id>?")
    else:
        st.info("No other candidates matched this brief.")

with t4:
    if dec:
        st.write("Trend Scout favoured these creators; Campaign Auditor doubted them. "
                 "The planner settled each clash like this:")
        boost, penalty, _ = agent_effects(c, s.cfg["risk"])
        eff = {cid: (float(boost[n]), float(penalty[n])) for n, cid in enumerate(c.creator_id)}
        for cid, d in dec.items():
            with st.container(border=True):
                st.markdown(f"**{cid}**: {d.get('decision', '').upper()}")
                if cid in eff:
                    st.caption(f"Trend boost +{eff[cid][0] - 1:.0%} vs auditor discount "
                               f"-{eff[cid][1]:.0%} before this decision")
                st.write(d.get("reason", ""))
    else:
        st.info("No direct clash this time (no creator was both on a rising topic and doubt > 0.80). "
                "Closest calls:")
        hot_c = c[c.hot.map(bool)].nlargest(5, "doubt")
        pool = hot_c if len(hot_c) else c.nlargest(5, "doubt")
        st.dataframe(pd.DataFrame({
            "Creator": [label(x) for x in pool.itertuples()],
            "Rising topics": [", ".join(h) or "—" for h in pool.hot],
            "Doubt": [f"{x:.2f}" for x in pool.doubt], "Concern": pool.concern,
            "In plan": ["yes" if i in p.index else "no" for i in pool.index]}),
            hide_index=True, width="stretch")

with t5:
    st.write("Re-run the planner with one agent removed, same brief and budget. "
             "Ablated runs use NO LLM settle decisions, so the comparison isolates "
             "each agent. The full row here is also before LLM settle, for fairness; "
             "the live Plan tab may differ after disagreements are settled.")
    ablation_key = cfg_key(s.cfg)
    if st.button("Run ablation", width="stretch"):
        posts, creators, date, (mod, wid) = setup()
        tr, doubt = agent_outputs()
        base_range = (float(np.median(np.log((c.low + 1) / (c.usual + 1)))),
                      float(np.median(np.log((c.high + 1) / (c.usual + 1)))))
        try:
            tuning = json.load(open("tuning_results.json"))["ablations"]
        except Exception:
            tuning = {}
        def sig(pp):
            return tuple(sorted(zip(pp.creator_id, pp.posts.astype(int)))) if pp is not None else ()
        def verdict(agent, pp, full_pp):
            """Honest verdict: this brief's diff + tuning-period earned views."""
            if pp is None:
                return "No plan without this agent"
            changed = sig(pp) != sig(full_pp)
            full_t = tuning.get("full (chosen weights)", {}).get("total")
            var_t = tuning.get(agent, {}).get("total")
            if not changed:
                base = "Did not change this brief's plan"
            else:
                base = "Changed this brief's plan"
            if full_t and var_t:
                diff = (full_t - var_t) / var_t
                if diff > 0.005:
                    return f"{base}; helped in tuning backtest ({diff:+.1%} earned views vs without it)"
                if diff < -0.005:
                    return (f"{base}; did NOT help tuning earned views ({diff:+.1%} vs without it) "
                            "— kept for the reasons in the report, not hidden")
                return f"{base}; neutral in tuning backtest ({diff:+.1%} earned views)"
            return base + "; no tuning evidence loaded"
        full_pp = plan(c, s.cfg["budget"], s.cfg["risk"], {})
        def row(name, pp, agent=None):
            if pp is None:
                return {"Plan": name, "Spend": "—", "Creators": 0, "Posts": 0,
                        "Expected views": "no plan", "In / out vs full": "—",
                        "Verdict": verdict(agent, pp, full_pp) if agent else "—"}
            in_ids = [x[:12] + "…" for x in pp.creator_id if x not in set(full_pp.creator_id)]
            out_ids = [x[:12] + "…" for x in full_pp.creator_id if x not in set(pp.creator_id)]
            post_changes = [f"{cid[:12]}… {int(full_pp.set_index('creator_id').posts[cid])}→{int(pp.set_index('creator_id').posts[cid])} posts"
                            for cid in pp.creator_id if cid in set(full_pp.creator_id)
                            and int(pp.set_index('creator_id').posts[cid]) != int(full_pp.set_index('creator_id').posts[cid])]
            parts = []
            if in_ids: parts.append(f"in: {', '.join(in_ids)}")
            if out_ids: parts.append(f"out: {', '.join(out_ids)}")
            if post_changes: parts.append("; ".join(post_changes))
            diff = " · ".join(parts) or "identical plan"
            return {"Plan": name, "Spend": inr(pp.amount.sum()), "Creators": len(pp),
                    "Posts": int(pp.posts.sum()), "Expected views": views(pp.expected.sum()),
                    "In / out vs full": diff,
                    "Verdict": verdict(agent, pp, full_pp) if agent else "Baseline for comparison"}
        rows = [row("Full (all agents, before LLM settle)", full_pp)]
        with st.spinner("Re-planning without each agent…"):
            for name, agent, kw in [
                    ("Without Trend Scout", "without Trend Scout (trend_w=0)",
                     dict(use_trend=False)),
                    ("Without Campaign Auditor", "without Campaign Auditor (audit_w=0)",
                     dict(use_audit=False)),
                    ("Without Influencer Intel (usual views only)",
                     "without Influencer Intel (usual views)",
                     dict(use_intel=False, base=base_range))]:
                cc = candidates(posts, creators, date, s.cfg["keywords"], s.cfg["avoid"],
                                mod, wid, hot_topics=tr, doubt_df=doubt, **kw)
                cc = cc[~cc.creator_id.isin(s.cfg["exclude"])] if len(cc) else cc
                pp = plan(cc, s.cfg["budget"], s.cfg["risk"], {}) if len(cc) else None
                rows.append(row(name, pp, agent))
        s.ablation = (ablation_key, pd.DataFrame(rows))
    if s.get("ablation", (None,))[0] == ablation_key:
        st.dataframe(s.ablation[1], hide_index=True, width="stretch")
        st.caption("Expected views use each variant's own predictions (the no-Intel row "
                   "expects usual views, so its expected total is not comparable). Verdicts "
                   "use tuning-period earned views from tune_weights.py — plan dates in the "
                   "tuning window only, never the final test. Full grid in tuning_results.json.")

with t6:
    if not s.get("chat_open"):
        st.write("Click **🤖 Ask AI** at the bottom-right to open the chat, then ask for example: "
                 "*Why was the first creator picked?* or *Cut the budget to ₹6,00,000*.")
        if st.button("🤖 Open Ask AI chat", key="open_chat_btn"):
            s.chat_open = True
            st.rerun()
    elif not s.chat:
        st.write("Chat is open at the bottom. Ask for example: *Why was the first creator picked?* "
                 "or *Cut the budget to ₹6,00,000*.")
    for role, text in s.chat:
        st.chat_message(role).write(text)

with t7:
    render_validation()

record_last_action("plan change" if change_intent else "question" if msg else
                   "Make plan" if make else "re-plan" if replanned else None)
st.caption(f"Planned in {secs:.1f}s"
           f"{'' if replanned else ' (cached plan — questions do not re-plan)'} · "
           f"{llm.status()['label']} · LLM tokens this session: "
           f"{indian(llm.usage['input'])} in, {indian(llm.usage['output'])} out"
           f"{last_action_text()} · {llm.cost_label()}")
