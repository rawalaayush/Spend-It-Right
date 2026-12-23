import os, time, pandas as pd, streamlit as st
import altair as alt
import llm
from core import load, train_intel
from planner import candidates, plan

st.set_page_config(page_title="Spend It Right", page_icon="🎯", layout="wide")
st.markdown("""<style>
.stApp{background-image:
 radial-gradient(rgba(139,92,246,.22) 1px,transparent 1.5px),
 radial-gradient(circle at 90% 5%,rgba(139,92,246,.30),transparent 38%),
 radial-gradient(circle at 25% 95%,rgba(34,211,238,.22),transparent 42%),
 radial-gradient(circle at 70% 60%,rgba(236,72,153,.13),transparent 35%);
 background-size:26px 26px,100% 100%,100% 100%,100% 100%;background-attachment:fixed}
[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{background-image:linear-gradient(180deg,rgba(139,92,246,.20),rgba(34,211,238,.08))}
.team{display:inline-block;margin-top:14px;padding:4px 14px;border-radius:99px;border:1px solid rgba(255,255,255,.5);font-weight:700}
.stApp{background-image:
 radial-gradient(circle at 12% 8%,rgba(139,92,246,.30),transparent 38%),
 radial-gradient(circle at 92% 18%,rgba(34,211,238,.24),transparent 36%),
 radial-gradient(circle at 70% 95%,rgba(236,72,153,.20),transparent 42%),
 radial-gradient(rgba(139,92,246,.22) 1px,transparent 1.6px);
 background-size:auto,auto,auto,24px 24px;background-attachment:fixed}
[data-testid="stHeader"]{background:transparent}
[data-testid="stBottom"]>div{background:transparent}
[data-testid="stSidebar"]{background-image:linear-gradient(180deg,rgba(139,92,246,.20),rgba(34,211,238,.08))}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:16px}
.hero{box-shadow:0 14px 40px rgba(91,46,201,.35)}
.hero{padding:28px 32px;border-radius:18px;background:linear-gradient(120deg,#1b1145,#5b2ec9 60%,#0e7490);color:#fff;margin-bottom:18px}
.hero h1{margin:0;padding:0;font-size:2.4rem;color:#fff}.hero p{margin:6px 0 0;opacity:.85}
[data-testid="stMetric"]{border:1px solid rgba(139,92,246,.4);border-radius:14px;padding:14px 18px;background:rgba(139,92,246,.08)}
</style><div class="hero"><h1>🎯 Spend It Right</h1><p>Back creators with evidence, not follower counts.</p><span class="team">⚡ Team PunkkX</span></div>""",
            unsafe_allow_html=True)
if os.path.exists("data/SYNTHETIC"):
    st.error("Demo data: creators and results are made up.")

@st.cache_resource
def setup():
    posts, creators = load()
    date = posts.date.max() + pd.Timedelta(days=1)
    return posts, creators, date, train_intel(posts, date - pd.Timedelta(days=7))

@st.cache_data(show_spinner="Asking the agents")
def get_candidates(keywords, avoid):
    posts, creators, date, (m, w) = setup()
    return candidates(posts, creators, date, list(keywords), list(avoid), m, w)

def run(cfg):
    start = time.time()
    c = get_candidates(tuple(cfg["keywords"]), tuple(cfg["avoid"]))
    if len(c):
        c = c[~c.creator_id.isin(cfg["exclude"])]
    if not len(c):
        return None
    clash = c[c.hot.map(bool) & (c.doubt > .9)].nlargest(10, "expected")
    dec = llm.settle(clash[["creator_id", "hot", "concern", "doubt"]].to_dict("records"))
    p = plan(c, cfg["budget"], cfg["risk"], dec)
    return None if p is None else (p, c.drop(p.index).nlargest(8, "expected"), c, dec, time.time() - start)

def facts(p, rej, c, dec, cfg):
    line = lambda x, s: (f"{x.creator_id}: {s}; followers {x.followers}; price per post {x.cost}; "
        f"expected per post/plan views {x.expected:.0f} (low {x.low:.0f}, high {x.high:.0f}); "
        f"rising topics {x.hot or 'none'}; auditor doubt {x.doubt:.2f} ({x.concern}). "
        + dec.get(x.creator_id, {}).get("reason", ""))
    return "\n".join([f"Budget {cfg['budget']}; spent {p.amount.sum()}."]
        + [line(x, f"CHOSEN, {x.posts} posts, amount {x.amount}") for x in p.itertuples()]
        + [line(x, "NOT CHOSEN: lower risk-adjusted value or a limit") for x in rej.itertuples()])

s = st.session_state
s.setdefault("cfg", dict(goal="Reach first-time buyers", keywords=["skincare", "beauty"],
                         avoid=["cure"], budget=1_000_000, exclude=[], risk=0.3))
s.setdefault("chat", [])
def sync():
    """Show the current settings in the sidebar boxes."""
    s.f_topics, s.f_avoid = ", ".join(s.cfg["keywords"]), ", ".join(s.cfg["avoid"])
    s.f_budget = int(s.cfg["budget"])

def split(text):
    return [w.strip() for w in text.split(",") if w.strip()]

def from_brief():
    s.cfg = llm.read_brief(s.brief, s.cfg)
    sync()

if "f_topics" not in s:
    sync()

# Chat is read first, so a change made there also shows in the boxes
msg = st.chat_input("Ask a question or change the plan")
if msg:
    before = dict(s.cfg)
    words = ["cut", "budget", "change", "remove", "drop", "exclude", "avoid", "topic"]
    if any(w in msg.lower() for w in words) and "?" not in msg:
        s.cfg = llm.read_brief(msg, s.cfg)
        sync()
    s.go = True

with st.sidebar:
    st.header("📝 Campaign")
    st.text_input("🎯 Topics", key="f_topics", help="Separate with commas.")
    st.text_input("🚫 Avoid", key="f_avoid", help="Separate with commas.")
    st.number_input("💰 Budget (₹)", min_value=20_000, max_value=10_000_000, step=50_000, key="f_budget")
    risk = st.slider("🛡️ Caution", 0.0, 1.0, 0.3, help="Higher values prefer creators with narrower view ranges.")
    make = st.button("✨ Make plan", type="primary", width="stretch")
    with st.expander("Or paste a plain-language brief"):
        st.text_area("Brief", key="brief", placeholder="Sunscreen. Topics: skincare, beauty. Avoid: cure. Budget ₹10,00,000")
        st.button("Fill the boxes", on_click=from_brief, width="stretch")
s.cfg["risk"] = risk
if make:
    if split(s.f_topics):
        s.cfg.update(keywords=split(s.f_topics), avoid=split(s.f_avoid), budget=int(s.f_budget))
        s.go = True
    else:
        st.sidebar.error("Add at least one topic.")

if not s.get("go"):
    a, b, d = st.columns(3)
    for col, title, text in [(a, "📈 Trend Scout", "Forecasts which topics will grow."),
                             (b, "🔮 Influencer Intel", "Predicts views with a low-high range."),
                             (d, "🛡️ Campaign Auditor", "Flags unusual creator histories.")]:
        with col.container(border=True):
            st.subheader(title); st.write(text)
    st.info("Write your brief in the sidebar, then press **Make plan**.")
    st.stop()

with st.spinner("The agents are working. The first run can take a few minutes."):
    res = run(s.cfg)
if res is None:
    st.warning("No valid plan. Change the topics or raise the budget.")
    st.stop()
p, rej, c, dec, secs = res
if msg:
    reply = llm.answer(msg, facts(p, rej, c, dec, s.cfg)) if s.cfg == before else f"Plan updated. Spend is now ₹{p.amount.sum():,}."
    s.chat += [("user", msg), ("assistant", reply)]

m = st.columns(4)
m[0].metric("Spend", f"₹{p.amount.sum():,}", f"of ₹{s.cfg['budget']:,}", delta_color="off")
m[1].metric("Creators", len(p))
m[2].metric("Posts", int(p.posts.sum()))
m[3].metric("Expected views", f"{p.expected.sum():,.0f}", f"{p.low.sum():,.0f} to {p.high.sum():,.0f}", delta_color="off")

link = {"channel": st.column_config.LinkColumn("Channel", display_text="Open ↗")}
def show(df, cols):
    df = df.assign(channel="https://www.youtube.com/channel/" + df.creator_id.astype(str))
    st.dataframe(df[["channel"] + cols], hide_index=True, width="stretch", column_config=link)

cols = ["creator_id", "posts", "amount", "low", "expected", "high", "doubt", "concern"]
t1, t2, t3, t4 = st.tabs(["✅ Plan", "❌ Rejected", "⚖️ Disagreements", "💬 Questions"])
with t1:
    base = alt.Chart(p).encode(y=alt.Y("creator_id:N", sort="-x", title=None))
    st.altair_chart(base.mark_bar(height=8, color="#8b5cf6", opacity=.45).encode(
        x=alt.X("low:Q", title="Views: low, expected (dot), high"), x2="high:Q")
        + base.mark_circle(size=140, color="#22d3ee").encode(x="expected:Q"), width="stretch")
    show(p, cols)
    st.caption("Low and high are summed per-post estimates. Past posts do not prove future results. "
               "New posts, new rising topics or an auditor concern would change the plan.")
    x, y = st.columns(2)
    if x.button("Approve plan", type="primary", width="stretch"):
        st.success("Approved. No money is moved by this app.")
    y.download_button("Download plan", p[cols].to_csv(index=False), "plan.csv", width="stretch")
with t2:
    show(rej, ["creator_id", "cost", "expected", "doubt", "concern"])
with t3:
    if not dec:
        st.info("The agents had no disagreement this time.")
    for cid, d in dec.items():
        with st.container(border=True):
            st.markdown(f"**{cid}**: {d.get('decision', '').upper()}"); st.write(d.get("reason", ""))
with t4:
    if not s.chat:
        st.write("Type in the box below, for example: *Why not* followed by a creator ID.")
    for role, text in s.chat:
        st.chat_message(role).write(text)
st.caption(f"{secs:.1f}s · LLM tokens this session: {llm.usage['input']} in, {llm.usage['output']} out")
