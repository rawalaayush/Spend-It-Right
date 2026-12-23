import os, time, pandas as pd, streamlit as st
import llm
from core import load, train_intel
from planner import candidates, plan

st.set_page_config(page_title="Spend It Right", layout="wide")
st.title("Spend It Right")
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
brief = st.text_area("Campaign brief", "Sunscreen for daily use. Topics: skincare, beauty. Avoid: cure. Budget ₹10,00,000")
s.cfg["risk"] = st.slider("Caution", 0.0, 1.0, 0.3)
if st.button("Make plan"):
    s.cfg = llm.read_brief(brief, s.cfg); s.go = True
msg = st.chat_input("Ask a question or change the plan")
if msg:
    before = dict(s.cfg)
    if any(w in msg.lower() for w in ["cut", "budget", "change", "remove", "drop", "exclude", "avoid", "topic"]) and "?" not in msg:
        s.cfg = llm.read_brief(msg, s.cfg)
    s.go = True
if s.get("go"):
    res = run(s.cfg)
    if res is None:
        st.warning("No valid plan. Change the topics or raise the budget.")
    else:
        p, rej, c, dec, secs = res
        if msg:
            reply = llm.answer(msg, facts(p, rej, c, dec, s.cfg)) if s.cfg == before else f"Plan updated. Spend is now ₹{p.amount.sum():,}."
            s.chat += [("user", msg), ("assistant", reply)]
        cols = ["creator_id", "posts", "amount", "low", "expected", "high", "hot", "doubt", "concern"]
        st.subheader(f"Plan: ₹{p.amount.sum():,} of ₹{s.cfg['budget']:,}")
        st.dataframe(p[cols], hide_index=True)
        st.caption("Low and high are summed per-post estimates. Past posts do not prove future results. "
                   "The plan would change with new posts, a drop in an audit score, or new rising topics.")
        st.subheader("Rejected candidates"); st.dataframe(rej[["creator_id", "cost", "expected", "doubt", "concern"]], hide_index=True)
        st.subheader("Disagreements settled"); st.write(dec or "None this time.")
        st.caption(f"{secs:.1f}s. LLM tokens this session: {llm.usage['input']} in, {llm.usage['output']} out.")
        if st.button("Approve plan"):
            st.success("Approved. No money is moved by this app.")
        st.download_button("Download plan", p[cols].to_csv(index=False), "plan.csv")
for role, text in s.chat:
    st.chat_message(role).write(text)
