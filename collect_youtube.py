"""Collect public YouTube data into data/posts.csv and data/creators.csv.

Uses the official YouTube Data API v3 only (no scraping): set YT_KEY in
the environment (never commit it, never paste it in chat). Safe to run
again: channels already saved are skipped, new creators are MERGED into
the existing data (deduped), and every run appends to
data/provenance.json (source, queries, date, counts, licence note).

Multi-topic:  YT_KEY=... python collect_youtube.py --topics gaming,tech,fitness,cooking
Default topics keep the original skincare/beauty-leaning queries.
Quota: search=100 units/query, channels/videos/playlistItems=1 unit per
call; free quota is 10,000 units/day, so one topic (~8 searches + a few
hundred channel/video calls) fits in a day; run one topic per day.
After collecting, retrain + revalidate: python train_models.py &&
python validation.py (tuning window only)."""
import os, sys, json, time, datetime as dt, requests, pandas as pd
import xml.etree.ElementTree as ET

TOPIC_QUERIES = {
    "skincare": ["sunscreen review", "skincare routine india", "skincare for beginners",
                 "college skincare", "glowing skin routine", "dermat skincare hindi"],
    "beauty": ["beauty tips hindi", "makeup tutorial india", "affordable beauty haul",
               "beauty vlogger small channel", "grooming tips men", "daily routine vlog girl"],
    "outdoor": ["outdoor vlog india", "trekking vlog india", "camping vlog india", "travel skincare"],
    "gaming": ["gaming india hindi", "bgmi gameplay india", "free fire gameplay hindi",
               "valorant india gameplay", "minecraft hindi gameplay", "gaming headset review india",
               "esports india", "gta gameplay hindi"],
    "tech": ["tech review india hindi", "smartphone review india", "budget gadget review india",
             "headphones review india", "laptop review india student", "unboxing india tech",
             "earbuds review hindi", "camera review india"],
    "fitness": ["fitness india hindi", "gym workout india", "home workout hindi",
                "yoga india hindi", "weight loss journey india", "protein diet india",
                "fitness vlogger india", "morning workout routine"],
    "cooking": ["cooking india hindi recipe", "healthy recipe india", "high protein recipe india",
                "indian food vlog", "easy snack recipe hindi", "home cooking india",
                "meal prep india", "street food india vlog"],
    "fashion": ["fashion india haul", "outfit ideas india", "saree styling india",
                "fashion vlogger india", "ethnic wear haul india", "ootd india"],
    "travel": ["travel vlog india hindi", "india travel guide", "budget travel india",
               "road trip india vlog", "travel vlogger small channel india"],
}
_topics_arg = next((a.split("=", 1)[1] for a in sys.argv
                    if a.startswith("--topics=")), None)
if "--topics" in sys.argv:
    _topics_arg = sys.argv[sys.argv.index("--topics") + 1]
TOPICS = [t.strip() for t in (_topics_arg or "skincare,beauty,outdoor").split(",") if t.strip()]
_unknown = [t for t in TOPICS if t not in TOPIC_QUERIES]
if _unknown:
    sys.exit(f"Unknown topics {_unknown}; choose from {sorted(TOPIC_QUERIES)}")
QUERIES = [q for t in TOPICS for q in TOPIC_QUERIES[t]]
TARGET = 400
if "--help" in sys.argv or "-h" in sys.argv:
    print(__doc__)
    print("Topics:", ", ".join(sorted(TOPIC_QUERIES)))
    print("Example: YT_KEY=... python collect_youtube.py --topics gaming,tech")
    sys.exit(0)
KEY = os.getenv("YT_KEY", "")
if not KEY and "--backfill-names" not in sys.argv:
    KEY = input("Paste your API key and press Enter: ").strip()

def api(path, **params):
    r = requests.get(f"https://www.googleapis.com/youtube/v3/{path}", params=params,
                     headers={"X-goog-api-key": KEY}, timeout=30)
    if r.status_code != 200:
        err = r.json().get("error", {})
        raise RuntimeError(f"{r.status_code}: {err.get('message')}")
    return r.json()

def save(rows, name):
    path = f"data/real/{name}.csv"
    pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)

def channel_ids():
    cache = "data/real/found.json"
    found = json.load(open(cache)) if os.path.exists(cache) else {"done": [], "ids": []}
    for q in QUERIES:
        if q in found["done"]:
            continue
        try:
            res = api("search", part="snippet", q=q, type="video", maxResults=50, regionCode="IN")
        except RuntimeError as e:
            print("Search stopped:", e); break
        found["ids"] = list(dict.fromkeys(found["ids"] + [i["snippet"]["channelId"] for i in res["items"]]))
        found["done"].append(q)
        json.dump(found, open(cache, "w"))
        print(f"'{q}': {len(found['ids'])} channels found so far")
    return found["ids"]

def videos(playlist):
    ids, token = [], None
    for _ in range(6):                                   # newest 300 uploads at most
        res = api("playlistItems", part="contentDetails", playlistId=playlist, maxResults=50,
                  **({"pageToken": token} if token else {}))
        ids += [i["contentDetails"]["videoId"] for i in res["items"]]
        token = res.get("nextPageToken")
        if not token:
            break
    out = []
    for i in range(0, len(ids), 50):
        for v in api("videos", part="snippet,statistics", id=",".join(ids[i:i + 50]))["items"]:
            if "viewCount" in v["statistics"]:
                out.append(dict(creator_id=v["snippet"]["channelId"], date=v["snippet"]["publishedAt"][:10],
                                caption=v["snippet"]["title"], views=int(v["statistics"]["viewCount"])))
    return out


def rss_name(cid):
    """Channel title from the public RSS feed (no API key; no handle in feed)."""
    r = requests.get(f"https://www.youtube.com/feeds/videos.xml?channel_id={cid}",
                     headers={"User-Agent": "Mozilla/5.0 (Spend It Right research)"}, timeout=20)
    if r.status_code in (403, 429):
        raise RuntimeError(f"RSS blocked/rate-limited ({r.status_code}) — stopping, retry later")
    if r.status_code != 200:
        return ""
    root = ET.fromstring(r.content)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    el = root.find("a:author/a:name", ns)
    if el is None:
        el = root.find("a:title", ns)
    return (el.text or "").strip() if el is not None else ""

def backfill_names():
    """Add name/handle to creators already saved (they were skipped on re-runs).
    With YT_KEY set: Data API (name + handle). Without: public RSS feeds
    (name only), sequential with a small delay, checkpointed as it goes."""
    for path in ("data/creators.csv", "data/real/creators.csv"):
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path, dtype={"name": object, "handle": object})
        for col in ("name", "handle"):
            if col not in df.columns:
                df[col] = ""
            df[col] = df[col].fillna("")
        todo = df[df.name == ""].creator_id.tolist()
        if KEY:
            info = {}
            for i in range(0, len(todo), 50):
                for ch in api("channels", part="snippet", id=",".join(todo[i:i + 50]),
                              maxResults=50)["items"]:
                    info[ch["id"]] = (ch["snippet"]["title"], ch["snippet"].get("customUrl", ""))
            for cid, (name, handle) in info.items():
                df.loc[df.creator_id == cid, ["name", "handle"]] = [name, handle]
            df.to_csv(path, index=False)
        else:
            print(f"{path}: no YT_KEY, using public RSS feeds for {len(todo)} creators")
            for n, cid in enumerate(todo, 1):
                try:
                    name = rss_name(cid)
                except (RuntimeError, requests.RequestException, ET.ParseError) as e:
                    print("Stopped:", e)
                    break
                if name:
                    df.loc[df.creator_id == cid, "name"] = name
                if n % 25 == 0:
                    df.to_csv(path, index=False)
                    print(f"  {n}/{len(todo)} checked, "
                          f"{df.name.ne('').sum()} named so far")
                time.sleep(0.4)
            df.to_csv(path, index=False)
        print(f"{path}: names for {df.name.ne('').sum()}/{len(df)} creators")

if "--backfill-names" in sys.argv:
    backfill_names()
    sys.exit(0)

os.makedirs("data/real", exist_ok=True)
# Merge into existing data: creators already in data/creators.csv (or a
# previous data/real run) are skipped, never overwritten or deleted.
have = set()
for _p in ("data/creators.csv", "data/real/creators.csv"):
    if os.path.exists(_p):
        have |= set(pd.read_csv(_p).creator_id)
start_count = len(have)
todo = [c for c in channel_ids() if c not in have]
print(f"Topics {TOPICS}: {len(todo)} new channels to check "
      f"({start_count} creators already saved)")
for i in range(0, len(todo), 50):
    try:
        chunk = api("channels", part="snippet,statistics,contentDetails",
                    id=",".join(todo[i:i + 50]), maxResults=50)["items"]
        for ch in chunk:
            s = ch["statistics"]
            if s.get("hiddenSubscriberCount") or int(s.get("videoCount", 0)) < 40:
                continue
            try:
                rows = videos(ch["contentDetails"]["relatedPlaylists"]["uploads"])
            except RuntimeError as e:
                if "quota" in str(e).lower():
                    raise
                continue
            dates = [dt.date.fromisoformat(r["date"]) for r in rows]
            if len(rows) < 40 or (max(dates) - min(dates)).days < 365:
                continue
            save(rows, "posts")
            save([dict(creator_id=ch["id"], followers=int(s["subscriberCount"]),
                       name=ch["snippet"]["title"], handle=ch["snippet"].get("customUrl", ""),
                       collected=dt.date.today().isoformat())], "creators")
            have.add(ch["id"])
            print(f"{len(have)} creators saved ({len(have) - start_count} new)")
    except (RuntimeError, requests.RequestException) as e:
        print("Stopped:", e); break

new_count = len(have) - start_count
print(f"\nNew usable creators this run: {new_count}; total {len(have)} "
      f"(brief minimum 300).")
if new_count and os.path.exists("data/real/creators.csv"):
    # Merge data/real into data/, deduped; existing rows win.
    for name, keys in (("creators", ["creator_id"]),
                       ("posts", ["creator_id", "date", "caption"])):
        old = pd.read_csv(f"data/{name}.csv") if os.path.exists(f"data/{name}.csv") else pd.DataFrame()
        new = pd.read_csv(f"data/real/{name}.csv")
        merged = pd.concat([old, new], ignore_index=True).drop_duplicates(keys, keep="first")
        merged.to_csv(f"data/{name}.csv", index=False)
        print(f"data/{name}.csv: {len(old)} -> {len(merged)} rows")
    if os.path.exists("data/SYNTHETIC"):
        os.remove("data/SYNTHETIC")
    prov_path = "data/provenance.json"
    prov = json.load(open(prov_path)) if os.path.exists(prov_path) else []
    prov.append(dict(date=dt.date.today().isoformat(), topics=TOPICS,
                     queries=QUERIES, new_creators=new_count,
                     total_creators=len(have),
                     source="YouTube Data API v3 (official API, public metadata)",
                     licence="YouTube API Terms of Service; creator data used "
                             "only for this challenge"))
    json.dump(prov, open(prov_path, "w"), indent=1)
    print("Merged into data/. Next: python train_models.py && "
          "python validation.py  (tuning window only), then reboot the app.")
else:
    print("Nothing merged. Run again after your quota resets, or add "
          "more searches to TOPIC_QUERIES.")
