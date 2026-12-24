"""Collect public YouTube data into data/posts.csv and data/creators.csv.
Safe to run again: channels already saved are skipped."""
import os, sys, json, time, datetime as dt, requests, pandas as pd
import xml.etree.ElementTree as ET

QUERIES = ["sunscreen review", "skincare routine india", "skincare for beginners", "beauty tips hindi",
    "makeup tutorial india", "college skincare", "affordable beauty haul", "outdoor vlog india",
    "trekking vlog india", "travel skincare", "grooming tips men", "glowing skin routine",
    "beauty vlogger small channel", "daily routine vlog girl", "dermat skincare hindi", "camping vlog india"]
TARGET = 400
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
path = "data/real/creators.csv"
have = set(pd.read_csv(path).creator_id) if os.path.exists(path) else set()
todo = [c for c in channel_ids() if c not in have]
for i in range(0, len(todo), 50):
    if len(have) >= TARGET:
        break
    try:
        chunk = api("channels", part="statistics,contentDetails", id=",".join(todo[i:i + 50]), maxResults=50)["items"]
        for ch in chunk:
            s = ch["statistics"]
            if len(have) >= TARGET or s.get("hiddenSubscriberCount") or int(s.get("videoCount", 0)) < 40:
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
            print(f"{len(have)} creators saved")
    except (RuntimeError, requests.RequestException) as e:
        print("Stopped:", e); break

print(f"\nTotal usable creators: {len(have)} (you need at least 300).")
if len(have) >= 300:
    for name in ("posts", "creators"):
        pd.read_csv(f"data/real/{name}.csv").to_csv(f"data/{name}.csv", index=False)
    if os.path.exists("data/SYNTHETIC"):
        os.remove("data/SYNTHETIC")
    print("Real data is now in use.")
else:
    print("Run again after your quota resets, or add more searches to QUERIES.")
