# EN VTuber collaboration crawler with 90K follower threshold and deduplication

import os, re, csv, asyncio, time
from datetime import datetime, timedelta, timezone
from collections import Counter, deque, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Set, Any

from dotenv import load_dotenv
from twitchAPI.twitch import Twitch
from twitchAPI.helper import first

# ------------------------ CONFIG ------------------------

SEED_LOGINS = [
    "ironmouse","vedal987","zentreya","shylily","ksonsouchou","bao","filian"
]

MAX_DEPTH = 3
MAX_VIDEOS_PER_CHANNEL = 200
PER_USER_DELAY_S = 0.8
DAYS_BACK = 365

# Follower threshold to exclude small / bot accounts
MIN_FOLLOWER_THRESHOLD = 90000

PROMOTE_MIN_DISTINCT_SOURCES = 1
PROMOTE_MIN_TOTAL_MENTIONS  = 2
MAX_NEW_CHANNELS = 300
CUTOFF = datetime.now(timezone.utc) - timedelta(days=DAYS_BACK)

VIDEO_TYPES = {"archive","highlight"}
LANG_FILTER = {"en","en-us","en-gb"}  # empty set to disable
COLLAB_CUE = re.compile(r"\b(collab(oration)?s?|with|w/|feat\.?|featuring)\b", re.I)
MENTION = re.compile(r"@([A-Za-z0-9_]+)")
EXCLUDE_PHRASES = ("with chat", "w/ chat", "with viewers", "viewer games", "community night")

ALIAS = {
    "ironmouse":"ironmouse",
    "vedal":"vedal987", "vedal987":"vedal987",
    "zentreya":"zentreya",
    "shylily":"shylily",
    "kson":"ksonsouchou", "ksononair":"ksonsouchou", "ksonsouchou":"ksonsouchou",
    "bao":"bao",
    "filian":"filian",
    "cdawg":"cdawgva", "cdawgva":"cdawgva",
    "aethel":"lordaethelstan","lord aethelstan":"lordaethelstan","lordaethelstan":"lordaethelstan",
    "nyanners":"nyanners","nyan":"nyanners",
    "cottontail":"cottontailva","cottontailva":"cottontailva",
    "nihmune":"nihmune",
    "ludwig":"ludwig"
}

OUT_DIR = Path("data")
OUT_DIR.mkdir(exist_ok=True, parents=True)
RAW_EVENTS_PATH = OUT_DIR / "raw_events.csv"
NODES_PATH = OUT_DIR / "nodes.csv"
EDGES_PATH = OUT_DIR / "edges.csv"

MAX_TOTAL_NODES = 600
MAX_TOTAL_EDGES = 80000
MAX_NEW_PER_DEPTH = 120

# ------------------------ HELPERS ------------------------

def norm_login(s: str) -> str:
    return (s or "").strip().lower()

def get_attr(o: Any, name: str, default=None):
    if hasattr(o, name):
        return getattr(o, name)
    if isinstance(o, dict):
        return o.get(name, default)
    return default

def to_lower_str(x: Any) -> str:
    if x is None: return ""
    if isinstance(x, str): return x.strip().lower()
    try:
        from enum import Enum
        if isinstance(x, Enum):
            val = getattr(x, "value", None)
            if isinstance(val, str): return val.strip().lower()
            nm = getattr(x, "name", None)
            if isinstance(nm, str): return nm.strip().lower()
    except Exception:
        pass
    return str(x).strip().lower()

ALIAS_KEYS = sorted(ALIAS.keys(), key=len, reverse=True)
NAME_RE = re.compile(r"\b(" + "|".join(map(re.escape, ALIAS_KEYS)) + r")\b", re.I) if ALIAS_KEYS else None

async def iter_all_videos(tw: Twitch, user_id: str, first: int = 100, limit: int = MAX_VIDEOS_PER_CHANNEL):
    fetched = 0
    async for v in tw.get_videos(user_id=user_id, first=first):
        raw = get_attr(v, "published_at", "")
        if raw:
            try:
                dt = datetime.fromisoformat(str(raw).replace("Z","+00:00"))
                if dt < CUTOFF:
                    return
            except Exception:
                pass
        yield v
        fetched += 1
        if fetched >= limit:
            return

async def get_total_followers(tw: Twitch, broadcaster_id: str) -> int | None:
    """
    Returns the total follower count for a channel using the public
    Get Channel Followers endpoint. With app auth, this exposes 'total'
    but not the follower list. Returns None if unavailable.
    NOTE: In this twitchAPI version, get_channel_followers(...) returns a coroutine
    that resolves to an async iterator. We must await it once, then await first(...).
    """
    try:
        gen = await tw.get_channel_followers(broadcaster_id=broadcaster_id)  # await to get the async iterator
        page = await first(gen)  # await first item from the iterator
        if page is None:
            return None
        total = getattr(page, "total", None)
        if total is None and isinstance(page, dict):
            total = page.get("total")
        return total
    except Exception as e:
        print(f"   ⚠️  get_total_followers error for {broadcaster_id}: {e}")
        return None

# ------------------------ MAIN ------------------------

async def main():
    start_ts = time.time()
    print(f"🚀 Crawl started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  "
          f"(DAYS_BACK={DAYS_BACK}, MIN_FOLLOWERS={MIN_FOLLOWER_THRESHOLD}, MAX_DEPTH={MAX_DEPTH})")

    load_dotenv("secrets.env")
    CLIENT_ID = os.getenv("CLIENT_ID")
    CLIENT_SECRET = os.getenv("CLIENT_SECRET")
    if not CLIENT_ID or not CLIENT_SECRET:
        raise SystemExit("Missing CLIENT_ID / CLIENT_SECRET in secrets.env")

    twitch = await Twitch(CLIENT_ID, CLIENT_SECRET)
    await twitch.authenticate_app([])

    seed_logins = [norm_login(s) for s in SEED_LOGINS]
    seen: Set[str] = set()
    node_depth: Dict[str,int] = {}
    login_to_id: Dict[str,str] = {}
    id_to_login: Dict[str,str] = {}

    edge_weights: Counter = Counter()
    raw_rows: List[Tuple[str,str,str,str,str]] = []
    total_mentions: Counter = Counter()
    distinct_sources: Dict[str, Set[str]] = defaultdict(set)
    seen_event = set()
    seen_edge_per_video = set()

    def save_outputs():
        with NODES_PATH.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["login", "depth"])
            for login, d in sorted(node_depth.items(), key=lambda x: (x[1], x[0])):
                w.writerow([login, d])
        with EDGES_PATH.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["source_login", "target_login", "weight"])
            for (a, b), wt in sorted(edge_weights.items()):
                w.writerow([a, b, wt])
        with RAW_EVENTS_PATH.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["login","video_id","title","matched_user","cue"])
            w.writerows(raw_rows)

    async def get_user_if_valid(login: str):
        """Resolve a user and ensure they meet the follower threshold."""
        try:
            async for u in twitch.get_users(logins=[login]):
                l = norm_login(get_attr(u, "login", ""))
                uid = get_attr(u, "id", "")
                if not uid:
                    continue
                total = await get_total_followers(twitch, uid)
                if total is None:
                    print(f"   ⚠️  Skipping {l} (followers=unknown)")
                    return None, None
                if total >= MIN_FOLLOWER_THRESHOLD:
                    print(f"   ✅ {l} passes follower threshold ({total:,})")
                    return l, uid
                else:
                    print(f"   ⚠️  Skipping {l} (followers={total:,} < {MIN_FOLLOWER_THRESHOLD:,})")
        except Exception as e:
            print(f"   ⚠️  Error resolving {login}: {e}")
        return None, None

    # Resolve seed users and filter by threshold
    print(f"Resolving & filtering {len(seed_logins)} seeds (min followers {MIN_FOLLOWER_THRESHOLD:,})...")
    for seed in seed_logins:
        l, uid = await get_user_if_valid(seed)
        if l and uid:
            node_depth[l] = 0
            login_to_id[l] = uid
            id_to_login[uid] = l
        else:
            print(f"⚠️  Seed {seed} skipped (below threshold or not found)")

    # Build frontier only from accepted seeds
    frontier = deque([(login, 0) for login in sorted(node_depth.keys())])

    try:
        depth_added = 0
        while frontier:
            login, depth = frontier.popleft()
            if login in seen or login not in node_depth:
                continue
            seen.add(login)
            if depth > MAX_DEPTH or len(node_depth) >= MAX_TOTAL_NODES:
                continue

            uid = login_to_id.get(login)
            if not uid:
                l, uid = await get_user_if_valid(login)
                if not uid:
                    continue
                login_to_id[l] = uid
                id_to_login[uid] = l

            print(f"• Scanning {login:<16} (depth {depth}) | nodes={len(node_depth):>3} edges={len(edge_weights):>4}")

            try:
                async with asyncio.timeout(120):
                    async for v in iter_all_videos(twitch, uid):
                        v_type = to_lower_str(get_attr(v, "type", ""))
                        if VIDEO_TYPES and v_type not in VIDEO_TYPES:
                            continue
                        lang = to_lower_str(get_attr(v, "language", ""))
                        if lang and LANG_FILTER and lang not in LANG_FILTER:
                            continue

                        title = (get_attr(v, "title", "") or "").strip()
                        desc  = (get_attr(v, "description", "") or "").strip()
                        text  = f"{title} {desc}"
                        if any(p in text.lower() for p in EXCLUDE_PHRASES):
                            continue

                        vid_id = get_attr(v, "id", "")
                        if not (COLLAB_CUE.search(text) or MENTION.search(text) or (NAME_RE and NAME_RE.search(text))):
                            continue

                        mentions = {norm_login(m) for m in MENTION.findall(text)}
                        if NAME_RE:
                            for m in NAME_RE.findall(text):
                                canonical = ALIAS.get(norm_login(m))
                                if canonical:
                                    mentions.add(canonical)

                        mentions.discard(login)
                        if not mentions:
                            continue

                        for m in mentions:
                            total_mentions[m] += 1
                            distinct_sources[m].add(login)

                        for m in mentions:
                            if m in node_depth:
                                pair = tuple(sorted([login, m]))
                                ev_key = (login, vid_id, m)
                                edge_key = (pair, vid_id)
                                if ev_key not in seen_event:
                                    raw_rows.append((login, vid_id, title, m, "mention/alias"))
                                    seen_event.add(ev_key)
                                if edge_key not in seen_edge_per_video:
                                    edge_weights[pair] += 1
                                    seen_edge_per_video.add(edge_key)
            except asyncio.TimeoutError:
                print(f"  ⏱️ Timeout for {login}")

            # Promote next-level candidates (who also pass the 90K filter)
            if depth < MAX_DEPTH and depth_added < MAX_NEW_PER_DEPTH:
                candidates = []
                for cand, tot in total_mentions.items():
                    if cand in node_depth:
                        continue
                    ds = len(distinct_sources.get(cand, set()))
                    if ds >= PROMOTE_MIN_DISTINCT_SOURCES or tot >= PROMOTE_MIN_TOTAL_MENTIONS:
                        candidates.append((cand, ds, tot))
                candidates.sort(key=lambda x: (-x[1], -x[2], x[0]))

                for cand, ds, tot in candidates:
                    if (depth_added >= MAX_NEW_PER_DEPTH or len(node_depth) >= MAX_TOTAL_NODES or
                        len(node_depth) >= MAX_NEW_CHANNELS + len(SEED_LOGINS)):
                        break
                    l, uid = await get_user_if_valid(cand)
                    if l and uid:
                        node_depth[l] = depth + 1
                        login_to_id[l] = uid
                        id_to_login[uid] = l
                        frontier.append((l, depth + 1))
                        depth_added += 1

            if PER_USER_DELAY_S > 0:
                try:
                    await asyncio.sleep(PER_USER_DELAY_S)
                except asyncio.CancelledError:
                    save_outputs()
                    raise

            if frontier and frontier[0][1] != depth:
                print(f"-- Depth {depth} complete. nodes={len(node_depth)} edges={len(edge_weights)} events={len(raw_rows)} --")
                depth_added = 0

        save_outputs()

    except (KeyboardInterrupt, asyncio.CancelledError):
        print("\n🛑 Interrupted — saving partial results...")
        save_outputs()
        raise
    finally:
        try:
            await twitch.close()
        except Exception:
            pass
        elapsed = time.time() - start_ts
        mins, secs = divmod(int(elapsed), 60)
        print(f"⏱️ Elapsed time: {mins}m {secs}s")

    print("✅ Crawl complete.")
    print(f" Nodes: {len(node_depth)}")
    print(f" Edges: {len(edge_weights)}")
    print(f" Wrote: {NODES_PATH}\n       {EDGES_PATH}\n       {RAW_EVENTS_PATH}")

if __name__ == "__main__":
    asyncio.run(main())
