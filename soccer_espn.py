"""ESPN results feed for the soccer system (site.api.espn.com, free, no key, unofficial).

    python soccer_espn.py ingest [--days 4] [--leagues eng.2,esp.2]   # finished games -> data/espn_*.csv
    python soccer_espn.py ingest --since 2026-07-15                    # backfill the season (match days only)
    python soccer_espn.py audit  [--days 21] [--per 5] [--leagues all] # which statistics ESPN has, per league

ingest writes (SOCCER_OUT, default data/), one row per game, appended and de-duplicated on event_id:
    espn_games.csv     event_id, league, kickoff, home, away, hg, ag, ht_hg, ht_ag + the team statistics
                       as h_<stat> / a_<stat> (shots, sot, corners, fouls, yellow, red, offsides, possession, saves ...)
                       (ESPN's summary carries no referee: `referee` stays empty; football-data has it for England)
    espn_stats_long.csv every statistic ESPN returned (event_id, side, name, value): nothing is thrown away
    espn_events.csv    goals and cards with period and minute (cards and goals by half)
    espn_lineups.csv   starters and substitutes
    espn_player_stats.csv every player statistic (event_id, player, name, value): goals, assists, shots, shots on
                       target, fouls committed ... (player cards come from espn_events.csv, which names the player)
audit writes results/espn_audit_<date>.md (+ one raw summary per league in results/espn_samples/) so the parser
can be checked against the real JSON.

ESPN refuses date ranges, so the scoreboard is asked one day at a time.
The feed is unofficial: one request every ~0.8 s, a browser-like user agent, a few hundred requests a day at most.
Nothing here needs a key or a secret.
"""
import argparse, datetime as dt, gzip, json, os, sys, time, urllib.error, urllib.request

import pandas as pd

BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
OUT = os.environ.get("SOCCER_OUT", "data")
RESULTS = os.environ.get("SOCCER_RESULTS", "results")
LEAGUES = os.environ.get("ESPN_LEAGUES", "eng.2,eng.3,eng.4,ger.2,ita.2,esp.2").split(",")
AUDIT_LEAGUES = ("eng.1,eng.2,eng.3,eng.4,eng.5,esp.1,esp.2,ger.1,ger.2,ita.1,ita.2,fra.1,fra.2,ned.1,ned.2,"
                 "sco.1,sco.2,bel.1,por.1,tur.1,gre.1,aut.1,den.1,swe.1,nor.1,usa.1,mex.1,mex.2,bra.1,bra.2,"
                 "arg.1,jpn.1,aus.1,ksa.1").split(",")
PAUSE = float(os.environ.get("ESPN_PAUSE", "0.8"))
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"

# ESPN statistic name -> our column (first name found wins)
STATS = {
    "shots": ("totalShots", "shots"), "sot": ("shotsOnTarget", "shotsOnGoal"), "blocked": ("blockedShots",),
    "corners": ("wonCorners", "cornerKicks", "corners"), "fouls": ("foulsCommitted", "fouls"),
    "yellow": ("yellowCards",), "red": ("redCards",), "offsides": ("offsides",),
    "possession": ("possessionPct", "possession"), "saves": ("saves",), "passes": ("totalPasses",),
    "tackles": ("totalTackles",), "clearances": ("totalClearance",),
}
CALLS = [0]


def get(url, fetch=None):
    """GET json; fetch is injectable for the selftest. Two retries, then None."""
    if fetch:
        return fetch(url)
    for i in range(3):
        time.sleep(PAUSE)
        CALLS[0] += 1
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                print(f"  ESPN {e.code}: {url.split('/soccer/')[-1]}")
                return None
            if e.code in (403, 429):
                print(f"  ESPN refused ({e.code}): stopping politely")
                raise SystemExit(0)
        except Exception as e:  # network blip
            print(f"  retry {i + 1}: {type(e).__name__} {url[-60:]}")
            time.sleep(3 * (i + 1))
    return None


def num(v):
    try:
        return float(str(v).replace("%", "").strip())
    except (TypeError, ValueError):
        return None


def finished(ev):
    st = (ev.get("status") or (ev.get("competitions") or [{}])[0].get("status") or {}).get("type") or {}
    return bool(st.get("completed")) or st.get("state") == "post"


def match_days(lg, d0, d1, fetch=None):
    """Days ESPN lists as match days for the league (leagues[0].calendar), d0..d1, newest first. Falls back to every
    day when the calendar is missing or unreadable."""
    js = get(f"{BASE}/{lg}/scoreboard", fetch) or {}
    cal = ((js.get("leagues") or [{}])[0]).get("calendar") or []
    days = set()
    for c in cal:
        v = c if isinstance(c, str) else (c.get("startDate") or c.get("value") or "") if isinstance(c, dict) else ""
        try:
            days.add(pd.Timestamp(v).date())
        except (ValueError, TypeError):
            pass
    days = sorted((d for d in days if d0 <= d <= d1), reverse=True)
    if not days:
        n = (d1 - d0).days
        days = [d1 - dt.timedelta(days=i) for i in range(n + 1)]
    return days


def scoreboard(lg, d0, d1, fetch=None, want=None, days=None):
    """Games of the days d1 back to d0, newest day first. ESPN refuses date ranges (400), so one request a day.
    want: stop once this many finished games are found (the audit)."""
    seen, out = set(), []
    for d in days or [d1 - dt.timedelta(days=i) for i in range((d1 - d0).days + 1)]:
        js = get(f"{BASE}/{lg}/scoreboard?dates={d:%Y%m%d}", fetch) or {}
        for e in js.get("events") or []:
            if str(e.get("id")) not in seen:
                seen.add(str(e.get("id"))); out.append(e)
        if want and sum(1 for e in out if finished(e)) >= want:
            break
    return out


def parse(js, lg, eid):
    """summary json -> (game row, long stats, events, lineups). Defensive: missing parts give empty values."""
    comp = ((js.get("header") or {}).get("competitions") or [{}])[0]
    side_of, name_of, score = {}, {}, {}
    for c in comp.get("competitors") or []:
        ha = c.get("homeAway")
        tid = str((c.get("team") or {}).get("id"))
        side_of[tid], name_of[ha], score[ha] = ha, (c.get("team") or {}).get("displayName"), num(c.get("score"))
    row = dict(event_id=str(eid), league=lg, kickoff=comp.get("date"), home=name_of.get("home"),
               away=name_of.get("away"), hg=score.get("home"), ag=score.get("away"),
               status=(((comp.get("status") or {}).get("type") or {}).get("name")))
    longs = []
    for t in (js.get("boxscore") or {}).get("teams") or []:
        ha = t.get("homeAway") or side_of.get(str((t.get("team") or {}).get("id")))
        if ha not in ("home", "away"):
            continue
        got = {s.get("name"): s.get("displayValue") for s in t.get("statistics") or [] if s.get("name")}
        for n, v in got.items():
            longs.append(dict(event_id=str(eid), side=ha, name=n, value=v))
        for col, names in STATS.items():
            row[f"{ha[0]}_{col}"] = next((num(got[n]) for n in names if n in got), None)
    # ESPN sends zeros where it has no data (seen: aut.1, eng.5): a game with no shots, corners or fouls on either
    # side has no statistics; shots on target below the goals scored (sco.2: 0 and 0 in a 1-2) is not real either
    if all(not row.get(f"{h}_{c}") for h in "ha" for c in ("shots", "sot", "corners", "fouls")):
        for h in "ha":
            for c in STATS:
                if c not in ("yellow", "red"):
                    row[f"{h}_{c}"] = None
    for h, goals in (("h", row.get("hg")), ("a", row.get("ag"))):
        if row.get(f"{h}_sot") is not None and goals is not None and row[f"{h}_sot"] < goals:
            row[f"{h}_sot"] = None
    evs, ht = [], {"home": 0, "away": 0}
    for k in js.get("keyEvents") or []:
        typ = ((k.get("type") or {}).get("text") or "").lower()
        kind = ("goal" if (k.get("scoringPlay") or typ.startswith("goal") or "penalty - scored" in typ)
                else "red" if "red card" in typ else "yellow" if "yellow card" in typ else None)
        if not kind:
            continue
        per = (k.get("period") or {}).get("number")
        ha = side_of.get(str((k.get("team") or {}).get("id")))
        if kind == "goal" and "own goal" in typ:
            pass  # ESPN credits the team that benefits; kept as is
        who = next(((x.get("athlete") or {}).get("displayName") for x in k.get("participants") or [] if x.get("athlete")), None)
        evs.append(dict(event_id=str(eid), kind=kind, side=ha, period=per, player=who,
                        minute=(k.get("clock") or {}).get("displayValue"), text=(k.get("type") or {}).get("text")))
        if kind == "goal" and per == 1 and ha in ht:
            ht[ha] += 1
    if evs:
        row["ht_hg"], row["ht_ag"] = ht["home"], ht["away"]
        for ha in ("home", "away"):
            for c in ("yellow", "red"):
                row[f"{ha[0]}_{c}_h1"] = sum(1 for e in evs if e["side"] == ha and e["kind"] == c and e["period"] == 1)
    offs = (js.get("gameInfo") or {}).get("officials") or []
    ref = next((o.get("displayName") or o.get("fullName") for o in offs
                if "referee" in str((o.get("position") or {}).get("name") or o.get("position", "")).lower()
                and "assistant" not in str((o.get("position") or {}).get("name") or "").lower()), None)
    row["referee"] = ref or (offs[0].get("displayName") if offs else None)
    lineups, pstats = [], []
    for r in js.get("rosters") or []:
        ha = r.get("homeAway") or side_of.get(str((r.get("team") or {}).get("id")))
        for p in r.get("roster") or []:
            name, pid = (p.get("athlete") or {}).get("displayName"), (p.get("athlete") or {}).get("id")
            lineups.append(dict(event_id=str(eid), side=ha, player=name, player_id=pid, starter=bool(p.get("starter")),
                                pos=(p.get("position") or {}).get("abbreviation"),
                                sub_in=bool(p.get("subbedIn")), sub_out=bool(p.get("subbedOut"))))
            for st in p.get("stats") or []:              # player statistics: goals, assists, shots, SOG, fouls ...
                n = st.get("name") or st.get("abbreviation")
                if n:
                    v = st.get("value") if st.get("value") is not None else num(st.get("displayValue"))
                    pstats.append(dict(event_id=str(eid), side=ha, player_id=pid, player=name, name=n, value=v))
    return row, longs, evs, lineups, pstats


def append(name, rows, key="event_id"):
    if not rows:
        return 0
    path = os.path.join(OUT, name)
    new = pd.DataFrame(rows)
    if os.path.exists(path):
        old = pd.read_csv(path, dtype={key: str})
        old = old[~old[key].isin(set(new[key]))]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    return len(rows)


def ingest(days=4, leagues=LEAGUES, fetch=None, today=None, since=None):
    """since: backfill from that date (match days from ESPN's calendar only); else the last `days` days."""
    os.makedirs(OUT, exist_ok=True)
    today = today or dt.datetime.now(dt.timezone.utc).date()
    have = set()
    p = os.path.join(OUT, "espn_games.csv")
    if os.path.exists(p):
        g = pd.read_csv(p, dtype={"event_id": str})
        have = set(g[g.h_shots.notna() | g.h_corners.notna()].event_id) if "h_shots" in g else set()
    G, L, E, U, PS = [], [], [], [], []
    for lg in leagues:
        d0 = since or today - dt.timedelta(days=days)
        evs = scoreboard(lg, d0, today, fetch, days=match_days(lg, d0, today, fetch) if since else None)
        done = [e for e in evs if finished(e) and str(e.get("id")) not in have]
        for e in done:
            js = get(f"{BASE}/{lg}/summary?event={e['id']}", fetch)
            if not js:
                continue
            r, lo, ev, lu, ps = parse(js, lg, e["id"])
            G.append(r); L += lo; E += ev; U += lu; PS += ps
        print(f"  {lg}: {len(evs)} games listed, {len(done)} new finished, "
              f"{sum(1 for r in G if r['league'] == lg and r.get('h_corners') is not None)} with corners")
    for name, rows in (("espn_games.csv", G), ("espn_stats_long.csv", L), ("espn_events.csv", E), ("espn_lineups.csv", U),
                       ("espn_player_stats.csv", PS)):
        if name != "espn_games.csv" and rows:            # re-fetched games replace all their old rows
            ids = {r["event_id"] for r in rows}
            pth = os.path.join(OUT, name)
            if os.path.exists(pth):
                old = pd.read_csv(pth, dtype={"event_id": str})
                pd.concat([old[~old.event_id.isin(ids)], pd.DataFrame(rows)]).to_csv(pth, index=False)
                continue
            pd.DataFrame(rows).to_csv(pth, index=False)
        elif rows:
            append(name, rows)
    print(f"ESPN: {len(G)} games written, {CALLS[0]} requests")
    return G


def audit(days=14, per=5, leagues=AUDIT_LEAGUES, fetch=None, today=None):
    today = today or dt.datetime.now(dt.timezone.utc).date()
    os.makedirs(os.path.join(RESULTS, "espn_samples"), exist_ok=True)
    out = []
    for lg in leagues:
        evs = [e for e in scoreboard(lg, today - dt.timedelta(days=days), today - dt.timedelta(days=1), fetch, want=per)
               if finished(e)][:per]
        rows = []
        for i, e in enumerate(evs):
            js = get(f"{BASE}/{lg}/summary?event={e['id']}", fetch)
            if not js:
                continue
            if i == 0 and not fetch:
                with gzip.open(os.path.join(RESULTS, "espn_samples", f"{lg}.json.gz"), "wt") as f:
                    json.dump(js, f)
            rows.append(parse(js, lg, e["id"]))
        n = len(rows)
        has = lambda col: sum(1 for r, *_ in rows if r.get(col) is not None)
        out.append(dict(league=lg, finished=n,
                        **{c: f"{has('h_' + c)}/{n}" for c in ("shots", "sot", "corners", "fouls", "yellow", "red")},
                        card_minutes=f"{sum(1 for r, lo, ev, lu, ps in rows if any(x['kind'] != 'goal' for x in ev))}/{n}",
                        lineups=f"{sum(1 for r, lo, ev, lu, ps in rows if lu)}/{n}",
                        player_stats=f"{sum(1 for r, lo, ev, lu, ps in rows if ps)}/{n}",
                        player_stat_names=" ".join(sorted({x['name'] for r, lo, ev, lu, ps in rows for x in ps}))[:200],
                        referee=f"{sum(1 for r, *_ in rows if r.get('referee'))}/{n}",
                        stat_names=len({x['name'] for r, lo, ev, lu, ps in rows for x in lo})))
        print(f"  {lg}: {out[-1]}")
    T = pd.DataFrame(out)
    path = os.path.join(RESULTS, f"espn_audit_{today}.md")
    with open(path, "w") as f:
        f.write(f"# ESPN coverage audit {today} (last {days} days, up to {per} finished games a league)\n\n")
        f.write(T.to_markdown(index=False) if len(T) else "no data")
        f.write(f"\n\n{CALLS[0]} requests. full = n/n in a column. card_minutes = games with at least one card event"
                " (needed for cards by half).\n")
    print(f"audit written: {path}")
    return T


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ingest"); a.add_argument("--days", type=int, default=4); a.add_argument("--leagues", default="")
    a.add_argument("--since", default="", help="backfill from this date, e.g. 2026-07-15")
    b = sub.add_parser("audit"); b.add_argument("--days", type=int, default=14); b.add_argument("--per", type=int, default=5)
    b.add_argument("--leagues", default="all")
    x = ap.parse_args()
    if x.cmd == "ingest":
        lgs = x.leagues.split(",") if x.leagues else LEAGUES
        if x.since:                                   # one league at a time: a timeout keeps the leagues already done
            for lg in lgs:
                ingest(x.days, [lg], since=dt.date.fromisoformat(x.since))
        else:
            ingest(x.days, lgs)
    else:
        audit(x.days, x.per, AUDIT_LEAGUES if x.leagues == "all" else x.leagues.split(","))


if __name__ == "__main__":
    main()
