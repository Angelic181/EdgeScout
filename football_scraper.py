"""Fast keyless Python Football Scraper for EdgeScout v2.

Zero API keys, zero Selenium, zero datacenter-blocked endpoints:
1. Open-Matchday GitHub CSVs (oladeeayo/open-matchday): 36 global leagues fetched concurrently —
   2026/27 results, home/away goals, xG, shots, corners, yellow cards, form, fixtures & odds,
   PLUS fast in-memory Club Elo computed chronologically across all 36 leagues.
2. 365Scores Hidden Web JSON (sportId=1): Worldwide daily pre-match fixtures + live bookmaker odds.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any

import httpx

OPEN_MATCHDAY_BASE = "https://raw.githubusercontent.com/oladeeayo/open-matchday/master/data"

OPEN_MATCHDAY_LEAGUES: list[tuple[str, str]] = [
    ("ENG_1_premier-league", "Premier League"),
    ("ESP_1_la-liga", "La Liga"),
    ("GER_1_bundesliga", "Bundesliga"),
    ("ITA_1_serie-a", "Serie A"),
    ("FRA_1_ligue-1", "Ligue 1"),
    ("UEFA_1_champions-league", "UEFA Champions League"),
    ("UEFA_1_europa-league", "UEFA Europa League"),
    ("UEFA_1_conference-league", "UEFA Conference League"),
    ("ENG_2_championship", "Championship"),
    ("ENG_3_league-one", "League One"),
    ("ENG_4_league-two", "League Two"),
    ("ESP_2_la-liga-2", "La Liga 2"),
    ("GER_2_2-bundesliga", "2. Bundesliga"),
    ("ITA_2_serie-b", "Serie B"),
    ("FRA_2_ligue-2", "Ligue 2"),
    ("NED_1_eredivisie", "Eredivisie"),
    ("POR_1_primeira-liga", "Primeira Liga"),
    ("BEL_1_pro-league", "Belgian Pro League"),
    ("TUR_1_super-lig", "Super Lig"),
    ("SCO_1_premiership", "Scottish Premiership"),
    ("AUT_1_bundesliga", "Austrian Bundesliga"),
    ("SUI_1_super-league", "Swiss Super League"),
    ("DEN_1_superliga", "Danish Superliga"),
    ("NOR_1_eliteserien", "Eliteserien"),
    ("SWE_1_allsvenskan", "Allsvenskan"),
    ("POL_1_ekstraklasa", "Ekstraklasa"),
    ("GRE_1_super-league", "Super League Greece"),
    ("CZE_1_first-league", "Czech First League"),
    ("CRO_1_hnl", "HNL Croatia"),
    ("AUS_1_a-league", "A-League"),
    ("BRA_1_serie-a", "Brasileirao Serie A"),
    ("ARG_1_liga-profesional", "Liga Profesional"),
    ("USA_1_mls", "MLS"),
    ("MEX_1_liga-mx", "Liga MX"),
    ("SAU_1_pro-league", "Saudi Pro League"),
    ("JPN_1_j1-league", "J1 League"),
]

TEAM_ALIASES: dict[str, str] = {
    "mancity": "manchestercity",
    "manunited": "manchesterunited",
    "manutd": "manchesterunited",
    "spurs": "tottenhamhotspur",
    "tottenham": "tottenhamhotspur",
    "wolves": "wolverhamptonwanderers",
    "wolverhampton": "wolverhamptonwanderers",
    "nottmforest": "nottinghamforest",
    "nottforest": "nottinghamforest",
    "newcastle": "newcastleunited",
    "westham": "westhamunited",
    "brighton": "brightonandhovealbion",
    "crystalpalace": "crystalpalace",
    "psg": "parissaintgermain",
    "parissg": "parissaintgermain",
    "bayern": "bayernmunich",
    "bayernmunchen": "bayernmunich",
    "dortmund": "borussiadortmund",
    "leverkusen": "bayerleverkusen",
    "bayer04leverkusen": "bayerleverkusen",
    "rbleipzig": "leipzig",
    "inter": "intermilan",
    "internazionale": "intermilan",
    "milan": "acmilan",
    "atletico": "atleticomadrid",
    "atleticodemadrid": "atleticomadrid",
    "athbilbao": "athleticbilbao",
    "athleticclub": "athleticbilbao",
    "realsociedad": "realsociedad",
    "betis": "realbetis",
    "barca": "barcelona",
    "sportingcp": "sportinglisbon",
    "sporting": "sportinglisbon",
    "fenerbahce": "fenerbahce",
    "galatasaray": "galatasaray",
}


def canon_team(name: str) -> str:
    """Normalize football club names across providers for high-precision joining."""
    raw = name.lower().strip()
    raw = re.sub(r"\b(fc|cf|sc|ac|afc|bc|sk|fk|sv|tsv|vfb|vfl|ssc|ud|cd|rcd|sd|us|as|ss|ogc|rc|olympique|de|del|la|el)\b", " ", raw)
    raw = re.sub(r"[^a-z0-9]+", "", raw)
    return TEAM_ALIASES.get(raw, raw)


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _pick_col(row: dict[str, str], candidates: tuple[str, ...]) -> str | None:
    for col in candidates:
        if col in row and row[col] not in (None, ""):
            return row[col]
    return None


def parse_open_matchday_results(csv_text: str) -> dict[str, dict[str, Any]]:
    """Build per-team season stats (goals, xG, shots, corners, cards, form) + in-memory Club Elo."""
    acc: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "gp": 0, "wins": 0, "draws": 0, "losses": 0,
            "gf": 0.0, "ga": 0.0,
            "xg_f": 0.0, "xg_a": 0.0, "xg_n": 0,
            "corners_f": 0.0, "corners_a": 0.0, "corners_n": 0,
            "shots_f": 0.0, "shots_a": 0.0, "shots_n": 0,
            "cards_f": 0.0, "cards_n": 0,
            "elo": 1500.0,
            "results": [],
        }
    )

    reader = csv.DictReader(io.StringIO(csv_text))
    for row in reader:
        home = (_pick_col(row, ("home", "HomeTeam", "home_team")) or "").strip()
        away = (_pick_col(row, ("away", "AwayTeam", "away_team")) or "").strip()
        hg = _to_float(_pick_col(row, ("ft_home", "FTHG", "home_goals")))
        ag = _to_float(_pick_col(row, ("ft_away", "FTAG", "away_goals")))
        if not home or not away or hg is None or ag is None:
            continue

        hk, ak = canon_team(home), canon_team(away)
        hs, a_s = acc[hk], acc[ak]
        hs["gp"] += 1
        a_s["gp"] += 1
        hs["gf"] += hg
        hs["ga"] += ag
        a_s["gf"] += ag
        a_s["ga"] += hg

        # In-memory Club Elo update (+65 home advantage, K=24 with margin-of-victory multiplier)
        exp_h = 1.0 / (1.0 + 10.0 ** ((a_s["elo"] - (hs["elo"] + 65.0)) / 400.0))
        if hg > ag:
            actual_h = 1.0
            hs["wins"] += 1
            a_s["losses"] += 1
            hs["results"].append("W")
            a_s["results"].append("L")
        elif hg < ag:
            actual_h = 0.0
            a_s["wins"] += 1
            hs["losses"] += 1
            hs["results"].append("L")
            a_s["results"].append("W")
        else:
            actual_h = 0.5
            hs["draws"] += 1
            a_s["draws"] += 1
            hs["results"].append("D")
            a_s["results"].append("D")

        gd = abs(hg - ag)
        mov = 1.0 if gd <= 1 else (1.5 if gd == 2 else (1.75 + (gd - 3) / 8.0))
        delta = 24.0 * mov * (actual_h - exp_h)
        hs["elo"] += delta
        a_s["elo"] -= delta

        h_xg = _to_float(_pick_col(row, ("home_xg", "xG_home", "xg_home")))
        a_xg = _to_float(_pick_col(row, ("away_xg", "xG_away", "xg_away")))
        if h_xg is not None and a_xg is not None:
            hs["xg_f"] += h_xg
            hs["xg_a"] += a_xg
            hs["xg_n"] += 1
            a_s["xg_f"] += a_xg
            a_s["xg_a"] += h_xg
            a_s["xg_n"] += 1

        h_cor = _to_float(_pick_col(row, ("home_corners", "HC", "corners_home")))
        a_cor = _to_float(_pick_col(row, ("away_corners", "AC", "corners_away")))
        if h_cor is not None and a_cor is not None:
            hs["corners_f"] += h_cor
            hs["corners_a"] += a_cor
            hs["corners_n"] += 1
            a_s["corners_f"] += a_cor
            a_s["corners_a"] += h_cor
            a_s["corners_n"] += 1

        h_sh = _to_float(_pick_col(row, ("home_shots", "HS", "shots_home")))
        a_sh = _to_float(_pick_col(row, ("away_shots", "AS", "shots_away")))
        if h_sh is not None and a_sh is not None:
            hs["shots_f"] += h_sh
            hs["shots_a"] += a_sh
            hs["shots_n"] += 1
            a_s["shots_f"] += a_sh
            a_s["shots_a"] += h_sh
            a_s["shots_n"] += 1

        h_yc = _to_float(_pick_col(row, ("home_yellow", "HY", "home_yellow_cards")))
        a_yc = _to_float(_pick_col(row, ("away_yellow", "AY", "away_yellow_cards")))
        if h_yc is not None and a_yc is not None:
            hs["cards_f"] += h_yc
            hs["cards_n"] += 1
            a_s["cards_f"] += a_yc
            a_s["cards_n"] += 1

    profiles: dict[str, dict[str, Any]] = {}
    for tk, s in acc.items():
        gp = s["gp"]
        if gp <= 0:
            continue
        prof: dict[str, Any] = {
            "games_played": gp,
            "win_pct": round((s["wins"] + 0.5 * s["draws"]) / gp, 4),
            "gf_pg": round(s["gf"] / gp, 3),
            "ga_pg": round(s["ga"] / gp, 3),
            "club_elo": round(s["elo"], 1),
            "form": "".join(s["results"][-5:]),
        }
        if s["xg_n"] >= 3:
            prof["xg_for"] = round(s["xg_f"] / s["xg_n"], 3)
            prof["xg_against"] = round(s["xg_a"] / s["xg_n"], 3)
        if s["corners_n"] >= 3:
            prof["corners_for"] = round(s["corners_f"] / s["corners_n"], 2)
            prof["corners_against"] = round(s["corners_a"] / s["corners_n"], 2)
        if s["shots_n"] >= 3:
            prof["shots_for"] = round(s["shots_f"] / s["shots_n"], 2)
            prof["shots_against"] = round(s["shots_a"] / s["shots_n"], 2)
        if s["cards_n"] >= 3:
            prof["cards_for"] = round(s["cards_f"] / s["cards_n"], 2)
        profiles[tk] = prof
    return profiles


def parse_open_matchday_fixtures_odds(csv_text: str, date_str: str, league_name: str) -> list[dict[str, Any]]:
    """Extract fixtures scheduled for date_str plus any embedded pre-match odds from open-matchday CSV."""
    out: list[dict[str, Any]] = []
    reader = csv.DictReader(io.StringIO(csv_text))
    for row in reader:
        raw_date = (_pick_col(row, ("date", "Date", "match_date")) or "").strip()
        if not raw_date.startswith(date_str):
            continue
        home = (_pick_col(row, ("home", "HomeTeam", "home_team")) or "").strip()
        away = (_pick_col(row, ("away", "AwayTeam", "away_team")) or "").strip()
        if not home or not away:
            continue
        time_str = (_pick_col(row, ("time", "Time", "kickoff")) or "15:00").strip()
        kickoff = f"{date_str}T{time_str}:00Z" if len(time_str) == 5 else f"{date_str}T00:00:00Z"

        odds_h = _to_float(_pick_col(row, ("odds_home", "home_odds", "odd_1", "1", "B365H", "PSH", "best_home")))
        odds_d = _to_float(_pick_col(row, ("odds_draw", "draw_odds", "odd_x", "X", "B365D", "PSD", "best_draw")))
        odds_a = _to_float(_pick_col(row, ("odds_away", "away_odds", "odd_2", "2", "B365A", "PSA", "best_away")))
        odds_o25 = _to_float(_pick_col(row, ("odds_over25", "over_2_5", "o25", "B365>2.5")))
        odds_u25 = _to_float(_pick_col(row, ("odds_under25", "under_2_5", "u25", "B365<2.5")))
        odds_btts_y = _to_float(_pick_col(row, ("odds_btts_yes", "btts_yes", "gg")))
        odds_btts_n = _to_float(_pick_col(row, ("odds_btts_no", "btts_no", "ng")))

        out.append({
            "league": league_name,
            "home_team": home,
            "away_team": away,
            "kickoff_utc": kickoff,
            "odds_1x2": (odds_h, odds_d, odds_a) if (odds_h and odds_d and odds_a) else None,
            "odds_ou25": (odds_o25, odds_u25) if (odds_o25 and odds_u25) else None,
            "odds_btts": (odds_btts_y, odds_btts_n) if (odds_btts_y and odds_btts_n) else None,
            "source": "open_matchday",
        })
    return out


def _fetch_single_league(folder: str, league_name: str, date_str: str, user_agent: str) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], bool]:
    headers = {"User-Agent": user_agent, "Accept": "text/csv,text/plain,*/*"}
    profs: dict[str, dict[str, Any]] = {}
    fxs: list[dict[str, Any]] = []
    loaded = False

    with httpx.Client(headers=headers, follow_redirects=True, timeout=8.0) as c:
        try:
            r_res = c.get(f"{OPEN_MATCHDAY_BASE}/{folder}/results_2627.csv")
            if r_res.status_code == 200 and len(r_res.text) > 100:
                profs = parse_open_matchday_results(r_res.text)
                loaded = True
        except Exception:
            pass

        for fname in ("odds_fixtures_2627.csv", "fixtures_2627.csv"):
            try:
                r_fix = c.get(f"{OPEN_MATCHDAY_BASE}/{folder}/{fname}")
                if r_fix.status_code == 200 and len(r_fix.text) > 40:
                    fxs = parse_open_matchday_fixtures_odds(r_fix.text, date_str, league_name)
                    break
            except Exception:
                continue
    return profs, fxs, loaded


def scrape_open_matchday(client: httpx.Client, date_str: str) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], int]:
    """Concurrently scrape 36 global leagues from oladeeayo/open-matchday (~3-5s total)."""
    team_profiles: dict[str, dict[str, Any]] = {}
    fixtures: list[dict[str, Any]] = []
    leagues_loaded = 0
    ua = str(client.headers.get("User-Agent", "Mozilla/5.0"))

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [
            pool.submit(_fetch_single_league, folder, league_name, date_str, ua)
            for folder, league_name in OPEN_MATCHDAY_LEAGUES
        ]
        for fut in as_completed(futs):
            try:
                profs, fxs, loaded = fut.result()
                if loaded:
                    leagues_loaded += 1
                    team_profiles.update(profs)
                if fxs:
                    fixtures.extend(fxs)
            except Exception:
                continue

    return team_profiles, fixtures, leagues_loaded


def scrape_365scores_football(client: httpx.Client, date_str: str) -> list[dict[str, Any]]:
    """Scrape worldwide pre-match football fixtures + live decimal odds from 365Scores hidden web JSON (sportId=1)."""
    out: list[dict[str, Any]] = []
    try:
        dt_365 = datetime.strptime(date_str, "%Y-%m-%d").strftime("%d/%m/%Y")
        resp = client.get(
            "https://webws.365scores.com/web/games/allscores/",
            params={
                "appTypeId": 5,
                "langId": 1,
                "timezoneName": "UTC",
                "sportId": 1,
                "startDate": dt_365,
                "endDate": dt_365,
            },
            timeout=12.0,
        )
        if resp.status_code != 200:
            return out
        data = resp.json()
    except Exception:
        return out

    for g in data.get("games") or []:
        if g.get("statusGroup") != 2:
            continue
        h_name = (g.get("homeCompetitor") or {}).get("name") or ""
        a_name = (g.get("awayCompetitor") or {}).get("name") or ""
        if not h_name or not a_name:
            continue

        odds_1x2 = None
        options = (g.get("mainOdds") or {}).get("options") or []
        rmap: dict[str, float] = {}
        for opt in options:
            nm = str(opt.get("name", "")).strip().upper()
            dec = (opt.get("rate") or {}).get("decimal")
            if nm and isinstance(dec, (int, float)) and dec > 1.01:
                rmap[nm] = round(float(dec), 3)
        if "1" in rmap and "X" in rmap and "2" in rmap:
            odds_1x2 = (rmap["1"], rmap["X"], rmap["2"])

        out.append({
            "league": g.get("competitionDisplayName") or "Football",
            "home_team": h_name,
            "away_team": a_name,
            "kickoff_utc": g.get("startTime") or f"{date_str}T00:00:00Z",
            "odds_1x2": odds_1x2,
            "odds_ou25": None,
            "odds_btts": None,
            "source": "365scores",
        })
    return out


def run_football_scraper(client: httpx.Client, date_str: str) -> dict[str, Any]:
    """Run fast concurrent Open-Matchday (36 leagues + in-memory Club Elo) + 365Scores football scraper."""
    om_profiles, om_fixtures, om_leagues = scrape_open_matchday(client, date_str)
    scores365_fixtures = scrape_365scores_football(client, date_str)

    return {
        "team_profiles": om_profiles,
        "fixtures": om_fixtures + scores365_fixtures,
        "meta": {
            "open_matchday_leagues": om_leagues,
            "understat_teams": 0,
            "clubelo_teams": len(om_profiles),
            "scores365_fixtures": len(scores365_fixtures),
            "open_matchday_fixtures": len(om_fixtures),
        },
    }
