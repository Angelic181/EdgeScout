"""Keyless 4-source Python Football Scraper for EdgeScout v2.

Scrapes & merges 4 free public football sources with zero API keys and zero Selenium:
1. Open-Matchday GitHub CSVs (oladeeayo/open-matchday): 20 top global leagues —
   2026/27 match results, home/away goals, xG, shots, SOT, corners, cards, fixtures & pre-match odds.
2. Understat JSON/HTML xG Scraper (understat.com/getLeagueData): Big-5 European leagues —
   team xG, xGA, npxG, PPDA via official XHR JSON endpoint with HTML fallback.
3. ClubElo Public CSV API (api.clubelo.com): Live daily ClubElo ratings (~600 European clubs)
   with 1–2 day lookback fallback.
4. 365Scores Hidden Web JSON (sportId=1): Worldwide daily pre-match fixtures + bookmaker decimal odds.
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections import defaultdict
from datetime import datetime, timedelta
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
    ("NED_1_eredivisie", "Eredivisie"),
    ("POR_1_primeira-liga", "Primeira Liga"),
    ("BEL_1_pro-league", "Belgian Pro League"),
    ("TUR_1_super-lig", "Super Lig"),
    ("SCO_1_premiership", "Scottish Premiership"),
    ("BRA_1_serie-a", "Brasileirao Serie A"),
    ("ARG_1_liga-profesional", "Liga Profesional"),
    ("USA_1_mls", "MLS"),
    ("MEX_1_liga-mx", "Liga MX"),
    ("SAU_1_pro-league", "Saudi Pro League"),
    ("JPN_1_j1-league", "J1 League"),
]

UNDERSTAT_LEAGUES = ["EPL", "La_liga", "Bundesliga", "Serie_A", "Ligue_1"]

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


def parse_clubelo_csv(csv_text: str) -> dict[str, float]:
    """Parse api.clubelo.com CSV into {canonical_team: elo_rating}."""
    elos: dict[str, float] = {}
    reader = csv.DictReader(io.StringIO(csv_text))
    for row in reader:
        club = (row.get("Club") or "").strip()
        elo = _to_float(row.get("Elo"))
        if club and elo and elo > 800:
            elos[canon_team(club)] = round(elo, 1)
    return elos


def scrape_clubelo(client: httpx.Client, date_str: str) -> dict[str, float]:
    """Fetch live daily ClubElo ratings with 1–2 day lookback & CSV Accept header."""
    base_dt = datetime.strptime(date_str, "%Y-%m-%d")
    candidate_dates = [
        (base_dt - timedelta(days=offset)).strftime("%Y-%m-%d")
        for offset in (0, 1, 2)
    ]
    csv_headers = {"Accept": "text/csv,text/plain,*/*"}
    for d in candidate_dates:
        for scheme in ("http", "https"):
            url = f"{scheme}://api.clubelo.com/{d}"
            try:
                resp = client.get(url, headers=csv_headers, timeout=12.0)
                if resp.status_code == 200 and "Club" in resp.text[:200] and "Elo" in resp.text[:200]:
                    elos = parse_clubelo_csv(resp.text)
                    if elos:
                        return elos
            except Exception:
                continue
    return {}


def parse_understat_teams_dict(teams_data: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Compute rolling xG/xGA/npxG/PPDA profiles from Understat teams dict (JSON API or HTML)."""
    profiles: dict[str, dict[str, float]] = {}
    for team_obj in teams_data.values():
        if not isinstance(team_obj, dict):
            continue
        title = team_obj.get("title") or ""
        history = team_obj.get("history") or []
        if not title or not history:
            continue
        recent = history[-10:]
        n = len(recent)
        xg_for = sum(float(m.get("xG") or 0.0) for m in recent) / n
        xg_against = sum(float(m.get("xGA") or 0.0) for m in recent) / n
        npxg_for = sum(float(m.get("npxG") or 0.0) for m in recent) / n
        npxg_against = sum(float(m.get("npxGA") or 0.0) for m in recent) / n
        ppda_vals = []
        for m in recent:
            pp = m.get("ppda") or {}
            att = float(pp.get("att") or 0.0)
            def_ = float(pp.get("def") or 0.0)
            if def_ > 0:
                ppda_vals.append(att / def_)
        profiles[canon_team(title)] = {
            "xg_for": round(xg_for, 3),
            "xg_against": round(xg_against, 3),
            "npxg_for": round(npxg_for, 3),
            "npxg_against": round(npxg_against, 3),
            "ppda": round(sum(ppda_vals) / len(ppda_vals), 2) if ppda_vals else 0.0,
            "understat_gp": len(history),
        }
    return profiles


def parse_understat_teams_html(html: str) -> dict[str, dict[str, float]]:
    """Fallback: extract teamsData JSON embedded inside Understat league HTML page."""
    match = re.search(r"teamsData\s*=\s*JSON\.parse\('([^']+)'\)", html)
    if not match:
        return {}
    try:
        decoded = match.group(1).encode("utf-8").decode("unicode_escape")
        data = json.loads(decoded)
    except Exception:
        return {}
    return parse_understat_teams_dict(data)


def scrape_understat_xg(client: httpx.Client, date_str: str) -> dict[str, dict[str, float]]:
    """Scrape Big-5 European leagues xG/xGA/npxG via Understat getLeagueData JSON API (HTML fallback)."""
    year = int(date_str[:4])
    month = int(date_str[5:7])
    season = year if month >= 7 else year - 1
    merged: dict[str, dict[str, float]] = {}

    for league in UNDERSTAT_LEAGUES:
        xhr_headers = {
            "Referer": f"https://understat.com/league/{league}/{season}",
            "X-Requested-With": "XMLHttpRequest",
            "Accept": "application/json, text/javascript, */*; q=0.01",
        }
        # 1. Primary: 2026 Understat JSON API endpoint
        got_league = False
        try:
            resp = client.get(
                f"https://understat.com/getLeagueData/{league}/{season}",
                headers=xhr_headers,
                timeout=10.0,
            )
            if resp.status_code == 200:
                payload = resp.json()
                teams = payload.get("teams") if isinstance(payload, dict) else None
                if isinstance(teams, dict) and teams:
                    merged.update(parse_understat_teams_dict(teams))
                    got_league = True
        except Exception:
            pass

        if got_league:
            continue

        # 2. Fallback: legacy HTML inline teamsData
        try:
            resp = client.get(
                f"https://understat.com/league/{league}/{season}",
                headers={"Accept": "text/html,*/*"},
                timeout=10.0,
            )
            if resp.status_code == 200 and "teamsData" in resp.text:
                merged.update(parse_understat_teams_html(resp.text))
        except Exception:
            continue
    return merged


def parse_open_matchday_results(csv_text: str) -> dict[str, dict[str, Any]]:
    """Build per-team season & rolling stats (goals, xG, shots, corners, cards, form) from open-matchday CSV."""
    acc: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "gp": 0, "wins": 0, "draws": 0, "losses": 0,
            "gf": 0.0, "ga": 0.0,
            "xg_f": 0.0, "xg_a": 0.0, "xg_n": 0,
            "corners_f": 0.0, "corners_a": 0.0, "corners_n": 0,
            "shots_f": 0.0, "shots_a": 0.0, "shots_n": 0,
            "cards_f": 0.0, "cards_n": 0,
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

        if hg > ag:
            hs["wins"] += 1
            a_s["losses"] += 1
            hs["results"].append("W")
            a_s["results"].append("L")
        elif hg < ag:
            a_s["wins"] += 1
            hs["losses"] += 1
            hs["results"].append("L")
            a_s["results"].append("W")
        else:
            hs["draws"] += 1
            a_s["draws"] += 1
            hs["results"].append("D")
            a_s["results"].append("D")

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
        if len(time_str) == 5:
            kickoff = f"{date_str}T{time_str}:00Z"
        else:
            kickoff = f"{date_str}T00:00:00Z"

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


def scrape_open_matchday(client: httpx.Client, date_str: str) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], int]:
    """Scrape 2026/27 team stats + today's fixtures/odds from oladeeayo/open-matchday GitHub CSVs."""
    team_profiles: dict[str, dict[str, Any]] = {}
    fixtures: list[dict[str, Any]] = []
    leagues_loaded = 0
    csv_headers = {"Accept": "text/csv,text/plain,*/*"}

    for folder, league_name in OPEN_MATCHDAY_LEAGUES:
        try:
            r_res = client.get(f"{OPEN_MATCHDAY_BASE}/{folder}/results_2627.csv", headers=csv_headers, timeout=8.0)
            if r_res.status_code == 200 and len(r_res.text) > 100:
                team_profiles.update(parse_open_matchday_results(r_res.text))
                leagues_loaded += 1
        except Exception:
            pass

        for fname in ("odds_fixtures_2627.csv", "fixtures_2627.csv"):
            try:
                r_fix = client.get(f"{OPEN_MATCHDAY_BASE}/{folder}/{fname}", headers=csv_headers, timeout=8.0)
                if r_fix.status_code == 200 and len(r_fix.text) > 40:
                    fixtures.extend(parse_open_matchday_fixtures_odds(r_fix.text, date_str, league_name))
                    break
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
    """Run all 4 keyless football scrapers and return unified team stats + merged daily fixtures."""
    om_profiles, om_fixtures, om_leagues = scrape_open_matchday(client, date_str)
    understat_xg = scrape_understat_xg(client, date_str)
    club_elos = scrape_clubelo(client, date_str)
    scores365_fixtures = scrape_365scores_football(client, date_str)

    all_keys = set(om_profiles.keys()) | set(understat_xg.keys()) | set(club_elos.keys())
    merged_profiles: dict[str, dict[str, Any]] = {}
    for tk in all_keys:
        prof = dict(om_profiles.get(tk, {}))
        us = understat_xg.get(tk)
        if us:
            prof["xg_for"] = us["xg_for"]
            prof["xg_against"] = us["xg_against"]
            prof["npxg_for"] = us["npxg_for"]
            prof["npxg_against"] = us["npxg_against"]
            prof["ppda"] = us["ppda"]
            prof.setdefault("games_played", us["understat_gp"])
        if tk in club_elos:
            prof["club_elo"] = club_elos[tk]
        merged_profiles[tk] = prof

    return {
        "team_profiles": merged_profiles,
        "fixtures": om_fixtures + scores365_fixtures,
        "meta": {
            "open_matchday_leagues": om_leagues,
            "understat_teams": len(understat_xg),
            "clubelo_teams": len(club_elos),
            "scores365_fixtures": len(scores365_fixtures),
            "open_matchday_fixtures": len(om_fixtures),
        },
    }
