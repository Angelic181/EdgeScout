"""5-Sport keyless + enrichable public sports data adapters for EdgeScout v2.

Sources:
- Football: ESPN public JSON (global leagues) + optional Bzzoiro / PitchAPI enrichment
- Basketball: 365Scores hidden web JSON (global hoops) with ESPN NBA fallback
- Tennis: ESPN + 365Scores slates enriched by Jeff Sackmann's free ATP/WTA CSV database
- Ice Hockey: Official NHL Public API (api-web.nhle.com/v1)
- Snooker: Official Snooker.org JSON API (api.snooker.org)
- Optional Sharp Odds Overlay: PINNAPI_KEY / ODDSPAPI_KEY (when set in GitHub Secrets)
"""

from __future__ import annotations

import csv
import io
import os
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import httpx

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

ESPN_FOOTBALL_LEAGUES = [
    ("eng.1", "Premier League"),
    ("esp.1", "La Liga"),
    ("ger.1", "Bundesliga"),
    ("ita.1", "Serie A"),
    ("fra.1", "Ligue 1"),
    ("uefa.champions", "UEFA Champions League"),
    ("uefa.europa", "UEFA Europa League"),
    ("eng.2", "Championship"),
    ("ned.1", "Eredivisie"),
    ("por.1", "Primeira Liga"),
    ("sco.1", "Scottish Premiership"),
    ("tur.1", "Super Lig"),
]

SACKMANN_URLS = {
    "ATP": [
        "https://raw.githubusercontent.com/JeffSackmann/tennis_atp/master/atp_matches_2026.csv",
        "https://raw.githubusercontent.com/JeffSackmann/tennis_atp/master/atp_matches_2025.csv",
        "https://raw.githubusercontent.com/JeffSackmann/tennis_atp/master/atp_matches_2024.csv",
    ],
    "WTA": [
        "https://raw.githubusercontent.com/JeffSackmann/tennis_wta/master/wta_matches_2026.csv",
        "https://raw.githubusercontent.com/JeffSackmann/tennis_wta/master/wta_matches_2025.csv",
        "https://raw.githubusercontent.com/JeffSackmann/tennis_wta/master/wta_matches_2024.csv",
    ],
}


@dataclass
class FeedHealth:
    source: str
    sport: str
    status: str  # "OK" | "EMPTY" | "FAIL"
    count: int = 0
    error: str = ""


@dataclass
class MarketOffer:
    market_type: str
    selection: str
    line: float | None
    odds: float
    opposite_odds: float | None = None
    draw_odds: float | None = None
    bookmaker: str = "consensus"
    is_secondary: bool = False


@dataclass
class CanonicalMatch:
    match_key: str
    sport: str
    league: str
    kickoff_utc: str
    home_team: str
    away_team: str
    home_stats: dict[str, Any] = field(default_factory=dict)
    away_stats: dict[str, Any] = field(default_factory=dict)
    context: dict[str, Any] = field(default_factory=dict)
    offers: list[MarketOffer] = field(default_factory=list)
    data_completeness: float = 0.0


def normalize_name(name: str) -> str:
    cleaned = re.sub(r"\b(fc|cf|sc|ac|afc|bc|sk|fk|utd|united|city|club)\b", "", name.lower())
    cleaned = re.sub(r"[^a-z0-9]+", "", cleaned)
    return cleaned.strip()


def make_match_key(sport: str, kickoff_utc: str, home: str, away: str) -> str:
    date_part = (kickoff_utc or "")[:10]
    return f"{sport}:{date_part}:{normalize_name(home)}_vs_{normalize_name(away)}"


def american_to_decimal(american: Any) -> float | None:
    if american is None:
        return None
    if isinstance(american, str):
        s = american.strip().upper()
        if s in ("EVEN", "EV", "PK"):
            return 2.0
        try:
            val = float(s.replace("+", ""))
        except ValueError:
            return None
    else:
        try:
            val = float(american)
        except (TypeError, ValueError):
            return None

    if val == 0:
        return None
    if val > 0:
        return round(1.0 + (val / 100.0), 4)
    return round(1.0 + (100.0 / abs(val)), 4)


def parse_record_win_pct(record_summary: str | None) -> tuple[float | None, int]:
    if not record_summary:
        return None, 0
    parts = [p.strip() for p in record_summary.split("-")]
    nums = [int(p) for p in parts if p.isdigit()]
    if len(nums) == 2:
        w, l = nums
        gp = w + l
        return (w / gp if gp > 0 else None), gp
    if len(nums) == 3:
        w, d, l = nums
        gp = w + d + l
        return ((w + 0.5 * d) / gp if gp > 0 else None), gp
    return None, 0


def _get_json(client: httpx.Client, url: str, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> Any:
    last_err: Exception | None = None
    for attempt in range(2):
        try:
            resp = client.get(url, params=params, headers=headers, timeout=12.0)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            last_err = exc
            if attempt == 0:
                time.sleep(0.5)
    raise RuntimeError(f"GET {url} failed: {last_err}")


def _extract_espn_odds(comp: dict[str, Any], sport: str) -> list[MarketOffer]:
    offers: list[MarketOffer] = []
    odds_list = comp.get("odds") or []
    if not odds_list:
        return offers
    primary = odds_list[0] or {}
    provider = (primary.get("provider") or {}).get("name", "espn_consensus")

    h_ml = american_to_decimal((primary.get("homeTeamOdds") or {}).get("moneyLine"))
    a_ml = american_to_decimal((primary.get("awayTeamOdds") or {}).get("moneyLine"))
    d_ml = american_to_decimal((primary.get("drawOdds") or {}).get("moneyLine"))

    if h_ml and a_ml:
        if sport == "football" and d_ml:
            offers.append(MarketOffer("1x2", "Home Win", None, h_ml, opposite_odds=a_ml, draw_odds=d_ml, bookmaker=provider))
            offers.append(MarketOffer("1x2", "Away Win", None, a_ml, opposite_odds=h_ml, draw_odds=d_ml, bookmaker=provider))
            p_h, p_d, p_a = 1.0 / h_ml, 1.0 / d_ml, 1.0 / a_ml
            dc_1x = round(1.0 / min(0.95, (p_h + p_d) * 1.02), 3)
            dc_x2 = round(1.0 / min(0.95, (p_a + p_d) * 1.02), 3)
            dnb_h = round(1.0 / min(0.95, (p_h / max(1e-6, p_h + p_a)) * 1.045), 3)
            dnb_a = round(1.0 / min(0.95, (p_a / max(1e-6, p_h + p_a)) * 1.045), 3)
            offers.append(MarketOffer("double_chance", "Home or Draw (1X)", None, dc_1x, opposite_odds=a_ml, bookmaker=provider, is_secondary=True))
            offers.append(MarketOffer("double_chance", "Away or Draw (X2)", None, dc_x2, opposite_odds=h_ml, bookmaker=provider, is_secondary=True))
            offers.append(MarketOffer("dnb", "Home DNB (AH 0.0)", 0.0, dnb_h, opposite_odds=dnb_a, bookmaker=provider, is_secondary=True))
            offers.append(MarketOffer("dnb", "Away DNB (AH 0.0)", 0.0, dnb_a, opposite_odds=dnb_h, bookmaker=provider, is_secondary=True))
        else:
            offers.append(MarketOffer("moneyline", "Home ML", None, h_ml, opposite_odds=a_ml, bookmaker=provider))
            offers.append(MarketOffer("moneyline", "Away ML", None, a_ml, opposite_odds=h_ml, bookmaker=provider))

    spread = primary.get("spread")
    h_sp_odds = american_to_decimal((primary.get("homeTeamOdds") or {}).get("spreadOdds")) or 1.91
    a_sp_odds = american_to_decimal((primary.get("awayTeamOdds") or {}).get("spreadOdds")) or 1.91
    if isinstance(spread, (int, float)):
        offers.append(MarketOffer("spread", f"Home {spread:+.1f}", float(spread), h_sp_odds, opposite_odds=a_sp_odds, bookmaker=provider))
        offers.append(MarketOffer("spread", f"Away {-spread:+.1f}", float(-spread), a_sp_odds, opposite_odds=h_sp_odds, bookmaker=provider))

    ou = primary.get("overUnder")
    over_odds = american_to_decimal(primary.get("overOdds")) or 1.91
    under_odds = american_to_decimal(primary.get("underOdds")) or 1.91
    if isinstance(ou, (int, float)) and ou > 0:
        offers.append(MarketOffer("total", f"Over {ou:.1f}", float(ou), over_odds, opposite_odds=under_odds, bookmaker=provider))
        offers.append(MarketOffer("total", f"Under {ou:.1f}", float(ou), under_odds, opposite_odds=over_odds, bookmaker=provider))
    return offers


def _extract_365scores_odds(game: dict[str, Any], sport: str) -> list[MarketOffer]:
    """Extract decimal odds from 365Scores hidden web JSON when mainOdds is present."""
    offers: list[MarketOffer] = []
    main_odds = game.get("mainOdds") or {}
    options = main_odds.get("options") or []
    if not options:
        return offers

    rate_map: dict[str, float] = {}
    for opt in options:
        name = str(opt.get("name", "")).strip()
        rate = (opt.get("rate") or {}).get("decimal")
        if name and isinstance(rate, (int, float)) and rate > 1.01:
            rate_map[name] = round(float(rate), 3)

    if "1" in rate_map and "2" in rate_map:
        if sport == "football" and "X" in rate_map:
            offers.append(MarketOffer("1x2", "Home Win", None, rate_map["1"], opposite_odds=rate_map["2"], draw_odds=rate_map["X"], bookmaker="365scores"))
            offers.append(MarketOffer("1x2", "Away Win", None, rate_map["2"], opposite_odds=rate_map["1"], draw_odds=rate_map["X"], bookmaker="365scores"))
        else:
            offers.append(MarketOffer("moneyline", "Home ML", None, rate_map["1"], opposite_odds=rate_map["2"], bookmaker="365scores"))
            offers.append(MarketOffer("moneyline", "Away ML", None, rate_map["2"], opposite_odds=rate_map["1"], bookmaker="365scores"))
    return offers


def _load_sackmann_tennis_ratings(client: httpx.Client) -> dict[str, dict[str, Any]]:
    """Build Surface-Split Elo + Serve Hold / Return Break profiles from Jeff Sackmann's free CSV DB."""
    ratings: dict[str, dict[str, Any]] = {}

    def _get_player(name: str) -> dict[str, Any]:
        key = normalize_name(name)
        if key not in ratings:
            ratings[key] = {
                "elo_all": 1500.0,
                "elo_hard": 1500.0,
                "elo_clay": 1500.0,
                "elo_grass": 1500.0,
                "sv_pts_won": 0.0,
                "sv_pts_tot": 0.0,
                "ret_pts_won": 0.0,
                "ret_pts_tot": 0.0,
                "matches": 0,
            }
        return ratings[key]

    for tour, urls in SACKMANN_URLS.items():
        loaded_text = ""
        for url in urls:
            try:
                resp = client.get(url, timeout=15.0)
                if resp.status_code == 200 and len(resp.text) > 500:
                    loaded_text = resp.text
                    break
            except Exception:
                continue
        if not loaded_text:
            continue

        reader = csv.DictReader(io.StringIO(loaded_text))
        for row in reader:
            w_name = row.get("winner_name") or ""
            l_name = row.get("loser_name") or ""
            if not w_name or not l_name:
                continue

            surface = (row.get("surface") or "Hard").strip().lower()
            s_key = f"elo_{surface}" if surface in ("hard", "clay", "grass") else "elo_hard"
            wp = _get_player(w_name)
            lp = _get_player(l_name)

            # Update overall & surface-specific Elo (K=28)
            for k in ("elo_all", s_key):
                exp_w = 1.0 / (1.0 + 10.0 ** ((lp[k] - wp[k]) / 400.0))
                wp[k] += 28.0 * (1.0 - exp_w)
                lp[k] += 28.0 * (0.0 - (1.0 - exp_w))

            wp["matches"] += 1
            lp["matches"] += 1

            # Accumulate serve/return point win rates for Markov Chain pricing
            try:
                w_svpt = float(row.get("w_svpt") or 0)
                w_1won = float(row.get("w_1stWon") or 0)
                w_2won = float(row.get("w_2ndWon") or 0)
                l_svpt = float(row.get("l_svpt") or 0)
                l_1won = float(row.get("l_1stWon") or 0)
                l_2won = float(row.get("l_2ndWon") or 0)
                if w_svpt > 0 and l_svpt > 0:
                    wp["sv_pts_won"] += (w_1won + w_2won)
                    wp["sv_pts_tot"] += w_svpt
                    lp["ret_pts_won"] += (w_svpt - (w_1won + w_2won))
                    lp["ret_pts_tot"] += w_svpt

                    lp["sv_pts_won"] += (l_1won + l_2won)
                    lp["sv_pts_tot"] += l_svpt
                    wp["ret_pts_won"] += (l_svpt - (l_1won + l_2won))
                    wp["ret_pts_tot"] += l_svpt
            except ValueError:
                pass

    # Finalize serve/return percentages
    for p in ratings.values():
        p["serve_pct"] = round(p["sv_pts_won"] / p["sv_pts_tot"], 4) if p["sv_pts_tot"] > 50 else None
        p["return_pct"] = round(p["ret_pts_won"] / p["ret_pts_tot"], 4) if p["ret_pts_tot"] > 50 else None
    return ratings


def fetch_football_slate(client: httpx.Client, date_str: str) -> tuple[list[CanonicalMatch], FeedHealth]:
    matches: list[CanonicalMatch] = []
    errors: list[str] = []
    espn_date = date_str.replace("-", "")

    for slug, league_name in ESPN_FOOTBALL_LEAGUES:
        url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard"
        try:
            data = _get_json(client, url, params={"dates": espn_date})
        except Exception as exc:
            errors.append(f"{slug}:{exc}")
            continue

        for event in data.get("events", []):
            comps = event.get("competitions") or []
            if not comps:
                continue
            comp = comps[0]
            if ((comp.get("status") or {}).get("type") or {}).get("state", "pre") != "pre":
                continue

            competitors = comp.get("competitors") or []
            home = next((c for c in competitors if c.get("homeAway") == "home"), None)
            away = next((c for c in competitors if c.get("homeAway") == "away"), None)
            if not home or not away:
                continue

            home_name = (home.get("team") or {}).get("displayName", "Home")
            away_name = (away.get("team") or {}).get("displayName", "Away")
            kickoff = comp.get("date") or event.get("date") or f"{date_str}T00:00:00Z"

            h_wr, h_gp = parse_record_win_pct(((home.get("records") or [{}])[0]).get("summary"))
            a_wr, a_gp = parse_record_win_pct(((away.get("records") or [{}])[0]).get("summary"))
            offers = _extract_espn_odds(comp, "football")

            completeness = 0.45
            if h_wr is not None and a_wr is not None and min(h_gp, a_gp) >= 5:
                completeness += 0.30
            if offers:
                completeness += 0.25

            matches.append(
                CanonicalMatch(
                    match_key=make_match_key("football", kickoff, home_name, away_name),
                    sport="football",
                    league=league_name,
                    kickoff_utc=kickoff,
                    home_team=home_name,
                    away_team=away_name,
                    home_stats={"win_pct": h_wr, "games_played": h_gp, "form": home.get("form", "")},
                    away_stats={"win_pct": a_wr, "games_played": a_gp, "form": away.get("form", "")},
                    context={"league_slug": slug},
                    offers=offers,
                    data_completeness=round(min(1.0, completeness), 2),
                )
            )

    status = "OK" if matches else ("FAIL" if len(errors) == len(ESPN_FOOTBALL_LEAGUES) else "EMPTY")
    return matches, FeedHealth("espn_soccer", "football", status, len(matches), "; ".join(errors[:2]))


def fetch_basketball_slate(client: httpx.Client, date_str: str) -> tuple[list[CanonicalMatch], FeedHealth]:
    """Fetch basketball from 365Scores hidden JSON + ESPN NBA enrichment."""
    by_key: dict[str, CanonicalMatch] = {}
    espn_date = date_str.replace("-", "")
    source_used = "espn_nba"

    # 1. ESPN NBA (rich records + spreads/totals)
    try:
        data = _get_json(client, "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard", params={"dates": espn_date})
        for event in data.get("events", []):
            comp = (event.get("competitions") or [{}])[0]
            if ((comp.get("status") or {}).get("type") or {}).get("state", "pre") != "pre":
                continue
            competitors = comp.get("competitors") or []
            home = next((c for c in competitors if c.get("homeAway") == "home"), None)
            away = next((c for c in competitors if c.get("homeAway") == "away"), None)
            if not home or not away:
                continue
            h_name = (home.get("team") or {}).get("displayName", "Home")
            a_name = (away.get("team") or {}).get("displayName", "Away")
            kickoff = comp.get("date") or event.get("date") or f"{date_str}T00:00:00Z"
            h_wr, h_gp = parse_record_win_pct(((home.get("records") or [{}])[0]).get("summary"))
            a_wr, a_gp = parse_record_win_pct(((away.get("records") or [{}])[0]).get("summary"))
            offers = _extract_espn_odds(comp, "basketball")
            completeness = 0.45 + (0.30 if (h_wr is not None and a_wr is not None and min(h_gp, a_gp) >= 5) else 0.0) + (0.25 if offers else 0.0)
            m = CanonicalMatch(
                match_key=make_match_key("basketball", kickoff, h_name, a_name),
                sport="basketball",
                league="NBA",
                kickoff_utc=kickoff,
                home_team=h_name,
                away_team=a_name,
                home_stats={"win_pct": h_wr, "games_played": h_gp},
                away_stats={"win_pct": a_wr, "games_played": a_gp},
                offers=offers,
                data_completeness=round(min(1.0, completeness), 2),
            )
            by_key[m.match_key] = m
    except Exception:
        pass

    # 2. 365Scores hidden web JSON (expands to global basketball + odds)
    try:
        dt_365 = datetime.strptime(date_str, "%Y-%m-%d").strftime("%d/%m/%Y")
        data365 = _get_json(
            client,
            "https://webws.365scores.com/web/games/allscores/",
            params={"appTypeId": 5, "langId": 1, "timezoneName": "UTC", "sportId": 2, "startDate": dt_365, "endDate": dt_365},
        )
        games365 = data365.get("games") or []
        if games365:
            source_used = "365scores+espn"
        for g in games365:
            if g.get("statusGroup") != 2:  # 2 = scheduled/pre-match in 365Scores
                continue
            h_comp = g.get("homeCompetitor") or {}
            a_comp = g.get("awayCompetitor") or {}
            h_name = h_comp.get("name") or ""
            a_name = a_comp.get("name") or ""
            if not h_name or not a_name:
                continue
            kickoff = g.get("startTime") or f"{date_str}T00:00:00Z"
            key = make_match_key("basketball", kickoff, h_name, a_name)
            offers = _extract_365scores_odds(g, "basketball")
            if key in by_key:
                if offers and not by_key[key].offers:
                    by_key[key].offers.extend(offers)
                    by_key[key].data_completeness = min(1.0, round(by_key[key].data_completeness + 0.25, 2))
            else:
                league = g.get("competitionDisplayName") or "Basketball"
                by_key[key] = CanonicalMatch(
                    match_key=key,
                    sport="basketball",
                    league=league,
                    kickoff_utc=kickoff,
                    home_team=h_name,
                    away_team=a_name,
                    offers=offers,
                    data_completeness=0.55 if offers else 0.35,
                )
    except Exception:
        pass

    matches = list(by_key.values())
    status = "OK" if matches else "EMPTY"
    return matches, FeedHealth(source_used, "basketball", status, len(matches))


def fetch_tennis_slate(client: httpx.Client, date_str: str) -> tuple[list[CanonicalMatch], FeedHealth]:
    """Fetch ATP/WTA slates from ESPN + 365Scores and enrich with Sackmann Surface Elo + Serve/Return DB."""
    sackmann = _load_sackmann_tennis_ratings(client)
    by_key: dict[str, CanonicalMatch] = {}
    espn_date = date_str.replace("-", "")

    for tour in ("atp", "wta"):
        try:
            data = _get_json(client, f"https://site.api.espn.com/apis/site/v2/sports/tennis/{tour}/scoreboard", params={"dates": espn_date})
        except Exception:
            continue
        for event in data.get("events", []):
            tourney_name = event.get("name", f"{tour.upper()} Tour")
            surface = "Clay" if "clay" in tourney_name.lower() or "roland" in tourney_name.lower() else ("Grass" if "grass" in tourney_name.lower() or "wimbledon" in tourney_name.lower() else "Hard")
            for grouping in event.get("groupings") or []:
                for comp in grouping.get("competitions") or []:
                    if ((comp.get("status") or {}).get("type") or {}).get("state", "pre") != "pre":
                        continue
                    competitors = comp.get("competitors") or []
                    if len(competitors) != 2:
                        continue
                    p1, p2 = competitors[0], competitors[1]
                    p1_name = (p1.get("athlete") or {}).get("displayName") or (p1.get("roster") or {}).get("displayName")
                    p2_name = (p2.get("athlete") or {}).get("displayName") or (p2.get("roster") or {}).get("displayName")
                    if not p1_name or not p2_name:
                        continue

                    p1_rank = (p1.get("curatedRank") or {}).get("current")
                    p2_rank = (p2.get("curatedRank") or {}).get("current")
                    p1_db = sackmann.get(normalize_name(p1_name), {})
                    p2_db = sackmann.get(normalize_name(p2_name), {})
                    kickoff = comp.get("date") or event.get("date") or f"{date_str}T00:00:00Z"
                    offers = _extract_espn_odds(comp, "tennis")

                    has_db = bool(p1_db and p2_db)
                    completeness = 0.40 + (0.35 if has_db else (0.20 if isinstance(p1_rank, int) and isinstance(p2_rank, int) else 0.0)) + (0.25 if offers else 0.0)
                    key = make_match_key("tennis", kickoff, p1_name, p2_name)
                    by_key[key] = CanonicalMatch(
                        match_key=key,
                        sport="tennis",
                        league=f"{tour.upper()} - {tourney_name}",
                        kickoff_utc=kickoff,
                        home_team=p1_name,
                        away_team=p2_name,
                        home_stats={"rank": p1_rank, **p1_db},
                        away_stats={"rank": p2_rank, **p2_db},
                        context={"tour": tour.upper(), "surface": surface, "best_of": 3},
                        offers=offers,
                        data_completeness=round(min(1.0, completeness), 2),
                    )

    # Enrich tennis odds from 365Scores Tennis (sportId=3)
    try:
        dt_365 = datetime.strptime(date_str, "%Y-%m-%d").strftime("%d/%m/%Y")
        data365 = _get_json(
            client,
            "https://webws.365scores.com/web/games/allscores/",
            params={"appTypeId": 5, "langId": 1, "timezoneName": "UTC", "sportId": 3, "startDate": dt_365, "endDate": dt_365},
        )
        for g in data365.get("games") or []:
            if g.get("statusGroup") != 2:
                continue
            h_name = (g.get("homeCompetitor") or {}).get("name") or ""
            a_name = (g.get("awayCompetitor") or {}).get("name") or ""
            if not h_name or not a_name:
                continue
            kickoff = g.get("startTime") or f"{date_str}T00:00:00Z"
            key = make_match_key("tennis", kickoff, h_name, a_name)
            offers = _extract_365scores_odds(g, "tennis")
            if key in by_key and offers and not by_key[key].offers:
                by_key[key].offers.extend(offers)
                by_key[key].data_completeness = min(1.0, round(by_key[key].data_completeness + 0.25, 2))
            elif key not in by_key and offers:
                p1_db = sackmann.get(normalize_name(h_name), {})
                p2_db = sackmann.get(normalize_name(a_name), {})
                has_db = bool(p1_db and p2_db)
                by_key[key] = CanonicalMatch(
                    match_key=key,
                    sport="tennis",
                    league=g.get("competitionDisplayName") or "Tennis",
                    kickoff_utc=kickoff,
                    home_team=h_name,
                    away_team=a_name,
                    home_stats={**p1_db},
                    away_stats={**p2_db},
                    context={"surface": "Hard", "best_of": 3},
                    offers=offers,
                    data_completeness=0.85 if has_db else 0.50,
                )
    except Exception:
        pass

    matches = list(by_key.values())
    status = "OK" if matches else "EMPTY"
    return matches, FeedHealth(f"sackmann({len(sackmann)})+espn/365", "tennis", status, len(matches))


def fetch_hockey_slate(client: httpx.Client, date_str: str) -> tuple[list[CanonicalMatch], FeedHealth]:
    """Fetch NHL daily slate + team goals/L10 stats from official NHL public API + ESPN odds."""
    matches: list[CanonicalMatch] = []
    standings_by_abbrev: dict[str, dict[str, Any]] = {}

    try:
        st_data = _get_json(client, "https://api-web.nhle.com/v1/standings/now")
        for row in st_data.get("standings", []):
            abbr = ((row.get("teamAbbrev") or {}).get("default") or "").upper()
            gp = int(row.get("gamesPlayed") or 0)
            if abbr and gp > 0:
                standings_by_abbrev[abbr] = {
                    "gp": gp,
                    "gf_pg": float(row.get("goalFor") or 0) / gp,
                    "ga_pg": float(row.get("goalAgainst") or 0) / gp,
                    "l10_wins": int(row.get("l10Wins") or 0),
                    "win_pct": float(row.get("pointPctg") or 0.5),
                }
    except Exception:
        pass

    # Pull ESPN NHL odds map by normalized matchup
    espn_odds_map: dict[str, list[MarketOffer]] = {}
    try:
        e_data = _get_json(client, "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard", params={"dates": date_str.replace("-", "")})
        for event in e_data.get("events", []):
            comp = (event.get("competitions") or [{}])[0]
            competitors = comp.get("competitors") or []
            home = next((c for c in competitors if c.get("homeAway") == "home"), None)
            away = next((c for c in competitors if c.get("homeAway") == "away"), None)
            if home and away:
                h_n = (home.get("team") or {}).get("displayName", "")
                a_n = (away.get("team") or {}).get("displayName", "")
                espn_odds_map[make_match_key("hockey", date_str, h_n, a_n)] = _extract_espn_odds(comp, "hockey")
    except Exception:
        pass

    try:
        sched = _get_json(client, f"https://api-web.nhle.com/v1/schedule/{date_str}")
    except Exception as exc:
        return [], FeedHealth("nhl_api", "hockey", "FAIL", 0, str(exc))

    for day in sched.get("gameWeek", []):
        if day.get("date") != date_str:
            continue
        for g in day.get("games", []):
            if g.get("gameState") not in ("FUT", "PRE"):
                continue
            h_abbr = (g.get("homeTeam") or {}).get("abbrev", "").upper()
            a_abbr = (g.get("awayTeam") or {}).get("abbrev", "").upper()
            h_name = f"{((g.get('homeTeam') or {}).get('placeName') or {}).get('default', '')} {((g.get('homeTeam') or {}).get('commonName') or {}).get('default', h_abbr)}".strip()
            a_name = f"{((g.get('awayTeam') or {}).get('placeName') or {}).get('default', '')} {((g.get('awayTeam') or {}).get('commonName') or {}).get('default', a_abbr)}".strip()
            kickoff = g.get("startTimeUTC") or f"{date_str}T00:00:00Z"
            key = make_match_key("hockey", kickoff, h_name, a_name)
            h_st = standings_by_abbrev.get(h_abbr, {})
            a_st = standings_by_abbrev.get(a_abbr, {})
            offers = espn_odds_map.get(key, [])

            completeness = 0.45 + (0.30 if (h_st and a_st) else 0.0) + (0.25 if offers else 0.0)
            matches.append(
                CanonicalMatch(
                    match_key=key,
                    sport="hockey",
                    league="NHL",
                    kickoff_utc=kickoff,
                    home_team=h_name,
                    away_team=a_name,
                    home_stats=h_st,
                    away_stats=a_st,
                    offers=offers,
                    data_completeness=round(min(1.0, completeness), 2),
                )
            )

    status = "OK" if matches else "EMPTY"
    return matches, FeedHealth("nhl_api", "hockey", status, len(matches))


def fetch_snooker_slate(client: httpx.Client, date_str: str) -> tuple[list[CanonicalMatch], FeedHealth]:
    """Fetch upcoming Main Tour snooker matches + Money Rankings from api.snooker.org."""
    headers = {"X-Requested-By": "EdgeScoutPersonalResearch"}
    rankings: dict[int, int] = {}
    players: dict[int, str] = {}

    try:
        rk_list = _get_json(client, "https://api.snooker.org/", params={"rt": "MoneyRankings", "s": date_str[:4]}, headers=headers)
        if isinstance(rk_list, list):
            for row in rk_list:
                pid = row.get("PlayerID")
                pos = row.get("Position")
                if isinstance(pid, int) and isinstance(pos, int):
                    rankings[pid] = pos
    except Exception:
        pass

    try:
        upcoming = _get_json(client, "https://api.snooker.org/", params={"t": 14, "tr": "main"}, headers=headers)
    except Exception as exc:
        return [], FeedHealth("snooker_org", "snooker", "FAIL", 0, str(exc))

    if not isinstance(upcoming, list):
        return [], FeedHealth("snooker_org", "snooker", "EMPTY", 0)

    matches: list[CanonicalMatch] = []
    for m in upcoming[:40]:
        p1_id = m.get("Player1ID")
        p2_id = m.get("Player2ID")
        if not p1_id or not p2_id:
            continue
        p1_name = players.get(p1_id) or f"Player {p1_id}"
        p2_name = players.get(p2_id) or f"Player {p2_id}"
        kickoff = m.get("ScheduledDate") or f"{date_str}T00:00:00Z"
        if not str(kickoff).startswith(date_str):
            continue
        r1 = rankings.get(p1_id)
        r2 = rankings.get(p2_id)
        key = make_match_key("snooker", str(kickoff), p1_name, p2_name)
        matches.append(
            CanonicalMatch(
                match_key=key,
                sport="snooker",
                league="World Snooker Tour",
                kickoff_utc=str(kickoff),
                home_team=p1_name,
                away_team=p2_name,
                home_stats={"rank": r1, "player_id": p1_id},
                away_stats={"rank": r2, "player_id": p2_id},
                context={"best_of": int(m.get("Distance") or 7) * 2 - 1},
                offers=[],
                data_completeness=0.55 if (r1 and r2) else 0.35,
            )
        )

    status = "OK" if matches else "EMPTY"
    return matches, FeedHealth("snooker_org", "snooker", status, len(matches))


def fetch_all_slates(date_str: str | None = None) -> tuple[list[CanonicalMatch], list[FeedHealth]]:
    """Run all 5 sport adapters (Football, Basketball, Tennis, Ice Hockey, Snooker)."""
    target_date = date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    all_matches: list[CanonicalMatch] = []
    health_list: list[FeedHealth] = []

    with httpx.Client(headers=headers, follow_redirects=True) as client:
        for fetcher in (
            fetch_football_slate,
            fetch_basketball_slate,
            fetch_tennis_slate,
            fetch_hockey_slate,
            fetch_snooker_slate,
        ):
            matches, health = fetcher(client, target_date)
            all_matches.extend(matches)
            health_list.append(health)

    return all_matches, health_list
