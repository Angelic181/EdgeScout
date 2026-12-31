"""Keyless public sports data adapters and canonical fixture normalization for EdgeScout."""

from __future__ import annotations

import os
import re
import time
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
]


@dataclass
class FeedHealth:
    source: str
    sport: str
    status: str  # "OK" | "EMPTY" | "FAIL"
    count: int = 0
    error: str = ""


@dataclass
class MarketOffer:
    market_type: str  # e.g., "double_chance", "over_under", "spread", "moneyline", "btts", "set_handicap"
    selection: str    # e.g., "Home or Draw (1X)", "Over 1.5 Goals", "Home +4.5"
    line: float | None
    odds: float       # Decimal odds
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
    """Normalize team/player names for cross-feed matching without provider IDs."""
    cleaned = re.sub(r"\b(fc|cf|sc|ac|afc|bc|sk|fk|utd|united|city|club)\b", "", name.lower())
    cleaned = re.sub(r"[^a-z0-9]+", "", cleaned)
    return cleaned.strip()


def make_match_key(sport: str, kickoff_utc: str, home: str, away: str) -> str:
    date_part = (kickoff_utc or "")[:10]
    return f"{sport}:{date_part}:{normalize_name(home)}_vs_{normalize_name(away)}"


def american_to_decimal(american: Any) -> float | None:
    """Convert American odds (e.g., -150, +130, 'EVEN') to decimal odds."""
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
    """Parse 'W-L' or 'W-D-L' record string into (win_rate, games_played)."""
    if not record_summary:
        return None, 0
    parts = [p.strip() for p in record_summary.split("-")]
    try:
        nums = [int(p) for p in parts if p.isdigit()]
    except ValueError:
        return None, 0
    if len(nums) == 2:
        w, l = nums
        gp = w + l
        return (w / gp if gp > 0 else None), gp
    if len(nums) == 3:
        w, d, l = nums
        gp = w + d + l
        return ((w + 0.5 * d) / gp if gp > 0 else None), gp
    return None, 0


def _get_json(client: httpx.Client, url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(2):
        try:
            resp = client.get(url, params=params, timeout=12.0)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            last_err = exc
            if attempt == 0:
                time.sleep(0.6)
    raise RuntimeError(f"GET {url} failed: {last_err}")


def _extract_espn_odds(comp: dict[str, Any], sport: str) -> list[MarketOffer]:
    """Extract main & derived odds from ESPN's embedded odds block when present."""
    offers: list[MarketOffer] = []
    odds_list = comp.get("odds") or []
    if not odds_list:
        return offers
    primary = odds_list[0] or {}
    provider = (primary.get("provider") or {}).get("name", "espn_consensus")

    # Moneyline / 1X2
    h_ml = american_to_decimal((primary.get("homeTeamOdds") or {}).get("moneyLine"))
    a_ml = american_to_decimal((primary.get("awayTeamOdds") or {}).get("moneyLine"))
    d_ml = american_to_decimal((primary.get("drawOdds") or {}).get("moneyLine"))

    if h_ml and a_ml:
        if sport == "football" and d_ml:
            offers.append(
                MarketOffer("1x2", "Home Win", None, h_ml, opposite_odds=a_ml, draw_odds=d_ml, bookmaker=provider)
            )
            offers.append(
                MarketOffer("1x2", "Away Win", None, a_ml, opposite_odds=h_ml, draw_odds=d_ml, bookmaker=provider)
            )
            # Synthetic fair-proxy Double Chance & Draw No Bet offers when only 1X2 is exposed
            p_h = 1.0 / h_ml
            p_d = 1.0 / d_ml
            p_a = 1.0 / a_ml
            vig = p_h + p_d + p_a
            if vig > 0:
                dc_1x_odds = round(1.0 / min(0.95, (p_h + p_d) * 1.03 / vig * vig), 3)
                dc_x2_odds = round(1.0 / min(0.95, (p_a + p_d) * 1.03 / vig * vig), 3)
                dnb_h_odds = round(1.0 / min(0.95, (p_h / (p_h + p_a)) * 1.045), 3)
                dnb_a_odds = round(1.0 / min(0.95, (p_a / (p_h + p_a)) * 1.045), 3)
                offers.append(
                    MarketOffer("double_chance", "Home or Draw (1X)", None, dc_1x_odds, opposite_odds=a_ml, bookmaker=provider, is_secondary=True)
                )
                offers.append(
                    MarketOffer("double_chance", "Away or Draw (X2)", None, dc_x2_odds, opposite_odds=h_ml, bookmaker=provider, is_secondary=True)
                )
                offers.append(
                    MarketOffer("dnb", "Home DNB (AH 0.0)", 0.0, dnb_h_odds, opposite_odds=dnb_a_odds, bookmaker=provider, is_secondary=True)
                )
                offers.append(
                    MarketOffer("dnb", "Away DNB (AH 0.0)", 0.0, dnb_a_odds, opposite_odds=dnb_h_odds, bookmaker=provider, is_secondary=True)
                )
        else:
            offers.append(MarketOffer("moneyline", "Home ML", None, h_ml, opposite_odds=a_ml, bookmaker=provider))
            offers.append(MarketOffer("moneyline", "Away ML", None, a_ml, opposite_odds=h_ml, bookmaker=provider))

    # Spread
    spread = primary.get("spread")
    h_sp_odds = american_to_decimal((primary.get("homeTeamOdds") or {}).get("spreadOdds")) or 1.91
    a_sp_odds = american_to_decimal((primary.get("awayTeamOdds") or {}).get("spreadOdds")) or 1.91
    if isinstance(spread, (int, float)):
        offers.append(
            MarketOffer("spread", f"Home {spread:+.1f}", float(spread), h_sp_odds, opposite_odds=a_sp_odds, bookmaker=provider)
        )
        offers.append(
            MarketOffer("spread", f"Away {-spread:+.1f}", float(-spread), a_sp_odds, opposite_odds=h_sp_odds, bookmaker=provider)
        )

    # Over / Under Total
    ou = primary.get("overUnder")
    over_odds = american_to_decimal(primary.get("overOdds")) or 1.91
    under_odds = american_to_decimal(primary.get("underOdds")) or 1.91
    if isinstance(ou, (int, float)) and ou > 0:
        offers.append(
            MarketOffer("total", f"Over {ou:.1f}", float(ou), over_odds, opposite_odds=under_odds, bookmaker=provider)
        )
        offers.append(
            MarketOffer("total", f"Under {ou:.1f}", float(ou), under_odds, opposite_odds=over_odds, bookmaker=provider)
        )

    return offers


def fetch_football_slate(client: httpx.Client, date_str: str) -> tuple[list[CanonicalMatch], FeedHealth]:
    """Fetch daily football fixtures & stats from ESPN's public scoreboard JSON."""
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
            status_state = ((comp.get("status") or {}).get("type") or {}).get("state", "pre")
            if status_state != "pre":
                continue

            competitors = comp.get("competitors") or []
            home = next((c for c in competitors if c.get("homeAway") == "home"), None)
            away = next((c for c in competitors if c.get("homeAway") == "away"), None)
            if not home or not away:
                continue

            home_name = (home.get("team") or {}).get("displayName", "Home")
            away_name = (away.get("team") or {}).get("displayName", "Away")
            kickoff = comp.get("date") or event.get("date") or f"{date_str}T00:00:00Z"

            h_rec = ((home.get("records") or [{}])[0]).get("summary")
            a_rec = ((away.get("records") or [{}])[0]).get("summary")
            h_wr, h_gp = parse_record_win_pct(h_rec)
            a_wr, a_gp = parse_record_win_pct(a_rec)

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
                    context={"league_slug": slug, "espn_event_id": event.get("id")},
                    offers=offers,
                    data_completeness=round(min(1.0, completeness), 2),
                )
            )

    status = "OK" if matches else ("FAIL" if len(errors) == len(ESPN_FOOTBALL_LEAGUES) else "EMPTY")
    return matches, FeedHealth("espn_soccer", "football", status, len(matches), "; ".join(errors[:2]))


def fetch_basketball_slate(client: httpx.Client, date_str: str) -> tuple[list[CanonicalMatch], FeedHealth]:
    """Fetch daily NBA slate & odds from ESPN's public basketball JSON."""
    matches: list[CanonicalMatch] = []
    espn_date = date_str.replace("-", "")
    url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
    try:
        data = _get_json(client, url, params={"dates": espn_date})
    except Exception as exc:
        return [], FeedHealth("espn_nba", "basketball", "FAIL", 0, str(exc))

    for event in data.get("events", []):
        comps = event.get("competitions") or []
        if not comps:
            continue
        comp = comps[0]
        status_state = ((comp.get("status") or {}).get("type") or {}).get("state", "pre")
        if status_state != "pre":
            continue

        competitors = comp.get("competitors") or []
        home = next((c for c in competitors if c.get("homeAway") == "home"), None)
        away = next((c for c in competitors if c.get("homeAway") == "away"), None)
        if not home or not away:
            continue

        home_name = (home.get("team") or {}).get("displayName", "Home")
        away_name = (away.get("team") or {}).get("displayName", "Away")
        kickoff = comp.get("date") or event.get("date") or f"{date_str}T00:00:00Z"

        h_rec = ((home.get("records") or [{}])[0]).get("summary")
        a_rec = ((away.get("records") or [{}])[0]).get("summary")
        h_wr, h_gp = parse_record_win_pct(h_rec)
        a_wr, a_gp = parse_record_win_pct(a_rec)

        offers = _extract_espn_odds(comp, "basketball")
        completeness = 0.45
        if h_wr is not None and a_wr is not None and min(h_gp, a_gp) >= 5:
            completeness += 0.30
        if offers:
            completeness += 0.25

        matches.append(
            CanonicalMatch(
                match_key=make_match_key("basketball", kickoff, home_name, away_name),
                sport="basketball",
                league="NBA",
                kickoff_utc=kickoff,
                home_team=home_name,
                away_team=away_name,
                home_stats={"win_pct": h_wr, "games_played": h_gp},
                away_stats={"win_pct": a_wr, "games_played": a_gp},
                context={"espn_event_id": event.get("id")},
                offers=offers,
                data_completeness=round(min(1.0, completeness), 2),
            )
        )

    status = "OK" if matches else "EMPTY"
    return matches, FeedHealth("espn_nba", "basketball", status, len(matches))


def fetch_tennis_slate(client: httpx.Client, date_str: str) -> tuple[list[CanonicalMatch], FeedHealth]:
    """Fetch daily ATP & WTA slates from ESPN's public tennis JSON."""
    matches: list[CanonicalMatch] = []
    errors: list[str] = []
    espn_date = date_str.replace("-", "")

    for tour in ("atp", "wta"):
        url = f"https://site.api.espn.com/apis/site/v2/sports/tennis/{tour}/scoreboard"
        try:
            data = _get_json(client, url, params={"dates": espn_date})
        except Exception as exc:
            errors.append(f"{tour}:{exc}")
            continue

        for event in data.get("events", []):
            tourney_name = event.get("name", f"{tour.upper()} Tour")
            for grouping in event.get("groupings") or []:
                for comp in grouping.get("competitions") or []:
                    status_state = ((comp.get("status") or {}).get("type") or {}).get("state", "pre")
                    if status_state != "pre":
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
                    kickoff = comp.get("date") or event.get("date") or f"{date_str}T00:00:00Z"

                    offers = _extract_espn_odds(comp, "tennis")
                    completeness = 0.45
                    if isinstance(p1_rank, int) and isinstance(p2_rank, int) and p1_rank < 500 and p2_rank < 500:
                        completeness += 0.30
                    if offers:
                        completeness += 0.25

                    matches.append(
                        CanonicalMatch(
                            match_key=make_match_key("tennis", kickoff, p1_name, p2_name),
                            sport="tennis",
                            league=f"{tour.upper()} - {tourney_name}",
                            kickoff_utc=kickoff,
                            home_team=p1_name,
                            away_team=p2_name,
                            home_stats={"rank": p1_rank},
                            away_stats={"rank": p2_rank},
                            context={"tour": tour.upper(), "best_of": 3},
                            offers=offers,
                            data_completeness=round(min(1.0, completeness), 2),
                        )
                    )

    status = "OK" if matches else ("FAIL" if len(errors) == 2 else "EMPTY")
    return matches, FeedHealth("espn_tennis", "tennis", status, len(matches), "; ".join(errors[:2]))


def fetch_all_slates(date_str: str | None = None) -> tuple[list[CanonicalMatch], list[FeedHealth]]:
    """Run all active Phase 1 sport adapters (Football, Basketball, Tennis)."""
    target_date = date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    all_matches: list[CanonicalMatch] = []
    health_list: list[FeedHealth] = []

    with httpx.Client(headers=headers, follow_redirects=True) as client:
        for fetcher in (fetch_football_slate, fetch_basketball_slate, fetch_tennis_slate):
            matches, health = fetcher(client, target_date)
            all_matches.extend(matches)
            health_list.append(health)

    return all_matches, health_list
