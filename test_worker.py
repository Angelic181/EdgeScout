"""Verification test suite for EdgeScout v2 + 4-source Keyless Football Scraper."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from ensemble import CorridorConfig, score_and_filter_slate
from feeds import CanonicalMatch, FeedHealth, MarketOffer
from football_scraper import (
    canon_team,
    parse_clubelo_csv,
    parse_open_matchday_fixtures_odds,
    parse_open_matchday_results,
    parse_understat_teams_html,
)
from storage import export_web_snapshot, format_telegram_digest


def test_football_scraper_parsers() -> None:
    # 1. ClubElo CSV parser + alias normalization
    clubelo_csv = (
        "Rank,Club,Country,Level,Elo,From,To\n"
        "1,Man City,ENG,1,2012.5,2026-12-28,2026-12-31\n"
        "2,Arsenal,ENG,1,1994.2,2026-12-28,2026-12-31\n"
        "15,Bayern,GER,1,1945.0,2026-12-28,2026-12-31\n"
    )
    elos = parse_clubelo_csv(clubelo_csv)
    assert elos[canon_team("Manchester City FC")] == 2012.5
    assert elos[canon_team("Arsenal")] == 1994.2
    assert elos[canon_team("FC Bayern Munich")] == 1945.0

    # 2. Understat HTML embedded teamsData JSON parser
    us_payload = json.dumps({
        "83": {
            "id": "83",
            "title": "Arsenal",
            "history": [
                {"xG": 2.4, "xGA": 0.6, "npxG": 2.1, "npxGA": 0.6, "ppda": {"att": 180, "def": 25}},
                {"xG": 2.0, "xGA": 0.8, "npxG": 1.9, "npxGA": 0.8, "ppda": {"att": 160, "def": 20}},
            ],
        }
    }).replace('"', '\\"')
    html = f"<script>var teamsData = JSON.parse('{us_payload}');</script>"
    us_data = parse_understat_teams_html(html)
    assert "arsenal" in us_data
    assert us_data["arsenal"]["xg_for"] == 2.2
    assert us_data["arsenal"]["xg_against"] == 0.7

    # 3. Open-Matchday results CSV parser (goals, xG, corners, shots, form)
    om_results = (
        "date,home,away,ft_home,ft_away,home_xg,away_xg,home_corners,away_corners,home_shots,away_shots\n"
        "2026-12-01,Arsenal,Chelsea,2,0,2.3,0.7,7,3,16,8\n"
        "2026-12-08,Arsenal,Everton,3,1,2.6,0.9,8,2,18,7\n"
        "2026-12-15,Arsenal,Fulham,2,1,2.1,0.8,6,4,15,9\n"
    )
    om_profs = parse_open_matchday_results(om_results)
    assert om_profs["arsenal"]["games_played"] == 3
    assert om_profs["arsenal"]["form"] == "WWW"
    assert om_profs["arsenal"]["corners_for"] == 7.0
    assert om_profs["arsenal"]["xg_for"] == 2.333

    # 4. Open-Matchday fixtures + odds CSV parser
    om_fix = (
        "gw,date,time,home,away,odds_home,odds_draw,odds_away,odds_over25,odds_under25,odds_btts_yes,odds_btts_no\n"
        "19,2026-12-31,19:00,Arsenal,Wolves,1.35,4.80,8.50,1.72,2.10,1.95,1.85\n"
        "19,2027-01-01,15:00,Liverpool,Leeds,1.30,5.20,9.00,1.60,2.30,1.90,1.90\n"
    )
    fx_list = parse_open_matchday_fixtures_odds(om_fix, "2026-12-31", "Premier League")
    assert len(fx_list) == 1
    assert fx_list[0]["home_team"] == "Arsenal"
    assert fx_list[0]["odds_1x2"] == (1.35, 4.80, 8.50)
    assert fx_list[0]["odds_btts"] == (1.95, 1.85)


def test_five_sport_ensembles_and_corridor() -> None:
    matches = [
        # 1. Wayward longshot (4.90) -> REJECTED
        CanonicalMatch(
            match_key="football:2026-12-31:underdog_vs_giant",
            sport="football",
            league="Premier League",
            kickoff_utc="2026-12-31T17:00:00Z",
            home_team="Underdog FC",
            away_team="Giant FC",
            home_stats={"win_pct": 0.30, "games_played": 18, "form": "LLDLL", "club_elo": 1520.0},
            away_stats={"win_pct": 0.80, "games_played": 18, "form": "WWWWW", "club_elo": 1980.0},
            offers=[MarketOffer("1x2", "Home Win", None, 4.90, opposite_odds=1.55, draw_odds=4.10)],
            data_completeness=0.95,
        ),
        # 2. Football with scraped xG + ClubElo + Corners -> QUALIFIED
        CanonicalMatch(
            match_key="football:2026-12-31:arsenal_vs_midtable",
            sport="football",
            league="Premier League",
            kickoff_utc="2026-12-31T19:00:00Z",
            home_team="Arsenal",
            away_team="Midtable FC",
            home_stats={"win_pct": 0.82, "games_played": 18, "form": "WWWWD", "xg_for": 2.35, "xg_against": 0.75, "club_elo": 1990.0},
            away_stats={"win_pct": 0.32, "games_played": 18, "form": "LLDWL", "xg_for": 0.90, "xg_against": 1.85, "club_elo": 1620.0},
            context={"expected_corners": 10.8},
            offers=[MarketOffer("double_chance", "Home or Draw (1X)", None, 1.32, opposite_odds=3.80, is_secondary=True)],
            data_completeness=0.95,
        ),
        # 3. Basketball ML -> QUALIFIED
        CanonicalMatch(
            match_key="basketball:2026-12-31:celtics_vs_wizards",
            sport="basketball",
            league="NBA",
            kickoff_utc="2026-12-31T23:00:00Z",
            home_team="Boston Celtics",
            away_team="Washington Wizards",
            home_stats={"win_pct": 0.80, "games_played": 30},
            away_stats={"win_pct": 0.22, "games_played": 30},
            offers=[MarketOffer("moneyline", "Home ML", None, 1.42, opposite_odds=3.10)],
            data_completeness=0.95,
        ),
        # 4. Tennis with Sackmann Surface Elo + Serve/Return Markov -> QUALIFIED
        CanonicalMatch(
            match_key="tennis:2026-12-31:alcaraz_vs_midtier",
            sport="tennis",
            league="ATP",
            kickoff_utc="2026-12-31T15:00:00Z",
            home_team="Carlos Alcaraz",
            away_team="Midtier Player",
            home_stats={"elo_hard": 1920.0, "serve_pct": 0.69, "return_pct": 0.42},
            away_stats={"elo_hard": 1620.0, "serve_pct": 0.62, "return_pct": 0.34},
            context={"surface": "Hard", "best_of": 3},
            offers=[MarketOffer("moneyline", "Home ML", None, 1.29, opposite_odds=3.95)],
            data_completeness=0.95,
        ),
        # 5. Ice Hockey NHL Poisson -> QUALIFIED
        CanonicalMatch(
            match_key="hockey:2026-12-31:oilers_vs_sharks",
            sport="hockey",
            league="NHL",
            kickoff_utc="2026-12-31T22:00:00Z",
            home_team="Edmonton Oilers",
            away_team="San Jose Sharks",
            home_stats={"gf_pg": 3.7, "ga_pg": 2.4, "l10_wins": 8},
            away_stats={"gf_pg": 2.2, "ga_pg": 3.6, "l10_wins": 3},
            offers=[MarketOffer("moneyline", "Home ML", None, 1.52, opposite_odds=2.65)],
            data_completeness=0.95,
        ),
        # 6. Snooker Frame-Win Markov -> QUALIFIED
        CanonicalMatch(
            match_key="snooker:2026-12-31:trump_vs_qualifier",
            sport="snooker",
            league="World Snooker Tour",
            kickoff_utc="2026-12-31T18:00:00Z",
            home_team="Judd Trump",
            away_team="Qualifier",
            home_stats={"rank": 1},
            away_stats={"rank": 35},
            context={"best_of": 9},
            offers=[MarketOffer("moneyline", "Home ML", None, 1.32, opposite_odds=3.70)],
            data_completeness=0.95,
        ),
        # 7. Suspiciously huge edge (>15% EV) -> QUARANTINED
        CanonicalMatch(
            match_key="tennis:2026-12-31:sinner_vs_stale",
            sport="tennis",
            league="ATP",
            kickoff_utc="2026-12-31T16:00:00Z",
            home_team="Jannik Sinner",
            away_team="Stale Line Opponent",
            home_stats={"elo_hard": 2050.0, "serve_pct": 0.71, "return_pct": 0.43},
            away_stats={"elo_hard": 1520.0, "serve_pct": 0.60, "return_pct": 0.33},
            context={"surface": "Hard", "best_of": 3},
            offers=[MarketOffer("moneyline", "Home ML", None, 1.85, opposite_odds=2.05)],
            data_completeness=0.95,
        ),
    ]

    qualified, quarantined = score_and_filter_slate(matches, CorridorConfig())
    sports_hit = {s.sport for s in qualified}
    assert all(s.book_odds <= 2.10 for s in qualified)
    assert all(s.p_calibrated >= 0.60 for s in qualified)
    assert {"football", "basketball", "tennis", "hockey", "snooker"}.issubset(sports_hit), f"Missing sports: {sports_hit}"
    assert len(quarantined) == 1, f"Expected 1 quarantined anomaly, got {len(quarantined)}"
    fb = next(s for s in qualified if s.sport == "football")
    assert "club_elo" in fb.dossier["engines"], f"Expected ClubElo engine in football dossier: {fb.dossier}"
    assert "ClubElo" in fb.dossier["metrics"]

    with tempfile.TemporaryDirectory() as tmp:
        out = export_web_snapshot(
            Path(tmp) / "latest.json",
            "2026-12-31",
            "morning",
            len(matches),
            qualified,
            quarantined,
            [FeedHealth("scraper", "football", "OK", 2)],
            CorridorConfig(),
        )
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["summary"]["qualified_count"] == len(qualified)

    digest = format_telegram_digest(
        "2026-12-31", "morning", len(matches), qualified, quarantined, [FeedHealth("scraper", "football", "OK", 2)]
    )
    assert "EdgeScout" in digest and "Feeds:" in digest


if __name__ == "__main__":
    test_football_scraper_parsers()
    test_five_sport_ensembles_and_corridor()
    print("ALL FOOTBALL SCRAPER & 5-SPORT V2 TESTS PASSED")
