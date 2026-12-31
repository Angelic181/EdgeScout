"""Verification test suite for EdgeScout v2 (36-league in-memory Elo scraper + Daily Research Shortlist)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from ensemble import CorridorConfig, score_and_filter_slate
from feeds import CanonicalMatch, FeedHealth, MarketOffer
from football_scraper import (
    canon_team,
    parse_open_matchday_fixtures_odds,
    parse_open_matchday_results,
)
from storage import export_web_snapshot, format_telegram_digest


def test_football_scraper_in_memory_elo() -> None:
    om_results = (
        "date,home,away,ft_home,ft_away,home_xg,away_xg,home_corners,away_corners,home_shots,away_shots\n"
        "2026-12-01,Arsenal,Chelsea,2,0,2.3,0.7,7,3,16,8\n"
        "2026-12-08,Arsenal,Everton,3,1,2.6,0.9,8,2,18,7\n"
        "2026-12-15,Arsenal,Fulham,2,1,2.1,0.8,6,4,15,9\n"
    )
    om_profs = parse_open_matchday_results(om_results)
    assert om_profs["arsenal"]["games_played"] == 3
    assert om_profs["arsenal"]["form"] == "WWW"
    assert om_profs["arsenal"]["club_elo"] > 1530.0
    assert om_profs["arsenal"]["corners_for"] == 7.0
    assert om_profs["arsenal"]["xg_for"] == 2.333

    om_fix = (
        "gw,date,time,home,away,odds_home,odds_draw,odds_away,odds_over25,odds_under25,odds_btts_yes,odds_btts_no\n"
        "19,2026-12-31,19:00,Arsenal,Wolves,1.35,4.80,8.50,1.72,2.10,1.95,1.85\n"
        "19,2027-01-01,15:00,Liverpool,Leeds,1.30,5.20,9.00,1.60,2.30,1.90,1.90\n"
    )
    fx_list = parse_open_matchday_fixtures_odds(om_fix, "2026-12-31", "Premier League")
    assert len(fx_list) == 1
    assert canon_team("Man City FC") == "manchestercity"
    assert fx_list[0]["odds_1x2"] == (1.35, 4.80, 8.50)


def test_five_sport_ensembles_and_shortlist() -> None:
    matches = [
        # 1. Wayward longshot (4.90) -> REJECTED from both Qualified and Shortlist
        CanonicalMatch(
            match_key="football:2026-12-31:underdog_vs_giant",
            sport="football",
            league="Premier League",
            kickoff_utc="2026-12-31T17:00:00Z",
            home_team="Underdog FC",
            away_team="Giant FC",
            home_stats={"win_pct": 0.30, "games_played": 18, "form": "LLDLL", "club_elo": 1420.0},
            away_stats={"win_pct": 0.80, "games_played": 18, "form": "WWWWW", "club_elo": 1680.0},
            offers=[MarketOffer("1x2", "Home Win", None, 4.90, opposite_odds=1.55, draw_odds=4.10)],
            data_completeness=0.95,
        ),
        # 2. Football Double Chance -> QUALIFIED
        CanonicalMatch(
            match_key="football:2026-12-31:arsenal_vs_midtable",
            sport="football",
            league="Premier League",
            kickoff_utc="2026-12-31T19:00:00Z",
            home_team="Arsenal",
            away_team="Midtable FC",
            home_stats={"win_pct": 0.82, "games_played": 18, "form": "WWWWD", "xg_for": 2.35, "xg_against": 0.75, "club_elo": 1680.0},
            away_stats={"win_pct": 0.32, "games_played": 18, "form": "LLDWL", "xg_for": 0.90, "xg_against": 1.85, "club_elo": 1410.0},
            context={"expected_corners": 10.8},
            offers=[MarketOffer("double_chance", "Home or Draw (1X)", None, 1.32, opposite_odds=3.80, is_secondary=True)],
            data_completeness=0.95,
        ),
        # 3. Tightly priced high-confidence favorite -> DAILY SHORTLIST (EV ~ -1%, P_cal >= 70%)
        CanonicalMatch(
            match_key="basketball:2026-12-31:nuggets_vs_nets",
            sport="basketball",
            league="NBA",
            kickoff_utc="2026-12-31T21:00:00Z",
            home_team="Denver Nuggets",
            away_team="Brooklyn Nets",
            home_stats={"win_pct": 0.68, "games_played": 30},
            away_stats={"win_pct": 0.40, "games_played": 30},
            offers=[MarketOffer("moneyline", "Home ML", None, 1.30, opposite_odds=3.60)],
            data_completeness=0.95,
        ),
        # 4. Basketball ML -> QUALIFIED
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
        # 5. Tennis with Sackmann Surface Elo + Serve/Return Markov -> QUALIFIED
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
        # 6. Ice Hockey NHL Poisson -> QUALIFIED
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
        # 7. Snooker Frame-Win Markov -> QUALIFIED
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
        # 8. Suspiciously huge edge (>15% EV) -> QUARANTINED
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

    qualified, quarantined, shortlist = score_and_filter_slate(matches, CorridorConfig())
    sports_hit = {s.sport for s in qualified}
    assert all(s.book_odds <= 2.10 for s in qualified)
    assert all(s.p_calibrated >= 0.60 for s in qualified)
    assert {"football", "basketball", "tennis", "hockey", "snooker"}.issubset(sports_hit), f"Missing sports: {sports_hit}"
    assert len(quarantined) == 1
    assert len(shortlist) == 1 and shortlist[0].matchup == "Denver Nuggets vs Brooklyn Nets"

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
            shortlist=shortlist,
        )
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["summary"]["qualified_count"] == len(qualified)
        assert data["summary"]["shortlist_count"] == len(shortlist)

    digest = format_telegram_digest(
        "2026-12-31", "morning", len(matches), qualified, quarantined, [FeedHealth("scraper", "football", "OK", 2)], shortlist=shortlist
    )
    assert "DAILY RESEARCH SHORTLIST" in digest
    assert " @ " not in digest


if __name__ == "__main__":
    test_football_scraper_in_memory_elo()
    test_five_sport_ensembles_and_shortlist()
    print("ALL DAILY PREDICTIONS & 36-LEAGUE SCRAPER TESTS PASSED")
