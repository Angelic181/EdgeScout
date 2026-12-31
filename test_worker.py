"""Verification test suite for EdgeScout v2 (Single-ZIP Scraper + Shortlist + Full Slate Explorer)."""

from __future__ import annotations

import io
import json
import tempfile
import zipfile
from pathlib import Path

from ensemble import CorridorConfig, build_full_slate_predictions, score_and_filter_slate
from feeds import CanonicalMatch, FeedHealth, MarketOffer
from football_scraper import (
    canon_team,
    is_senior_competition,
    parse_open_matchday_zip,
)
from storage import export_web_snapshot, format_telegram_digest


def test_single_zip_all_senior_loader() -> None:
    assert is_senior_competition("ENG_1_premier-league") is True
    assert is_senior_competition("ENG_U21_premier-league-2") is False
    assert is_senior_competition("ITA_youth_primavera") is False
    assert canon_team("Man City FC") == "manchestercity"

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "open-matchday-master/data/ENG_1_premier-league/results_2627.csv",
            "date,home,away,ft_home,ft_away,home_xg,away_xg,home_corners,away_corners\n"
            "2026-12-01,Arsenal,Chelsea,2,0,2.3,0.7,7,3\n"
            "2026-12-08,Arsenal,Everton,3,1,2.6,0.9,8,2\n"
            "2026-12-15,Arsenal,Fulham,2,1,2.1,0.8,6,4\n",
        )
        zf.writestr(
            "open-matchday-master/data/ENG_1_premier-league/odds_fixtures_2627.csv",
            "gw,date,time,home,away,odds_home,odds_draw,odds_away\n"
            "19,2026-12-31,19:00,Arsenal,Wolves,1.35,4.80,8.50\n",
        )
        # Youth folder should be ignored automatically
        zf.writestr(
            "open-matchday-master/data/ENG_U21_youth-league/results_2627.csv",
            "date,home,away,ft_home,ft_away\n2026-12-01,Youth A,Youth B,4,0\n",
        )

    profs, fxs, leagues_loaded = parse_open_matchday_zip(buf.getvalue(), "2026-12-31")
    assert leagues_loaded == 1
    assert "arsenal" in profs and profs["arsenal"]["club_elo"] > 1530.0
    assert "youtha" not in profs
    assert len(fxs) == 1 and fxs[0]["odds_1x2"] == (1.35, 4.80, 8.50)


def test_five_sport_ensembles_shortlist_and_full_slate() -> None:
    matches = [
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
        # Football match with stats and ZERO bookmaker offers (must appear in Full Slate)
        CanonicalMatch(
            match_key="football:2026-12-31:benfica_vs_braga",
            sport="football",
            league="Primeira Liga",
            kickoff_utc="2026-12-31T20:30:00Z",
            home_team="Benfica",
            away_team="Braga",
            home_stats={"win_pct": 0.78, "games_played": 16, "form": "WWWDW", "xg_for": 2.20, "xg_against": 0.85, "club_elo": 1640.0},
            away_stats={"win_pct": 0.50, "games_played": 16, "form": "WDLLW", "xg_for": 1.30, "xg_against": 1.35, "club_elo": 1520.0},
            offers=[],
            data_completeness=0.80,
        ),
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
    assert {"football", "basketball", "tennis", "hockey", "snooker"}.issubset(sports_hit)
    assert len(quarantined) == 1
    assert len(shortlist) == 1

    full_slate = build_full_slate_predictions(matches)
    assert len(full_slate) == len(matches)
    benfica_row = next(r for r in full_slate if r["match_key"] == "football:2026-12-31:benfica_vs_braga")
    assert benfica_row["book_odds"] is None
    assert benfica_row["home_pct"] > benfica_row["away_pct"]
    assert 0.0 < benfica_row["draw_pct"] < 50.0
    assert 0.0 < benfica_row["o25_pct"] < 100.0
    assert 0.0 < benfica_row["btts_pct"] < 100.0
    assert benfica_row["top_lean"]
    assert full_slate[0]["top_prob_pct"] >= full_slate[-1]["top_prob_pct"]

    with tempfile.TemporaryDirectory() as tmp:
        out = export_web_snapshot(
            Path(tmp) / "latest.json",
            "2026-12-31",
            "morning",
            len(matches),
            qualified,
            quarantined,
            [FeedHealth("scraper", "football", "OK", 3)],
            CorridorConfig(),
            shortlist=shortlist,
            full_slate=full_slate,
        )
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["summary"]["shortlist_count"] == 1
        assert data["summary"]["full_slate_count"] == len(matches)
        assert len(data["full_slate"]) == len(matches)

    digest = format_telegram_digest(
        "2026-12-31", "morning", len(matches), qualified, quarantined, [FeedHealth("scraper", "football", "OK", 3)], shortlist=shortlist
    )
    assert "DAILY RESEARCH SHORTLIST" in digest and " @ " not in digest


if __name__ == "__main__":
    test_single_zip_all_senior_loader()
    test_five_sport_ensembles_shortlist_and_full_slate()
    print("ALL FULL SLATE + SINGLE-ZIP TESTS PASSED")
