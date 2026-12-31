"""Verification test suite for EdgeScout v2 (5-sport multi-engine ensembles + corridor)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from ensemble import CorridorConfig, score_and_filter_slate
from feeds import CanonicalMatch, FeedHealth, MarketOffer
from storage import export_web_snapshot, format_telegram_digest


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
            home_stats={"win_pct": 0.30, "games_played": 18, "form": "LLDLL"},
            away_stats={"win_pct": 0.80, "games_played": 18, "form": "WWWWW"},
            offers=[MarketOffer("1x2", "Home Win", None, 4.90, opposite_odds=1.55, draw_odds=4.10)],
            data_completeness=0.95,
        ),
        # 2. Football Double Chance -> QUALIFIED (~+8% EV)
        CanonicalMatch(
            match_key="football:2026-12-31:arsenal_vs_midtable",
            sport="football",
            league="Premier League",
            kickoff_utc="2026-12-31T19:00:00Z",
            home_team="Arsenal",
            away_team="Midtable FC",
            home_stats={"win_pct": 0.82, "games_played": 18, "form": "WWWWD", "xg_for": 2.35},
            away_stats={"win_pct": 0.32, "games_played": 18, "form": "LLDWL", "xg_for": 0.85},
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
        # 4. Tennis with Sackmann Surface Elo + Serve/Return Markov -> QUALIFIED (~+8% EV)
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
        # 6. Snooker Frame-Win Markov -> QUALIFIED (~+9% EV)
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
    assert all(s.dossier.get("engines") for s in qualified), "Missing engine dossier!"

    with tempfile.TemporaryDirectory() as tmp:
        out = export_web_snapshot(
            Path(tmp) / "latest.json",
            "2026-12-31",
            "morning",
            len(matches),
            qualified,
            quarantined,
            [FeedHealth("nhl_api", "hockey", "OK", 1)],
            CorridorConfig(),
        )
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["summary"]["qualified_count"] == len(qualified)

    digest = format_telegram_digest(
        "2026-12-31", "morning", len(matches), qualified, quarantined, [FeedHealth("nhl_api", "hockey", "OK", 1)]
    )
    assert "EdgeScout" in digest and "Feeds:" in digest


if __name__ == "__main__":
    test_five_sport_ensembles_and_corridor()
    print("ALL 5-SPORT V2 TESTS PASSED")
