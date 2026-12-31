"""Verification tests for EdgeScout feeds, ensembles, corridor filters, and storage."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from ensemble import CorridorConfig, devig_offer, score_and_filter_slate
from feeds import CanonicalMatch, FeedHealth, MarketOffer, american_to_decimal, normalize_name
from storage import export_web_snapshot, format_telegram_digest


def test_corridor_kills_wayward_longshots_and_quarantines_stale_edges() -> None:
    matches = [
        # 1. Wayward longshot (odds 4.90) -> MUST be rejected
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
        # 2. Genuine High-Probability +EV Double Chance selection -> MUST qualify
        CanonicalMatch(
            match_key="football:2026-12-31:arsenal_vs_midtable",
            sport="football",
            league="Premier League",
            kickoff_utc="2026-12-31T19:00:00Z",
            home_team="Arsenal",
            away_team="Midtable FC",
            home_stats={"win_pct": 0.82, "games_played": 18, "form": "WWWWD"},
            away_stats={"win_pct": 0.32, "games_played": 18, "form": "LLDWL"},
            offers=[
                MarketOffer("double_chance", "Home or Draw (1X)", None, 1.44, opposite_odds=3.10, is_secondary=True),
                MarketOffer("dnb", "Home DNB (AH 0.0)", 0.0, 1.50, opposite_odds=2.75, is_secondary=True),
            ],
            data_completeness=0.95,
        ),
        # 3. NBA high-probability moneyline -> MUST qualify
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
        # 4. Tennis suspiciously huge edge (>14% EV) -> MUST quarantine, not auto-pick
        CanonicalMatch(
            match_key="tennis:2026-12-31:sinner_vs_qualifier",
            sport="tennis",
            league="ATP",
            kickoff_utc="2026-12-31T15:00:00Z",
            home_team="Jannik Sinner",
            away_team="Qualifier",
            home_stats={"rank": 1},
            away_stats={"rank": 220},
            offers=[MarketOffer("moneyline", "Home ML", None, 1.95, opposite_odds=1.95)],
            data_completeness=0.95,
        ),
    ]

    qualified, quarantined = score_and_filter_slate(matches, CorridorConfig())

    assert all(s.book_odds <= 2.15 for s in qualified), "Longshot leaked into qualified!"
    assert all(s.p_calibrated >= 0.60 for s in qualified), "Low-prob pick leaked!"
    assert len(qualified) >= 2, f"Expected >=2 qualified picks, got {len(qualified)}"
    assert len(quarantined) == 1, f"Expected 1 quarantined anomaly, got {len(quarantined)}"
    assert quarantined[0].sport == "tennis"

    # Verify JSON export and Telegram digest formatting
    with tempfile.TemporaryDirectory() as tmp:
        out = export_web_snapshot(
            Path(tmp) / "latest.json",
            "2026-12-31",
            "morning",
            len(matches),
            qualified,
            quarantined,
            [FeedHealth("espn_soccer", "football", "OK", 2)],
            CorridorConfig(),
        )
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["summary"]["qualified_count"] == len(qualified)

    digest = format_telegram_digest(
        "2026-12-31", "morning", len(matches), qualified, quarantined, [FeedHealth("espn_soccer", "football", "OK", 2)]
    )
    assert "EdgeScout" in digest and "Feeds:" in digest


def test_helpers() -> None:
    assert normalize_name("Manchester United FC") == "manchester"
    assert american_to_decimal(-150) == 1.6667
    assert american_to_decimal("+150") == 2.5
    p, vig = devig_offer(MarketOffer("moneyline", "Home", None, 1.91, opposite_odds=1.91))
    assert abs(p - 0.5) < 1e-6 and 4.5 < vig < 5.0


if __name__ == "__main__":
    test_helpers()
    test_corridor_kills_wayward_longshots_and_quarantines_stale_edges()
    print("ALL TESTS PASSED")
