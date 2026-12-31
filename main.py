"""EdgeScout CLI & GitHub Actions entrypoint."""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timezone
from pathlib import Path

from ensemble import CorridorConfig, build_full_slate_predictions, score_and_filter_slate
from feeds import fetch_all_slates
from storage import (
    TursoClient,
    export_web_snapshot,
    format_telegram_digest,
    send_telegram_digest,
)


def run_sweep(mode: str, date_str: str | None = None, dry_run: bool = False) -> dict[str, int]:
    run_date = date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    cfg = CorridorConfig(
        min_calibrated_prob=float(os.getenv("MIN_CAL_PROB", "0.60")),
        min_odds=float(os.getenv("MIN_ODDS", "1.25")),
        max_odds=float(os.getenv("MAX_ODDS", "2.10")),
        min_ev=float(os.getenv("MIN_EV", "0.025")),
        max_ev_clean=float(os.getenv("MAX_EV_CLEAN", "0.15")),
        max_vig_pct=float(os.getenv("MAX_VIG_PCT", "8.5")),
    )

    matches, health = fetch_all_slates(run_date)
    feed_summary = " | ".join(f"{h.sport.upper()}({h.source}): {h.status} ({h.count})" for h in health)
    print(f"[Feeds] Scanned {len(matches)} total matches — {feed_summary}")

    qualified, quarantined, shortlist = score_and_filter_slate(matches, cfg)
    full_slate = build_full_slate_predictions(matches)
    print(
        f"[Ensemble] Qualified: {len(qualified)} | Shortlist: {len(shortlist)} | "
        f"Full Slate: {len(full_slate)} | Quarantined: {len(quarantined)}"
    )

    out_path = Path(__file__).parent / "web" / "data" / "latest.json"
    export_web_snapshot(
        out_path,
        run_date,
        mode,
        len(matches),
        qualified,
        quarantined,
        health,
        cfg,
        shortlist=shortlist,
        full_slate=full_slate,
    )

    turso_url = os.getenv("TURSO_DATABASE_URL", "").strip()
    turso_token = os.getenv("TURSO_AUTH_TOKEN", "").strip()
    if not dry_run and turso_url and turso_token:
        db = TursoClient(turso_url, turso_token)
        db.init_schema()
        db.save_run(run_date, mode, len(matches), qualified, quarantined, health)
        print(f"[Turso] Saved {len(qualified)} qualified, {len(quarantined)} quarantined picks.")
    else:
        print("[Turso] Skipped (dry-run or credentials not configured).")

    digest = format_telegram_digest(run_date, mode, len(matches), qualified, quarantined, health, shortlist=shortlist)
    if not dry_run and send_telegram_digest(digest):
        print("[Telegram] Digest sent.")
    else:
        print("[Telegram] Skipped (dry-run or bot secrets not configured).")
        print("\n--- PREVIEW DIGEST ---\n" + digest + "\n----------------------")

    return {
        "scanned": len(matches),
        "qualified": len(qualified),
        "shortlist": len(shortlist),
        "full_slate": len(full_slate),
        "quarantined": len(quarantined),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="EdgeScout Daily Market Scanner")
    parser.add_argument("--mode", choices=["morning", "prematch", "dry-run"], default="morning")
    parser.add_argument("--date", default=None, help="UTC date YYYY-MM-DD (default: today)")
    args = parser.parse_args()
    run_sweep(mode=args.mode, date_str=args.date, dry_run=(args.mode == "dry-run"))


if __name__ == "__main__":
    main()
