"""Turso HTTP SQLite persistence, CLV tracking, static PWA JSON export, and Telegram alerts."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from ensemble import CorridorConfig, ScoredSelection
from feeds import FeedHealth


def _turso_arg(val: Any) -> dict[str, Any]:
    if val is None:
        return {"type": "null"}
    if isinstance(val, bool):
        return {"type": "integer", "value": "1" if val else "0"}
    if isinstance(val, int):
        return {"type": "integer", "value": str(val)}
    if isinstance(val, float):
        return {"type": "float", "value": val}
    return {"type": "text", "value": str(val)}


class TursoClient:
    """Zero-dependency HTTP Pipeline client for Turso (libSQL)."""

    def __init__(self, db_url: str, auth_token: str) -> None:
        http_url = db_url.strip().replace("libsql://", "https://").rstrip("/")
        self.pipeline_url = f"{http_url}/v2/pipeline"
        self.headers = {
            "Authorization": f"Bearer {auth_token.strip()}",
            "Content-Type": "application/json",
        }

    def execute_batch(self, statements: list[tuple[str, list[Any]]]) -> list[dict[str, Any]]:
        requests: list[dict[str, Any]] = []
        for sql, args in statements:
            stmt: dict[str, Any] = {"sql": sql}
            if args:
                stmt["args"] = [_turso_arg(a) for a in args]
            requests.append({"type": "execute", "stmt": stmt})
        requests.append({"type": "close"})

        with httpx.Client(timeout=15.0) as client:
            resp = client.post(self.pipeline_url, headers=self.headers, json={"requests": requests})
            resp.raise_for_status()
            payload = resp.json()

        results = payload.get("results", [])
        for r in results:
            if r.get("type") == "error":
                raise RuntimeError(f"Turso SQL error: {r.get('error')}")
        return results

    def init_schema(self) -> None:
        self.execute_batch(
            [
                (
                    """
                    CREATE TABLE IF NOT EXISTS selections (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        run_date TEXT NOT NULL,
                        match_key TEXT NOT NULL,
                        sport TEXT NOT NULL,
                        league TEXT NOT NULL,
                        kickoff_utc TEXT NOT NULL,
                        matchup TEXT NOT NULL,
                        market_type TEXT NOT NULL,
                        selection TEXT NOT NULL,
                        bookmaker TEXT NOT NULL,
                        open_odds REAL NOT NULL,
                        pick_odds REAL NOT NULL,
                        closing_odds REAL,
                        clv_pct REAL,
                        fair_odds REAL NOT NULL,
                        p_calibrated REAL NOT NULL,
                        edge_pct REAL NOT NULL,
                        ev_pct REAL NOT NULL,
                        vig_pct REAL NOT NULL,
                        kelly_quarter_pct REAL NOT NULL,
                        status TEXT NOT NULL,
                        rationale TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        UNIQUE(run_date, match_key, market_type, selection)
                    )
                    """,
                    [],
                ),
                (
                    """
                    CREATE TABLE IF NOT EXISTS run_logs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ran_at TEXT NOT NULL,
                        mode TEXT NOT NULL,
                        matches_scanned INTEGER NOT NULL,
                        qualified_count INTEGER NOT NULL,
                        quarantined_count INTEGER NOT NULL,
                        feed_health_json TEXT NOT NULL
                    )
                    """,
                    [],
                ),
                (
                    """
                    CREATE TABLE IF NOT EXISTS kv_config (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """,
                    [],
                ),
            ]
        )

    def get_config(self, key: str) -> str:
        results = self.execute_batch([("SELECT value FROM kv_config WHERE key = ? LIMIT 1", [key])])
        rows = (((results[0] or {}).get("response") or {}).get("result") or {}).get("rows") or []
        if not rows or not rows[0]:
            return ""
        return str((rows[0][0] or {}).get("value") or "").strip()

    def set_config(self, key: str, value: str) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        self.execute_batch(
            [
                (
                    """
                    INSERT INTO kv_config (key, value, updated_at) VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                    """,
                    [key, value, now_iso],
                )
            ]
        )

    def save_run(
        self,
        run_date: str,
        mode: str,
        matches_scanned: int,
        qualified: list[ScoredSelection],
        quarantined: list[ScoredSelection],
        health: list[FeedHealth],
    ) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        stmts: list[tuple[str, list[Any]]] = []

        for item in qualified + quarantined:
            stmts.append(
                (
                    """
                    INSERT INTO selections (
                        run_date, match_key, sport, league, kickoff_utc, matchup,
                        market_type, selection, bookmaker, open_odds, pick_odds,
                        closing_odds, clv_pct, fair_odds, p_calibrated, edge_pct,
                        ev_pct, vig_pct, kelly_quarter_pct, status, rationale, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(run_date, match_key, market_type, selection) DO UPDATE SET
                        closing_odds = excluded.pick_odds,
                        clv_pct = ROUND(((selections.pick_odds / excluded.pick_odds) - 1.0) * 100.0, 2),
                        p_calibrated = excluded.p_calibrated,
                        ev_pct = excluded.ev_pct,
                        status = excluded.status
                    """,
                    [
                        run_date,
                        item.match_key,
                        item.sport,
                        item.league,
                        item.kickoff_utc,
                        item.matchup,
                        item.market_type,
                        item.selection,
                        item.bookmaker,
                        item.book_odds,
                        item.book_odds,
                        item.fair_odds,
                        item.p_calibrated,
                        item.edge_pct,
                        item.ev_pct,
                        item.vig_pct,
                        item.kelly_quarter_pct,
                        item.status,
                        item.rationale,
                        now_iso,
                    ],
                )
            )

        stmts.append(
            (
                """
                INSERT INTO run_logs (ran_at, mode, matches_scanned, qualified_count, quarantined_count, feed_health_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    now_iso,
                    mode,
                    matches_scanned,
                    len(qualified),
                    len(quarantined),
                    json.dumps([asdict(h) for h in health]),
                ],
            )
        )
        self.execute_batch(stmts)


def export_web_snapshot(
    output_path: Path,
    run_date: str,
    mode: str,
    matches_scanned: int,
    qualified: list[ScoredSelection],
    quarantined: list[ScoredSelection],
    health: list[FeedHealth],
    cfg: CorridorConfig,
    shortlist: list[ScoredSelection] | None = None,
    full_slate: list[dict[str, Any]] | None = None,
) -> Path:
    """Export lightweight JSON payload consumed by the mobile PWA (zero exposed DB keys)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sl = shortlist or []
    fs = full_slate or []
    basis = qualified if qualified else sl
    avg_prob = round(sum(s.p_calibrated for s in basis) / len(basis) * 100.0, 1) if basis else 0.0
    avg_ev = round(sum(s.ev_pct for s in basis) / len(basis), 2) if basis else 0.0

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "run_date": run_date,
        "mode": mode,
        "corridor": {
            "min_prob_pct": round(cfg.min_calibrated_prob * 100.0, 1),
            "odds_band": f"{cfg.min_odds:.2f} - {cfg.max_odds:.2f}",
            "ev_band": f"+{cfg.min_ev * 100:.1f}% to +{cfg.max_ev_clean * 100:.1f}%",
            "max_vig_pct": cfg.max_vig_pct,
        },
        "summary": {
            "matches_scanned": matches_scanned,
            "qualified_count": len(qualified),
            "shortlist_count": len(sl),
            "full_slate_count": len(fs),
            "quarantined_count": len(quarantined),
            "avg_prob_pct": avg_prob,
            "avg_ev_pct": avg_ev,
        },
        "feed_health": [asdict(h) for h in health],
        "selections": [asdict(s) for s in qualified],
        "shortlist": [asdict(s) for s in sl],
        "full_slate": fs,
        "quarantined": [asdict(s) for s in quarantined],
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def format_telegram_digest(
    run_date: str,
    mode: str,
    matches_scanned: int,
    qualified: list[ScoredSelection],
    quarantined: list[ScoredSelection],
    health: list[FeedHealth],
    shortlist: list[ScoredSelection] | None = None,
) -> str:
    """Build a crisp, mobile-scannable Telegram HTML message with +EV picks + Daily Research Shortlist."""
    sl = shortlist or []
    lines = [
        f"<b>EdgeScout | {run_date} ({mode.upper()})</b>",
        f"Scanned: {matches_scanned} | +EV: <b>{len(qualified)}</b> | Shortlist: <b>{len(sl)}</b> | Quarantined: {len(quarantined)}",
        "",
    ]

    if qualified:
        lines.append("<b>QUALIFIED +EV PICKS</b>")
        for idx, pick in enumerate(qualified[:8], start=1):
            sport_tag = pick.sport.upper()[:4]
            lines.append(
                f"<b>{idx}. [{sport_tag} · {pick.tier}] {pick.matchup}</b>\n"
                f"   Pick: <b>{pick.selection}</b> · <b>{pick.book_odds:.2f}</b> (Fair {pick.fair_odds:.2f})\n"
                f"   P(cal): {pick.p_calibrated * 100:.1f}% | EV: +{pick.ev_pct:.1f}% | 1/4 Kelly: {pick.kelly_quarter_pct:.1f}%"
            )
        lines.append("")

    if sl:
        lines.append("<b>DAILY RESEARCH SHORTLIST (Top Model Predictions)</b>")
        for idx, pick in enumerate(sl[:6], start=1):
            sport_tag = pick.sport.upper()[:4]
            ev_sign = "+" if pick.ev_pct >= 0 else ""
            lines.append(
                f"<b>{idx}. [{sport_tag}] {pick.matchup}</b>\n"
                f"   Lean: <b>{pick.selection}</b> · <b>{pick.book_odds:.2f}</b> (Fair {pick.fair_odds:.2f})\n"
                f"   P(cal): {pick.p_calibrated * 100:.1f}% | EV: {ev_sign}{pick.ev_pct:.1f}% | {pick.rationale}"
            )
    elif not qualified:
        lines.append("No matches with verified stats + odds cleared the model filters on this sweep.")

    health_parts = [f"{h.sport[:4].upper()}:{h.status}({h.count})" for h in health]
    lines.append("")
    lines.append(f"<code>Feeds: {' | '.join(health_parts)}</code>")
    return "\n".join(lines)


def _resolve_telegram_chat_id(client: httpx.Client, token: str) -> str:
    env_cid = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if env_cid:
        return env_cid

    turso_url = os.getenv("TURSO_DATABASE_URL", "").strip()
    turso_token = os.getenv("TURSO_AUTH_TOKEN", "").strip()
    db: TursoClient | None = TursoClient(turso_url, turso_token) if (turso_url and turso_token) else None

    if db:
        try:
            db.init_schema()
            saved = db.get_config("telegram_chat_id")
            if saved:
                return saved
        except Exception:
            pass

    resp = client.get(f"https://api.telegram.org/bot{token}/getUpdates")
    resp.raise_for_status()
    for update in reversed(resp.json().get("result", [])):
        msg = update.get("message") or update.get("my_chat_member") or {}
        cid = (msg.get("chat") or {}).get("id")
        if cid is not None:
            discovered = str(cid)
            if db:
                try:
                    db.set_config("telegram_chat_id", discovered)
                except Exception:
                    pass
            return discovered
    return ""


def send_telegram_digest(message_html: str) -> bool:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        return False

    with httpx.Client(timeout=12.0) as client:
        chat_id = _resolve_telegram_chat_id(client, token)
        if not chat_id:
            return False

        url = f"https://api.telegram.org/bot{token}/sendMessage"
        resp = client.post(
            url,
            json={
                "chat_id": chat_id,
                "text": message_html,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
        )
        resp.raise_for_status()
    return True
