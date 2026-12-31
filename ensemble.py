"""Industry-standard 5-sport multi-engine ensembles, probability calibration, +EV Corridor, Shortlist & Full Slate."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.stats import binom, nbinom, norm, poisson

from feeds import CanonicalMatch, MarketOffer


@dataclass(frozen=True)
class CorridorConfig:
    min_calibrated_prob: float = 0.60   # Kills low-hit-rate longshots
    min_odds: float = 1.25              # Avoids dead-value micro-odds
    max_odds: float = 2.10              # Keeps picks in high-hit-rate corridor
    min_ev: float = 0.025               # +2.5% genuine edge floor for QUALIFIED
    max_ev_clean: float = 0.15          # >15% edge flagged as stale/news quarantine
    max_vig_pct: float = 8.5            # Rejects high-vig exotic traps
    min_completeness: float = 0.65      # Rejects matches missing stats/odds inputs
    market_prior_weight: float = 0.50   # Log-odds pooling weight on sharp market prior
    shortlist_min_prob: float = 0.58
    shortlist_min_odds: float = 1.20
    shortlist_max_odds: float = 2.15
    shortlist_min_ev: float = -0.035
    shortlist_max_items: int = 8


@dataclass
class ScoredSelection:
    match_key: str
    sport: str
    league: str
    kickoff_utc: str
    matchup: str
    market_type: str
    selection: str
    bookmaker: str
    book_odds: float
    fair_odds: float
    p_model_raw: float
    p_market: float
    p_calibrated: float
    edge_pct: float
    ev_pct: float
    vig_pct: float
    kelly_quarter_pct: float
    data_completeness: float
    tier: str    # "BANKER" | "SOLID" | "VALUE" | "SHORTLIST"
    status: str  # "QUALIFIED" | "SHORTLIST" | "QUARANTINED"
    rationale: str
    dossier: dict[str, Any] = field(default_factory=dict)


def _logit(p: float) -> float:
    p_c = min(max(p, 1e-5), 1.0 - 1e-5)
    return math.log(p_c / (1.0 - p_c))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def log_odds_pool(probs_and_weights: list[tuple[float, float]]) -> float:
    total_w = sum(w for _, w in probs_and_weights)
    if total_w <= 0:
        return 0.5
    blended = sum(w * _logit(p) for p, w in probs_and_weights) / total_w
    return round(_sigmoid(blended), 4)


def devig_offer(offer: MarketOffer) -> tuple[float, float]:
    p_sel = 1.0 / offer.odds
    if offer.draw_odds and offer.opposite_odds:
        total_imp = p_sel + (1.0 / offer.opposite_odds) + (1.0 / offer.draw_odds)
    elif offer.opposite_odds:
        total_imp = p_sel + (1.0 / offer.opposite_odds)
    else:
        return min(0.95, p_sel / 1.055), 5.5
    vig_pct = max(0.0, (total_imp - 1.0) * 100.0)
    return min(0.98, p_sel / total_imp), round(vig_pct, 2)


def _dixon_coles_grid(lam_h: float, lam_a: float, rho: float = -0.06, max_goals: int = 9) -> np.ndarray:
    h_p = poisson.pmf(np.arange(max_goals + 1), lam_h)
    a_p = poisson.pmf(np.arange(max_goals + 1), lam_a)
    grid = np.outer(h_p, a_p)
    grid[0, 0] *= max(0.0, 1.0 - lam_h * lam_a * rho)
    grid[0, 1] *= max(0.0, 1.0 + lam_h * rho)
    grid[1, 0] *= max(0.0, 1.0 + lam_a * rho)
    grid[1, 1] *= max(0.0, 1.0 - rho)
    total = float(grid.sum())
    return grid / total if total > 0 else grid


def _form_score(form_str: str) -> float:
    if not form_str:
        return 0.5
    pts = {"W": 1.0, "D": 0.45, "L": 0.0}
    vals = [pts[ch] for ch in form_str.upper() if ch in pts]
    return sum(vals) / len(vals) if vals else 0.5


def _tennis_game_hold_prob(p_point: float) -> float:
    p = min(max(p_point, 0.35), 0.88)
    q = 1.0 - p
    p_before_deuce = (p**4) * (1.0 + 4.0 * q + 10.0 * (q**2))
    p_deuce = 20.0 * (p**3) * (q**3)
    p_win_deuce = (p**2) / max(1e-6, (p**2 + q**2))
    return p_before_deuce + p_deuce * p_win_deuce


def _tennis_set_win_prob(hold_a: float, hold_b: float) -> float:
    memo: dict[tuple[int, int, bool], float] = {}
    p_tb = hold_a / max(1e-6, hold_a + hold_b)

    def dp(ga: int, gb: int, a_serves: bool) -> float:
        if ga >= 6 and ga - gb >= 2:
            return 1.0
        if gb >= 6 and gb - ga >= 2:
            return 0.0
        if ga == 6 and gb == 6:
            return p_tb
        key = (ga, gb, a_serves)
        if key in memo:
            return memo[key]
        p_a_wins_game = hold_a if a_serves else (1.0 - hold_b)
        res = p_a_wins_game * dp(ga + 1, gb, not a_serves) + (1.0 - p_a_wins_game) * dp(ga, gb + 1, not a_serves)
        memo[key] = res
        return res

    return 0.5 * dp(0, 0, True) + 0.5 * dp(0, 0, False)


def _compute_football_model(match: CanonicalMatch) -> dict[str, Any] | None:
    hs, a_s = match.home_stats, match.away_stats
    h_wr, a_wr = hs.get("win_pct"), a_s.get("win_pct")
    h_elo, a_elo = hs.get("club_elo"), a_s.get("club_elo")
    h_xg_f, h_xg_a = hs.get("xg_for"), hs.get("xg_against")
    a_xg_f, a_xg_a = a_s.get("xg_for"), a_s.get("xg_against")
    h_gf, h_ga = hs.get("gf_pg"), hs.get("ga_pg")
    a_gf, a_ga = a_s.get("gf_pg"), a_s.get("ga_pg")

    has_xg = isinstance(h_xg_f, (int, float)) and isinstance(a_xg_f, (int, float))
    has_goals = all(isinstance(v, (int, float)) for v in (h_gf, h_ga, a_gf, a_ga))
    has_elo = isinstance(h_elo, (int, float)) and isinstance(a_elo, (int, float))
    has_wr = h_wr is not None and a_wr is not None

    if not (has_xg or has_goals or has_elo or has_wr):
        return None

    h_form = _form_score(hs.get("form", ""))
    a_form = _form_score(a_s.get("form", ""))
    diff = ((0.65 * h_wr + 0.35 * h_form) - (0.65 * a_wr + 0.35 * a_form)) if has_wr else (
        ((h_elo - a_elo) / 400.0) if has_elo else 0.0
    )

    if has_xg and isinstance(h_xg_a, (int, float)) and isinstance(a_xg_a, (int, float)):
        xg_lam_h = 0.5 * (float(h_xg_f) + float(a_xg_a)) * 1.07
        xg_lam_a = 0.5 * (float(a_xg_f) + float(h_xg_a)) * 0.93
        if has_goals:
            g_lam_h = 0.5 * (float(h_gf) + float(a_ga)) * 1.07
            g_lam_a = 0.5 * (float(a_gf) + float(h_ga)) * 0.93
            lam_h = 0.65 * xg_lam_h + 0.35 * g_lam_h
            lam_a = 0.65 * xg_lam_a + 0.35 * g_lam_a
        else:
            lam_h, lam_a = xg_lam_h, xg_lam_a
    elif has_xg:
        lam_h, lam_a = float(h_xg_f), float(a_xg_f)
    elif has_goals:
        lam_h = 0.5 * (float(h_gf) + float(a_ga)) * 1.07
        lam_a = 0.5 * (float(a_gf) + float(h_ga)) * 0.93
    else:
        lam_h = 1.48 + 0.95 * diff
        lam_a = 1.15 - 0.85 * diff

    lam_h = max(0.45, min(3.20, lam_h))
    lam_a = max(0.35, min(2.80, lam_a))

    grid = _dixon_coles_grid(lam_h, lam_a)
    p_home_dc = float(np.tril(grid, k=-1).sum())
    p_draw_dc = float(np.trace(grid))
    p_away_dc = float(np.triu(grid, k=1).sum())

    if has_elo:
        p_elo_home = 1.0 / (1.0 + 10.0 ** ((float(a_elo) - (float(h_elo) + 65.0)) / 400.0))
        elo_key = "club_elo"
    else:
        p_elo_home = _sigmoid(1.85 * diff + 0.28)
        elo_key = "elo_form"

    draw_share = max(0.14, 0.27 * math.exp(-3.0 * ((p_elo_home - 0.5) ** 2)))
    p_elo_h3 = p_elo_home * (1.0 - draw_share)
    p_elo_a3 = (1.0 - p_elo_home) * (1.0 - draw_share)

    p_home = log_odds_pool([(p_home_dc, 0.60), (p_elo_h3, 0.40)])
    p_away = log_odds_pool([(p_away_dc, 0.60), (p_elo_a3, 0.40)])
    p_draw = max(0.05, 1.0 - p_home - p_away)
    norm_tot = p_home + p_draw + p_away
    p_home, p_draw, p_away = p_home / norm_tot, p_draw / norm_tot, p_away / norm_tot

    goals_mat = np.add.outer(np.arange(grid.shape[0]), np.arange(grid.shape[1]))
    p_o25 = float(grid[goals_mat > 2.5].sum())
    p_btts = float(1.0 - grid[0, :].sum() - grid[:, 0].sum() + grid[0, 0])

    metric_parts = [f"xG {lam_h:.2f}-{lam_a:.2f}"]
    if has_elo:
        metric_parts.append(f"ClubElo {h_elo:.0f} vs {a_elo:.0f}")
    if "expected_corners" in match.context:
        metric_parts.append(f"Exp Corners {match.context['expected_corners']:.1f}")
    metric_parts.append(f"Form H:{hs.get('form') or '-'} A:{a_s.get('form') or '-'}")

    return {
        "grid": grid,
        "lam_h": lam_h,
        "lam_a": lam_a,
        "p_home_dc": p_home_dc,
        "p_draw_dc": p_draw_dc,
        "p_away_dc": p_away_dc,
        "p_elo_home": p_elo_home,
        "p_elo_h3": p_elo_h3,
        "p_elo_a3": p_elo_a3,
        "draw_share": draw_share,
        "elo_key": elo_key,
        "p_home": p_home,
        "p_draw": p_draw,
        "p_away": p_away,
        "p_o25": p_o25,
        "p_btts": p_btts,
        "metric_parts": metric_parts,
    }


def _score_football(match: CanonicalMatch, offer: MarketOffer) -> tuple[float | None, str, dict[str, Any]]:
    fm = _compute_football_model(match)
    if not fm:
        return None, "", {}

    grid = fm["grid"]
    p_home_dc, p_draw_dc, p_away_dc = fm["p_home_dc"], fm["p_draw_dc"], fm["p_away_dc"]
    p_elo_home, p_elo_h3, p_elo_a3, draw_share = fm["p_elo_home"], fm["p_elo_h3"], fm["p_elo_a3"], fm["draw_share"]
    elo_key = fm["elo_key"]
    p_elo_dc_1x = min(0.96, p_elo_h3 + draw_share)
    p_elo_dc_x2 = min(0.96, p_elo_a3 + draw_share)

    mtype = offer.market_type
    sel = offer.selection.lower()
    engines: dict[str, float] = {}

    if mtype == "1x2":
        p_dc = p_home_dc if "home" in sel else p_away_dc
        p_el = p_elo_h3 if "home" in sel else p_elo_a3
        p = log_odds_pool([(p_dc, 0.60), (p_el, 0.40)])
        engines = {"dixon_coles": round(p_dc * 100, 1), elo_key: round(p_el * 100, 1)}
    elif mtype == "double_chance":
        is_h = "home" in sel or "1x" in sel
        p_dc = (p_home_dc + p_draw_dc) if is_h else (p_away_dc + p_draw_dc)
        p_el = p_elo_dc_1x if is_h else p_elo_dc_x2
        p = log_odds_pool([(p_dc, 0.60), (p_el, 0.40)])
        engines = {"dixon_coles": round(p_dc * 100, 1), elo_key: round(p_el * 100, 1)}
    elif mtype == "dnb":
        p_dc = (p_home_dc / max(1e-6, p_home_dc + p_away_dc)) if "home" in sel else (p_away_dc / max(1e-6, p_home_dc + p_away_dc))
        p_el = p_elo_home if "home" in sel else (1.0 - p_elo_home)
        p = log_odds_pool([(p_dc, 0.60), (p_el, 0.40)])
        engines = {"dixon_coles": round(p_dc * 100, 1), elo_key: round(p_el * 100, 1)}
    elif mtype == "total" and offer.line is not None:
        goals_mat = np.add.outer(np.arange(grid.shape[0]), np.arange(grid.shape[1]))
        p = float(grid[goals_mat > offer.line].sum()) if "over" in sel else float(grid[goals_mat < offer.line].sum())
        engines = {"dixon_coles_totals": round(p * 100, 1)}
    elif mtype == "btts":
        p = fm["p_btts"] if "yes" in sel else (1.0 - fm["p_btts"])
        engines = {"dixon_coles_btts": round(p * 100, 1)}
    elif mtype in ("corners", "shots") and offer.line is not None:
        mean_val = float(match.context.get(f"expected_{mtype}", 9.5 if mtype == "corners" else 23.0))
        r_disp = 6.0 if mtype == "corners" else 10.0
        p_nb = r_disp / (r_disp + mean_val)
        p = float(1.0 - nbinom.cdf(math.floor(offer.line), r_disp, p_nb)) if "over" in sel else float(nbinom.cdf(math.floor(offer.line), r_disp, p_nb))
        engines = {"neg_binomial": round(p * 100, 1)}
    else:
        return None, "", {}

    dossier = {"engines": engines, "metrics": " | ".join(fm["metric_parts"])}
    return p, f"Football Ensemble ({fm['metric_parts'][0]})", dossier


def _score_basketball(match: CanonicalMatch, offer: MarketOffer) -> tuple[float | None, str, dict[str, Any]]:
    h_wr = match.home_stats.get("win_pct")
    a_wr = match.away_stats.get("win_pct")
    if h_wr is None or a_wr is None:
        return None, "", {}

    exp_margin = 2.6 + (h_wr - a_wr) * 18.0
    sigma_margin = 11.5
    p_log_home = _sigmoid(2.9 * (h_wr - a_wr) + 0.32)

    mtype = offer.market_type
    sel = offer.selection.lower()
    if mtype == "moneyline":
        p_norm = float(norm.cdf(exp_margin / sigma_margin))
        p_n = p_norm if "home" in sel else (1.0 - p_norm)
        p_l = p_log_home if "home" in sel else (1.0 - p_log_home)
        p = log_odds_pool([(p_n, 0.65), (p_l, 0.35)])
        dossier = {"engines": {"margin_normal": round(p_n * 100, 1), "power_logit": round(p_l * 100, 1)}, "metrics": f"Proj Margin {exp_margin:+.1f} pts | Win% {h_wr*100:.0f}% vs {a_wr*100:.0f}%"}
        return p, f"Hoops Ensemble (Proj {exp_margin:+.1f} pts)", dossier
    if mtype == "spread" and offer.line is not None:
        p = float(1.0 - norm.cdf((-offer.line - exp_margin) / sigma_margin)) if "home" in sel else float(norm.cdf((offer.line - exp_margin) / sigma_margin))
        dossier = {"engines": {"margin_normal": round(p * 100, 1)}, "metrics": f"Proj Margin {exp_margin:+.1f} vs Line {offer.line:+.1f}"}
        return p, f"Hoops Spread Model ({exp_margin:+.1f} vs {offer.line:+.1f})", dossier
    return None, "", {}


def _score_tennis(match: CanonicalMatch, offer: MarketOffer) -> tuple[float | None, str, dict[str, Any]]:
    surface = str(match.context.get("surface", "Hard")).lower()
    s_key = f"elo_{surface}" if surface in ("hard", "clay", "grass") else "elo_hard"
    e1 = match.home_stats.get(s_key) or match.home_stats.get("elo_all")
    e2 = match.away_stats.get(s_key) or match.away_stats.get("elo_all")

    r1 = match.home_stats.get("rank")
    r2 = match.away_stats.get("rank")
    engines: dict[str, float] = {}
    pool_inputs: list[tuple[float, float]] = []

    if isinstance(e1, (int, float)) and isinstance(e2, (int, float)):
        p_elo_1 = 1.0 / (1.0 + 10.0 ** ((e2 - e1) / 400.0))
        engines[f"elo_{surface}"] = round(p_elo_1 * 100, 1)
        pool_inputs.append((p_elo_1, 0.50))
    elif isinstance(r1, int) and isinstance(r2, int) and r1 > 0 and r2 > 0:
        p_rk_1 = _sigmoid(0.82 * (math.log(r2 + 2.0) - math.log(r1 + 2.0)))
        engines["log_rank"] = round(p_rk_1 * 100, 1)
        pool_inputs.append((p_rk_1, 0.45))

    sv1, rt1 = match.home_stats.get("serve_pct"), match.home_stats.get("return_pct")
    sv2, rt2 = match.away_stats.get("serve_pct"), match.away_stats.get("return_pct")
    p_set_1: float | None = None
    if all(isinstance(v, float) for v in (sv1, rt1, sv2, rt2)):
        tour_avg_ret = 0.36
        p_pt_a = min(0.85, max(0.40, sv1 - (rt2 - tour_avg_ret)))
        p_pt_b = min(0.85, max(0.40, sv2 - (rt1 - tour_avg_ret)))
        hold_a = _tennis_game_hold_prob(p_pt_a)
        hold_b = _tennis_game_hold_prob(p_pt_b)
        p_set_1 = _tennis_set_win_prob(hold_a, hold_b)
        p_markov_1 = (p_set_1**2) * (1.0 + 2.0 * (1.0 - p_set_1))
        engines["hold_break_markov"] = round(p_markov_1 * 100, 1)
        pool_inputs.append((p_markov_1, 0.50))

    if not pool_inputs:
        return None, "", {}

    p1_match = log_odds_pool(pool_inputs)
    sel = offer.selection.lower()
    if offer.market_type == "moneyline":
        p = p1_match if "home" in sel else (1.0 - p1_match)
    elif offer.market_type == "set_handicap" and offer.line == 1.5:
        ps = p_set_1 if p_set_1 is not None else (0.5 + 0.72 * (p1_match - 0.5))
        p = (1.0 - (1.0 - ps) ** 2) if "home" in sel else (1.0 - ps**2)
    else:
        return None, "", {}

    elo_txt = f"Elo({surface.title()}) {e1:.0f} vs {e2:.0f}" if (e1 and e2) else f"Rank #{r1} vs #{r2}"
    dossier = {"engines": engines, "metrics": elo_txt}
    return p, f"Tennis Ensemble ({elo_txt})", dossier


def _score_hockey(match: CanonicalMatch, offer: MarketOffer) -> tuple[float | None, str, dict[str, Any]]:
    h_gf, h_ga = match.home_stats.get("gf_pg"), match.home_stats.get("ga_pg")
    a_gf, a_ga = match.away_stats.get("gf_pg"), match.away_stats.get("ga_pg")
    if not all(isinstance(v, (int, float)) for v in (h_gf, h_ga, a_gf, a_ga)):
        return None, "", {}

    lam_h = max(1.6, min(4.8, 0.5 * (h_gf + a_ga) * 1.04))
    lam_a = max(1.4, min(4.5, 0.5 * (a_gf + h_ga) * 0.96))
    grid = _dixon_coles_grid(lam_h, lam_a, rho=-0.03, max_goals=11)
    p_h_reg = float(np.tril(grid, k=-1).sum())
    p_draw = float(np.trace(grid))
    p_a_reg = float(np.triu(grid, k=1).sum())
    p_h_ml = p_h_reg + 0.52 * p_draw
    p_a_ml = p_a_reg + 0.48 * p_draw

    sel = offer.selection.lower()
    if offer.market_type == "moneyline":
        p = p_h_ml if "home" in sel else p_a_ml
    elif offer.market_type == "total" and offer.line is not None:
        goals_mat = np.add.outer(np.arange(grid.shape[0]), np.arange(grid.shape[1]))
        p = float(grid[goals_mat > offer.line].sum()) if "over" in sel else float(grid[goals_mat < offer.line].sum())
    else:
        return None, "", {}

    dossier = {"engines": {"nhl_poisson": round(p * 100, 1)}, "metrics": f"Proj Goals {lam_h:.2f}-{lam_a:.2f} | L10 W: {match.home_stats.get('l10_wins', '-')}-{match.away_stats.get('l10_wins', '-')}"}
    return p, f"NHL Poisson ({lam_h:.2f}-{lam_a:.2f} xG)", dossier


def _score_snooker(match: CanonicalMatch, offer: MarketOffer) -> tuple[float | None, str, dict[str, Any]]:
    r1 = match.home_stats.get("rank")
    r2 = match.away_stats.get("rank")
    if not isinstance(r1, int) or not isinstance(r2, int) or r1 <= 0 or r2 <= 0:
        return None, "", {}

    best_of = int(match.context.get("best_of") or 7)
    frames_to_win = (best_of // 2) + 1
    p_frame_1 = _sigmoid(0.38 * (math.log(r2 + 3.0) - math.log(r1 + 3.0)))
    p1_match = float(1.0 - binom.cdf(frames_to_win - 1, best_of, p_frame_1))

    sel = offer.selection.lower()
    if offer.market_type == "moneyline":
        p = p1_match if "home" in sel else (1.0 - p1_match)
    else:
        return None, "", {}

    dossier = {"engines": {"frame_markov": round(p * 100, 1)}, "metrics": f"Rank #{r1} vs #{r2} | Best of {best_of} (p_frame {p_frame_1*100:.1f}%)"}
    return p, f"Snooker Frame Markov (Bo{best_of})", dossier


def build_full_slate_predictions(matches: list[CanonicalMatch]) -> list[dict[str, Any]]:
    """Compute full match-level model predictions for every match with stats (with or without bookmaker odds)."""
    slate: list[dict[str, Any]] = []

    for m in matches:
        matchup = f"{m.home_team} vs {m.away_team}"
        ml_home = next((o for o in m.offers if o.market_type in ("1x2", "moneyline") and "home" in o.selection.lower()), None)
        ml_away = next((o for o in m.offers if o.market_type in ("1x2", "moneyline") and "away" in o.selection.lower()), None)

        if m.sport == "football":
            fm = _compute_football_model(m)
            if not fm:
                continue
            ph, pd, pa = fm["p_home"], fm["p_draw"], fm["p_away"]
            p1x, px2 = ph + pd, pa + pd
            po25, pbtts = fm["p_o25"], fm["p_btts"]
            candidates = [
                (f"{m.home_team} Win", ph),
                (f"{m.away_team} Win", pa),
                ("Home or Draw (1X)", p1x),
                ("Away or Draw (X2)", px2),
                ("Over 2.5 Goals", po25),
                ("Under 2.5 Goals", 1.0 - po25),
                ("BTTS Yes", pbtts),
            ]
            # Pick cleanest high-confidence lean (prefer outright win if >=58%, else best secondary)
            if max(ph, pa) >= 0.58:
                top_lean, top_p = (f"{m.home_team} Win", ph) if ph >= pa else (f"{m.away_team} Win", pa)
            else:
                top_lean, top_p = max(candidates[2:], key=lambda x: x[1])

            slate.append({
                "match_key": m.match_key,
                "sport": "football",
                "league": m.league,
                "kickoff_utc": m.kickoff_utc,
                "matchup": matchup,
                "top_lean": top_lean,
                "top_prob_pct": round(top_p * 100.0, 1),
                "fair_odds": round(1.0 / max(0.05, top_p), 2),
                "home_pct": round(ph * 100.0, 1),
                "draw_pct": round(pd * 100.0, 1),
                "away_pct": round(pa * 100.0, 1),
                "o25_pct": round(po25 * 100.0, 1),
                "btts_pct": round(pbtts * 100.0, 1),
                "dc_1x_pct": round(p1x * 100.0, 1),
                "dc_x2_pct": round(px2 * 100.0, 1),
                "book_odds": round(ml_home.odds, 2) if (ml_home and "home" in top_lean.lower()) else (
                    round(ml_away.odds, 2) if (ml_away and "away" in top_lean.lower()) else None
                ),
                "metrics": " | ".join(fm["metric_parts"]),
            })
        else:
            dummy_h = MarketOffer("moneyline", "Home ML", None, 1.90)
            scorer = {
                "basketball": _score_basketball,
                "tennis": _score_tennis,
                "hockey": _score_hockey,
                "snooker": _score_snooker,
            }.get(m.sport)
            if not scorer:
                continue
            p_h, rationale, dossier = scorer(m, dummy_h)
            if p_h is None:
                continue
            p_a = 1.0 - p_h
            if p_h >= p_a:
                top_lean, top_p = f"{m.home_team} ML", p_h
                b_odds = round(ml_home.odds, 2) if ml_home else None
            else:
                top_lean, top_p = f"{m.away_team} ML", p_a
                b_odds = round(ml_away.odds, 2) if ml_away else None

            slate.append({
                "match_key": m.match_key,
                "sport": m.sport,
                "league": m.league,
                "kickoff_utc": m.kickoff_utc,
                "matchup": matchup,
                "top_lean": top_lean,
                "top_prob_pct": round(top_p * 100.0, 1),
                "fair_odds": round(1.0 / max(0.05, top_p), 2),
                "home_pct": round(p_h * 100.0, 1),
                "draw_pct": None,
                "away_pct": round(p_a * 100.0, 1),
                "o25_pct": None,
                "btts_pct": None,
                "book_odds": b_odds,
                "metrics": dossier.get("metrics") or rationale,
            })

    slate.sort(key=lambda r: r["top_prob_pct"], reverse=True)
    return slate


def score_and_filter_slate(
    matches: list[CanonicalMatch],
    config: CorridorConfig | None = None,
) -> tuple[list[ScoredSelection], list[ScoredSelection], list[ScoredSelection]]:
    """Return (qualified_ev_picks, quarantined_anomalies, daily_research_shortlist)."""
    cfg = config or CorridorConfig()
    qualified_by_match: dict[str, ScoredSelection] = {}
    shortlist_by_match: dict[str, ScoredSelection] = {}
    quarantined: list[ScoredSelection] = []

    scorers = {
        "football": _score_football,
        "basketball": _score_basketball,
        "tennis": _score_tennis,
        "hockey": _score_hockey,
        "snooker": _score_snooker,
    }

    for match in matches:
        if match.data_completeness < 0.50:
            continue
        scorer = scorers.get(match.sport)
        if not scorer:
            continue

        for offer in match.offers:
            if not (cfg.shortlist_min_odds <= offer.odds <= cfg.shortlist_max_odds):
                continue

            p_mkt, vig_pct = devig_offer(offer)
            if vig_pct > cfg.max_vig_pct + 1.5:
                continue

            p_raw, rationale, dossier = scorer(match, offer)
            if p_raw is None:
                continue

            p_cal = log_odds_pool([(p_raw, 1.0 - cfg.market_prior_weight), (p_mkt, cfg.market_prior_weight)])
            ev = (p_cal * offer.odds) - 1.0
            edge_pct = round((p_cal - p_mkt) * 100.0, 2)
            ev_pct = round(ev * 100.0, 2)
            fair_odds = round(1.0 / p_cal, 3)
            kelly_full = max(0.0, ((offer.odds - 1.0) * p_cal - (1.0 - p_cal)) / max(1e-6, offer.odds - 1.0))
            kelly_q = round(kelly_full * 25.0, 2)

            dossier_full = {
                **dossier,
                "model_raw_pct": round(p_raw * 100, 1),
                "market_fair_pct": round(p_mkt * 100, 1),
            }

            is_strict_corridor = (
                match.data_completeness >= cfg.min_completeness
                and cfg.min_odds <= offer.odds <= cfg.max_odds
                and vig_pct <= cfg.max_vig_pct
                and p_cal >= cfg.min_calibrated_prob
                and ev >= cfg.min_ev
            )

            if is_strict_corridor:
                tier = "BANKER" if p_cal >= 0.72 else ("SOLID" if p_cal >= 0.65 else "VALUE")
                status = "QUARANTINED" if ev > cfg.max_ev_clean else "QUALIFIED"
                selection = ScoredSelection(
                    match_key=match.match_key,
                    sport=match.sport,
                    league=match.league,
                    kickoff_utc=match.kickoff_utc,
                    matchup=f"{match.home_team} vs {match.away_team}",
                    market_type=offer.market_type,
                    selection=offer.selection,
                    bookmaker=offer.bookmaker,
                    book_odds=round(offer.odds, 3),
                    fair_odds=fair_odds,
                    p_model_raw=round(p_raw, 4),
                    p_market=round(p_mkt, 4),
                    p_calibrated=p_cal,
                    edge_pct=edge_pct,
                    ev_pct=ev_pct,
                    vig_pct=vig_pct,
                    kelly_quarter_pct=kelly_q,
                    data_completeness=match.data_completeness,
                    tier=tier,
                    status=status,
                    rationale=rationale,
                    dossier=dossier_full,
                )
                if status == "QUARANTINED":
                    quarantined.append(selection)
                else:
                    prev = qualified_by_match.get(match.match_key)
                    if prev is None or (selection.ev_pct * selection.p_calibrated) > (prev.ev_pct * prev.p_calibrated):
                        qualified_by_match[match.match_key] = selection
            elif p_cal >= cfg.shortlist_min_prob and ev >= cfg.shortlist_min_ev and ev <= cfg.max_ev_clean:
                sl_sel = ScoredSelection(
                    match_key=match.match_key,
                    sport=match.sport,
                    league=match.league,
                    kickoff_utc=match.kickoff_utc,
                    matchup=f"{match.home_team} vs {match.away_team}",
                    market_type=offer.market_type,
                    selection=offer.selection,
                    bookmaker=offer.bookmaker,
                    book_odds=round(offer.odds, 3),
                    fair_odds=fair_odds,
                    p_model_raw=round(p_raw, 4),
                    p_market=round(p_mkt, 4),
                    p_calibrated=p_cal,
                    edge_pct=edge_pct,
                    ev_pct=ev_pct,
                    vig_pct=vig_pct,
                    kelly_quarter_pct=kelly_q,
                    data_completeness=match.data_completeness,
                    tier="SHORTLIST",
                    status="SHORTLIST",
                    rationale=rationale,
                    dossier=dossier_full,
                )
                prev_sl = shortlist_by_match.get(match.match_key)
                rank_score = sl_sel.p_calibrated + 0.5 * (sl_sel.ev_pct / 100.0)
                prev_score = (prev_sl.p_calibrated + 0.5 * (prev_sl.ev_pct / 100.0)) if prev_sl else -999.0
                if rank_score > prev_score:
                    shortlist_by_match[match.match_key] = sl_sel

    qualified = sorted(qualified_by_match.values(), key=lambda s: (s.p_calibrated * s.ev_pct), reverse=True)
    quarantined.sort(key=lambda s: s.ev_pct, reverse=True)

    used_keys = set(qualified_by_match.keys()) | {q.match_key for q in quarantined}
    shortlist = [s for k, s in shortlist_by_match.items() if k not in used_keys]
    shortlist.sort(key=lambda s: (s.p_calibrated + 0.5 * (s.ev_pct / 100.0)), reverse=True)
    shortlist = shortlist[: cfg.shortlist_max_items]

    return qualified, quarantined, shortlist
