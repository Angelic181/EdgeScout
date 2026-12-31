"""Sport-specific statistical ensembles, probability calibration, and High-Probability +EV Corridor."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import norm, poisson

from feeds import CanonicalMatch, MarketOffer


@dataclass(frozen=True)
class CorridorConfig:
    min_calibrated_prob: float = 0.60   # Kills low-hit-rate longshots
    min_odds: float = 1.32              # Avoids dead-value micro-odds
    max_odds: float = 2.15              # Keeps picks in high-hit-rate corridor
    min_ev: float = 0.025               # +2.5% genuine edge floor
    max_ev_clean: float = 0.14          # >14% edge flagged as stale/news quarantine
    max_vig_pct: float = 8.5            # Rejects high-vig exotic traps
    min_completeness: float = 0.65      # Rejects matches missing form/odds inputs
    market_prior_weight: float = 0.55   # Shrinkage toward sharp market prior for calibration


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
    status: str  # "QUALIFIED" | "QUARANTINED"
    rationale: str


def _logit(p: float) -> float:
    p_clamped = min(max(p, 1e-5), 1.0 - 1e-5)
    return math.log(p_clamped / (1.0 - p_clamped))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def devig_offer(offer: MarketOffer) -> tuple[float, float]:
    """Return (no_vig_implied_prob, vig_pct) for 2-way or 3-way offers."""
    p_sel = 1.0 / offer.odds
    if offer.draw_odds and offer.opposite_odds:
        total_imp = p_sel + (1.0 / offer.opposite_odds) + (1.0 / offer.draw_odds)
    elif offer.opposite_odds:
        total_imp = p_sel + (1.0 / offer.opposite_odds)
    else:
        # Conservative default 5.5% assumed vig if opposite side absent
        total_imp = 1.055
        return min(0.95, p_sel / total_imp), 5.5

    vig_pct = max(0.0, (total_imp - 1.0) * 100.0)
    return min(0.98, p_sel / total_imp), round(vig_pct, 2)


def calibrate_with_prior(p_raw: float, p_market: float, prior_weight: float) -> float:
    """Log-odds Bayesian shrinkage toward the de-vigged market prior to prevent overconfidence."""
    blended_logit = (1.0 - prior_weight) * _logit(p_raw) + prior_weight * _logit(p_market)
    return round(_sigmoid(blended_logit), 4)


def _dixon_coles_grid(lam_home: float, lam_away: float, rho: float = -0.06, max_goals: int = 8) -> np.ndarray:
    """Compute Dixon-Coles adjusted bivariate Poisson score matrix."""
    h_probs = poisson.pmf(np.arange(max_goals + 1), lam_home)
    a_probs = poisson.pmf(np.arange(max_goals + 1), lam_away)
    grid = np.outer(h_probs, a_probs)

    # Low-score correlation adjustment
    grid[0, 0] *= max(0.0, 1.0 - lam_home * lam_away * rho)
    grid[0, 1] *= max(0.0, 1.0 + lam_home * rho)
    grid[1, 0] *= max(0.0, 1.0 + lam_away * rho)
    grid[1, 1] *= max(0.0, 1.0 - rho)

    total = float(grid.sum())
    return grid / total if total > 0 else grid


def _form_score(form_str: str) -> float:
    """Convert recent form string like 'WWDLW' into a [0, 1] rating."""
    if not form_str:
        return 0.5
    pts = {"W": 1.0, "D": 0.45, "L": 0.0}
    vals = [pts[ch] for ch in form_str.upper() if ch in pts]
    return sum(vals) / len(vals) if vals else 0.5


def _football_raw_prob(match: CanonicalMatch, offer: MarketOffer) -> tuple[float | None, str]:
    h_wr = match.home_stats.get("win_pct")
    a_wr = match.away_stats.get("win_pct")
    if h_wr is None or a_wr is None:
        return None, ""

    h_form = _form_score(match.home_stats.get("form", ""))
    a_form = _form_score(match.away_stats.get("form", ""))

    # Blend season record (70%) + recent form (30%) into expected goal intensities
    h_str = 0.70 * h_wr + 0.30 * h_form
    a_str = 0.70 * a_wr + 0.30 * a_form
    diff = h_str - a_str

    lam_h = max(0.55, min(2.90, 1.48 + 0.95 * diff))
    lam_a = max(0.45, min(2.50, 1.15 - 0.85 * diff))
    grid = _dixon_coles_grid(lam_h, lam_a)

    p_home = float(np.tril(grid, k=-1).sum())
    p_draw = float(np.trace(grid))
    p_away = float(np.triu(grid, k=1).sum())

    mtype = offer.market_type
    sel = offer.selection.lower()

    if mtype == "1x2":
        p = p_home if "home" in sel else p_away
        return p, f"Dixon-Coles xG {lam_h:.2f}-{lam_a:.2f} (1X2)"
    if mtype == "double_chance":
        p = (p_home + p_draw) if "home" in sel or "1x" in sel else (p_away + p_draw)
        return p, f"Dixon-Coles xG {lam_h:.2f}-{lam_a:.2f} (Double Chance)"
    if mtype == "dnb":
        denom = max(1e-6, p_home + p_away)
        p = (p_home / denom) if "home" in sel else (p_away / denom)
        return p, f"Dixon-Coles xG {lam_h:.2f}-{lam_a:.2f} (DNB)"
    if mtype == "total" and offer.line is not None:
        goals_mat = np.add.outer(np.arange(grid.shape[0]), np.arange(grid.shape[1]))
        if "over" in sel:
            p = float(grid[goals_mat > offer.line].sum())
        else:
            p = float(grid[goals_mat < offer.line].sum())
        return p, f"Dixon-Coles Total xG {lam_h + lam_a:.2f} vs {offer.line}"
    if mtype == "btts":
        p_yes = float(grid[1:, 1:].sum())
        p = p_yes if "yes" in sel else (1.0 - p_yes)
        return p, f"Dixon-Coles BTTS ({lam_h:.2f}/{lam_a:.2f})"
    return None, ""


def _basketball_raw_prob(match: CanonicalMatch, offer: MarketOffer) -> tuple[float | None, str]:
    h_wr = match.home_stats.get("win_pct")
    a_wr = match.away_stats.get("win_pct")
    if h_wr is None or a_wr is None:
        return None, ""

    # Expected home margin: home court (+2.6) + win-rate differential scaled to NBA point spread
    expected_margin = 2.6 + (h_wr - a_wr) * 18.0
    sigma_margin = 11.8

    mtype = offer.market_type
    sel = offer.selection.lower()

    if mtype == "moneyline":
        p_home = float(norm.cdf(expected_margin / sigma_margin))
        p = p_home if "home" in sel else (1.0 - p_home)
        return p, f"NBA Margin Model {expected_margin:+.1f} pts (ML)"
    if mtype == "spread" and offer.line is not None:
        # Offer line is from selected team's perspective (e.g., Home -4.5 => needs home margin > 4.5)
        if "home" in sel:
            p = float(1.0 - norm.cdf((-offer.line - expected_margin) / sigma_margin))
        else:
            p = float(norm.cdf((offer.line - expected_margin) / sigma_margin))
        return p, f"NBA Margin Model {expected_margin:+.1f} vs line {offer.line:+.1f}"
    return None, ""


def _tennis_raw_prob(match: CanonicalMatch, offer: MarketOffer) -> tuple[float | None, str]:
    r1 = match.home_stats.get("rank")
    r2 = match.away_stats.get("rank")
    if not isinstance(r1, int) or not isinstance(r2, int) or r1 <= 0 or r2 <= 0:
        return None, ""

    # Log-rank logistic rating gap (empirically well-calibrated for ATP/WTA baseline)
    log_diff = math.log(r2 + 2.0) - math.log(r1 + 2.0)
    p1_win = _sigmoid(0.82 * log_diff)

    mtype = offer.market_type
    sel = offer.selection.lower()
    if mtype == "moneyline":
        p = p1_win if "home" in sel else (1.0 - p1_win)
        return p, f"Tennis Log-Rank Model (#{r1} vs #{r2})"
    if mtype == "set_handicap" and offer.line == 1.5:
        # Probability player wins at least 1 set in best-of-3
        p_set = 0.5 + 0.72 * (p1_win - 0.5)
        p_win_set = 1.0 - (1.0 - p_set) ** 2
        p = p_win_set if "home" in sel else (1.0 - (p_set) ** 2)
        return p, f"Tennis Markov Set Model (#{r1} vs #{r2})"
    return None, ""


def score_and_filter_slate(
    matches: list[CanonicalMatch],
    config: CorridorConfig | None = None,
) -> tuple[list[ScoredSelection], list[ScoredSelection]]:
    """Score all matches and split into (qualified_picks, quarantined_anomalies)."""
    cfg = config or CorridorConfig()
    qualified_by_match: dict[str, ScoredSelection] = {}
    quarantined: list[ScoredSelection] = []

    scorers = {
        "football": _football_raw_prob,
        "basketball": _basketball_raw_prob,
        "tennis": _tennis_raw_prob,
    }

    for match in matches:
        if match.data_completeness < cfg.min_completeness:
            continue
        scorer = scorers.get(match.sport)
        if not scorer:
            continue

        for offer in match.offers:
            if not (cfg.min_odds <= offer.odds <= cfg.max_odds):
                continue

            p_mkt, vig_pct = devig_offer(offer)
            if vig_pct > cfg.max_vig_pct:
                continue

            p_raw, rationale = scorer(match, offer)
            if p_raw is None:
                continue

            p_cal = calibrate_with_prior(p_raw, p_mkt, cfg.market_prior_weight)
            if p_cal < cfg.min_calibrated_prob:
                continue

            ev = (p_cal * offer.odds) - 1.0
            if ev < cfg.min_ev:
                continue

            edge_pct = round((p_cal - p_mkt) * 100.0, 2)
            ev_pct = round(ev * 100.0, 2)
            fair_odds = round(1.0 / p_cal, 3)
            kelly_full = max(0.0, ((offer.odds - 1.0) * p_cal - (1.0 - p_cal)) / max(1e-6, offer.odds - 1.0))
            kelly_q = round(kelly_full * 25.0, 2)  # Quarter-Kelly % of bankroll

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
                status=status,
                rationale=rationale,
            )

            if status == "QUARANTINED":
                quarantined.append(selection)
            else:
                # Enforce 1 best non-correlated selection per match
                prev = qualified_by_match.get(match.match_key)
                if prev is None or (selection.ev_pct * selection.p_calibrated) > (prev.ev_pct * prev.p_calibrated):
                    qualified_by_match[match.match_key] = selection

    qualified = sorted(
        qualified_by_match.values(),
        key=lambda s: (s.p_calibrated * s.ev_pct),
        reverse=True,
    )
    quarantined.sort(key=lambda s: s.ev_pct, reverse=True)
    return qualified, quarantined
