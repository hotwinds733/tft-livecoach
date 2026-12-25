"""High-Elo Set 19 V19.2 Statistical Meta Brain & Pure-NumPy Expected Placement Predictor (<0.3ms).

Consumes `data/static/meta_s19_high_elo.json` built from real Riot Ranked Challenger/GM
Set 19 V19.2 matches (aligned with CN PC V19.2), providing:
1. Real Challenger AVP / Top-4% / Meta Tier (`S/A/B/C`) for Set 19 comp routes.
2. Empirical-Bayes conditional Item Slam `ΔAVP` (per-champion holder synergy + global item AVP).
3. Pure-Python/NumPy `<0.2ms` Expected Placement (`预期名次`) prediction with zero extra Win11 deps.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from tft_livecoach.coach.item_recipes import CORE_RECIPES

_CORE_ITEM_IDS: frozenset[str] = frozenset(r.item_id for r in CORE_RECIPES)


@dataclass(frozen=True)
class CompMetaStats:
    comp_id: str
    games: int
    avp: float
    top4_rate_pct: float
    win_rate_pct: float
    meta_tier: str


@dataclass(frozen=True)
class ItemSlamMetaDelta:
    item_id: str
    global_avp: float
    global_games: int
    global_shrunk_delta: float
    best_holder: Optional[str] = None
    holder_avp: Optional[float] = None
    holder_shrunk_delta: Optional[float] = None
    holder_games: int = 0

    @property
    def effective_delta(self) -> float:
        """Negative delta means BETTER (lower) expected placement."""
        if self.holder_shrunk_delta is not None:
            return round(0.65 * self.holder_shrunk_delta + 0.35 * self.global_shrunk_delta, 3)
        return round(self.global_shrunk_delta, 3)


@dataclass(frozen=True)
class PlacementPrediction:
    expected_placement: float
    top4_prob_pct: float
    model_source: str
    basis_note: str


class HighEloMetaBrain:
    """Fast pure-local reader & inference wrapper for V19.2 Challenger/GM meta statistics."""

    def __init__(self, stats_path: str | Path = "data/static/meta_s19_high_elo.json") -> None:
        self.stats_path = Path(stats_path)
        self.loaded: bool = False
        self.meta: dict[str, Any] = {}
        self.comp_templates: dict[str, dict[str, Any]] = {}
        self.items: dict[str, dict[str, Any]] = {}
        self.champions: dict[str, dict[str, Any]] = {}
        self.traits: dict[str, dict[str, Any]] = {}
        self.placement_model: dict[str, Any] = {}
        self._champ_item_lookup: dict[str, dict[str, dict[str, Any]]] = {}
        self._load()

    def _load(self) -> None:
        if not self.stats_path.exists():
            return
        try:
            raw = json.loads(self.stats_path.read_text(encoding="utf-8"))
        except Exception:
            return
        self.meta = raw.get("meta", {})
        self.comp_templates = raw.get("comp_templates", {})
        self.items = raw.get("items", {})
        self.champions = raw.get("champions", {})
        self.traits = raw.get("traits", {})
        self.placement_model = raw.get("placement_model", {})
        for cname, info in self.champions.items():
            self._champ_item_lookup[cname] = {
                it["item_id"]: it for it in info.get("top_items", []) if it.get("item_id")
            }
        self.loaded = bool(self.items or self.champions)

    @property
    def provenance_tag(self) -> str:
        if not self.loaded:
            return "heuristic_rules_only"
        n_m = self.meta.get("total_matches", 0)
        return f"riot_v19_2_challenger_n{n_m}"

    def get_comp_stats(self, comp_id: str) -> Optional[CompMetaStats]:
        info = self.comp_templates.get(comp_id)
        if not info or int(info.get("games", 0)) < 10:
            return None
        return CompMetaStats(
            comp_id=comp_id,
            games=int(info["games"]),
            avp=float(info["avp"]),
            top4_rate_pct=float(info["top4_rate_pct"]),
            win_rate_pct=float(info["win_rate_pct"]),
            meta_tier=str(info.get("meta_tier", "B")),
        )

    def get_item_slam_delta(
        self,
        item_id: str,
        candidate_holders: Optional[list[str]] = None,
    ) -> Optional[ItemSlamMetaDelta]:
        info = self.items.get(item_id)
        if not info or int(info.get("games", 0)) < 15:
            return None

        best_holder: Optional[str] = None
        best_h_avp: Optional[float] = None
        best_h_delta: Optional[float] = None
        best_h_games = 0

        for cname in candidate_holders or []:
            it_info = self._champ_item_lookup.get(cname, {}).get(item_id)
            if not it_info:
                continue
            sd = float(it_info.get("shrunk_delta", 0.0))
            if best_h_delta is None or sd < best_h_delta:
                best_holder = cname
                best_h_avp = float(it_info["avp"])
                best_h_delta = sd
                best_h_games = int(it_info.get("games", 0))

        return ItemSlamMetaDelta(
            item_id=item_id,
            global_avp=float(info["avp"]),
            global_games=int(info["games"]),
            global_shrunk_delta=float(info.get("shrunk_delta_vs_45", 0.0)),
            best_holder=best_holder,
            holder_avp=best_h_avp,
            holder_shrunk_delta=best_h_delta,
            holder_games=best_h_games,
        )

    def predict_board_placement(
        self,
        *,
        level: Optional[int],
        active_trait_counts: dict[str, int],
        board_units: list[Any],
        observed_item_ids: list[str],
    ) -> Optional[PlacementPrediction]:
        """Predict Expected Placement (1.0..8.0) of the current board using V19.2 Ridge model (<0.2ms)."""
        if not self.loaded or not self.placement_model.get("weights"):
            return None
        if not board_units and not active_trait_counts:
            return None

        weights: dict[str, float] = self.placement_model["weights"]
        pred = float(self.placement_model.get("intercept", 4.5))

        eff_level = float(level if level is not None else max(4, len(board_units)))
        pred += weights.get("num:level", 0.0) * (eff_level / 10.0)
        pred += weights.get("num:n_units", 0.0) * (float(len(board_units)) / 10.0)

        star_sum = 0.0
        n_3star = 0.0
        n_items = 0.0
        seen_c: set[str] = set()
        item_counts: dict[str, int] = {}

        for u in board_units:
            cname = getattr(u, "champion_name", None)
            tier = int(getattr(u, "star_level", 1) or 1)
            star_sum += tier / 20.0
            if tier >= 3:
                n_3star += 1.0
            if cname and cname not in seen_c:
                seen_c.add(cname)
                pred += weights.get(f"c:{cname}", 0.0)
                if tier >= 2:
                    pred += weights.get(f"c2:{cname}", 0.0)
                if tier >= 3:
                    pred += weights.get(f"c3:{cname}", 0.0)
            for eq in getattr(u, "equipped_items", []) or []:
                iid = getattr(eq, "item_id", None)
                if iid in _CORE_ITEM_IDS:
                    n_items += 1.0
                    item_counts[iid] = min(3, item_counts.get(iid, 0) + 1)

        for iid in observed_item_ids:
            if iid in _CORE_ITEM_IDS:
                n_items += 0.5  # bench completed item worth partial credit until slammed
                if iid not in item_counts:
                    item_counts[iid] = 1

        pred += weights.get("num:star_sum", 0.0) * star_sum
        pred += weights.get("num:n_3star", 0.0) * n_3star
        pred += weights.get("num:n_items", 0.0) * (n_items / 15.0)
        for iid, cnt in item_counts.items():
            pred += weights.get(f"i:{iid}", 0.0) * float(cnt)

        # Match active traits to nearest trained tier index (tier 1..4 approx)
        for tname, cnt in active_trait_counts.items():
            tier_est = 1 if cnt <= 2 else (2 if cnt <= 4 else (3 if cnt <= 6 else 4))
            pred += weights.get(f"t:{tname}:{tier_est}", 0.0)

        pred = max(1.5, min(7.5, pred))
        # Calibrated logistic mapping from expected placement -> Top-4 probability
        top4_prob = 100.0 / (1.0 + math.exp(1.15 * (pred - 4.5)))
        n_boards = int(self.meta.get("total_boards", 0))
        return PlacementPrediction(
            expected_placement=round(pred, 2),
            top4_prob_pct=round(top4_prob, 1),
            model_source=self.provenance_tag,
            basis_note=f"基于 V19.2 王者/宗师 {n_boards} 个终局盘面模型评估（中期盘面仅供参考）",
        )
