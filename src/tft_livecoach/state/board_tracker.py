"""Strictly causal multi-frame P2 Board & Bench Tracker with Trait-Prior + Multi-Frame Voting & Combat Freeze.

Key invariants (Codex Decisions #1 & #4):
1. Strictly causal: frame t depends ONLY on observations <= t.
2. Combat Freeze: during `phase == "combat"`, NEVER overwrites the confirmed preparation board
   roster; carries forward the last confirmed prep board with explicit `status=INFERRED`,
   `confirmed_at_ts`, and `roster_source="prep_board_carry_forward"`.
3. Identity Priority Hierarchy (never lets weaker noisy vision overwrite stronger evidence!):
   - Priority 4: `unit_inspect` (explicit right-panel OCR)
   - Priority 3: `causal_shop_buy_binding` / `tracked_move(...)` from shop buy (~98% accurate)
   - Priority 2: `p2_3d_trait_prior+vote` / `p2_3d_multiframe_vote` / `p2_3d_trait_prior` / `p2_unit_3d_onnx`
   - Priority 0: `unidentified_3d_sprite` (`UNKNOWN`)
4. Causal Multi-Frame EMA Voting + Soft Bayesian Trait-Prior:
   - Accumulates decaying Top-5 3D ONNX probabilities across consecutive prep frames per `unit_uid`
     (`score[cid] = 0.72 * score[cid] + p_fused(cid)`).
   - For `board` units when P1 observes active/displayed traits on the left panel, multiplies candidate
     likelihoods by `3.2x` (>=2 matching traits), `2.2x` (1 matching trait), or `0.70x` (0 match).
   - Locks consensus once `frames >= 2` and `share >= 0.46` and `top1/top2 >= 2.2`, preserving identity
     across combat freezes and board repositions.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from tft_livecoach.core.catalog import TFTCatalog
from tft_livecoach.core.schemas import (
    CausalStateSnapshot,
    InferredAction,
    ObservationStatus,
)
from tft_livecoach.vision.p1_recognizer import P1Observation
from tft_livecoach.vision.p2_recognizer import (
    OpponentScoutSummary,
    P2BoardObservation,
    UnitObservation,
)


@dataclass
class _PendingBuy:
    timestamp_sec: float
    champion_id: Optional[str]
    champion_name: str
    cost: Optional[int]


def _cosine_sim(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    return float(np.dot(va, vb) / ((np.linalg.norm(va) * np.linalg.norm(vb)) + 1e-6))


def _source_priority(source: str) -> int:
    if not source or source == "unidentified_3d_sprite":
        return 0
    if "unit_inspect" in source:
        return 4
    if "causal_shop_buy_binding" in source or source.startswith("tracked_move"):
        return 3
    if "p2_3d" in source or "p2_unit_3d" in source:
        return 2
    return 1


class CausalBoardTracker:
    """Tracks board & bench units causally with combat freeze, shop-buy binding, trait prior & multi-frame voting."""

    def __init__(
        self,
        buy_bind_window_sec: float = 3.0,
        catalog: Optional[TFTCatalog] = None,
        vote_decay: float = 0.72,
        scout_ttl_sec: float = 60.0,
    ) -> None:
        self.buy_bind_window_sec = buy_bind_window_sec
        self.catalog = catalog
        self.vote_decay = vote_decay
        self.scout_ttl_sec = scout_ttl_sec
        self._last_ts: float = -1.0
        self._pending_buys: deque[_PendingBuy] = deque(maxlen=16)

        # Last confirmed preparation-phase roster
        self._confirmed_board: list[UnitObservation] = []
        self._confirmed_bench: list[UnitObservation] = []
        self._confirmed_ts: Optional[float] = None
        self._next_track_id: int = 1
        self._latest_scout: Optional[OpponentScoutSummary] = None

        # Causal per-track multi-frame 3D probability accumulator
        self._vote_scores: dict[str, dict[str, float]] = {}
        self._vote_frames: dict[str, int] = {}
        self._vote_used_prior: dict[str, bool] = {}

    def reset(self) -> None:
        self.__init__(
            buy_bind_window_sec=self.buy_bind_window_sec,
            catalog=self.catalog,
            vote_decay=self.vote_decay,
            scout_ttl_sec=self.scout_ttl_sec,
        )

    def _enqueue_buys(self, actions: list[InferredAction], now_ts: float) -> None:
        for act in actions:
            if act.action_type == "buy":
                cname = act.details.get("champion_name")
                if cname:
                    self._pending_buys.append(
                        _PendingBuy(
                            timestamp_sec=act.timestamp_sec,
                            champion_id=act.details.get("champion_id"),
                            champion_name=str(cname),
                            cost=act.details.get("cost"),
                        )
                    )
        while self._pending_buys and (now_ts - self._pending_buys[0].timestamp_sec) > self.buy_bind_window_sec:
            self._pending_buys.popleft()

    def _new_uid(self) -> str:
        uid = f"trk_{self._next_track_id:04d}"
        self._next_track_id += 1
        return uid

    def _rerank_with_traits(
        self,
        candidates: list[tuple[str, float]],
        active_traits: set[str],
    ) -> tuple[list[tuple[str, float]], bool]:
        if not candidates or not active_traits or self.catalog is None or not self.catalog.champion_traits:
            return candidates, False
        boosted: list[tuple[str, float]] = []
        any_hit = False
        for cid, prob in candidates:
            tr = self.catalog.get_champion_traits(cid)
            overlap = sum(1 for t in tr if t in active_traits)
            if overlap >= 2:
                mult = 3.2
                any_hit = True
            elif overlap == 1:
                mult = 2.2
                any_hit = True
            else:
                mult = 0.70
            boosted.append((cid, prob * mult))
        if not any_hit:
            return candidates, False
        tot = sum(w for _, w in boosted) + 1e-8
        return sorted([(cid, w / tot) for cid, w in boosted], key=lambda x: -x[1]), True

    def _accumulate_visual_vote(self, unit: UnitObservation, active_traits: set[str]) -> None:
        """Strictly causal multi-frame EMA probability accumulation + optional board trait prior."""
        if not unit.top_candidates:
            return
        # Never overwrite higher-priority shop-buy or unit-inspect ground truth
        if _source_priority(unit.identity_source) >= 3:
            return

        cands = unit.top_candidates
        used_prior = False
        if unit.zone == "board" and active_traits:
            cands, used_prior = self._rerank_with_traits(cands, active_traits)

        uid = unit.unit_uid
        scores = self._vote_scores.setdefault(uid, {})
        for k in list(scores.keys()):
            scores[k] *= self.vote_decay
        for cid, prob in cands:
            scores[cid] = scores.get(cid, 0.0) + float(prob)
        self._vote_frames[uid] = self._vote_frames.get(uid, 0) + 1
        if used_prior:
            self._vote_used_prior[uid] = True

        n_frames = self._vote_frames[uid]
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        if not ranked:
            return
        total = sum(v for _, v in ranked) + 1e-8
        best_cid, best_val = ranked[0]
        second_val = ranked[1][1] if len(ranked) > 1 else 0.0
        share = best_val / total
        ratio = best_val / max(second_val, 1e-6)

        # Resolve Chinese name via catalog (or keep unit's existing single-frame name if matching)
        resolved_name: Optional[str] = None
        if self.catalog is not None and best_cid in self.catalog.champions:
            resolved_name = self.catalog.champions[best_cid].name
        elif unit.champion_id == best_cid and unit.champion_name:
            resolved_name = unit.champion_name
        if not resolved_name:
            return

        # Lock on multi-frame consensus (>=2 frames) OR strong single-frame observation
        prior_used = self._vote_used_prior.get(uid, False)
        if (n_frames >= 2 and share >= 0.46 and ratio >= 2.2) or (
            n_frames == 1 and share >= (0.48 if prior_used else 0.45) and ratio >= 3.0
        ):
            unit.champion_id = best_cid
            unit.champion_name = resolved_name
            unit.identity_confidence = round(min(0.98, share), 4)
            if n_frames >= 2:
                unit.identity_status = (
                    ObservationStatus.OBSERVED if (n_frames >= 3 and share >= 0.55) else ObservationStatus.INFERRED
                )
                unit.identity_source = "p2_3d_trait_prior+vote" if prior_used else "p2_3d_multiframe_vote"
            else:
                unit.identity_status = ObservationStatus.OBSERVED if share >= 0.60 else ObservationStatus.INFERRED
                unit.identity_source = "p2_3d_trait_prior" if prior_used else "p2_unit_3d_onnx"

    def update(
        self,
        p2_obs: P2BoardObservation,
        p0_snap: Optional[CausalStateSnapshot] = None,
        p1_obs: Optional[P1Observation] = None,
    ) -> P2BoardObservation:
        """Fuse single-frame P2 observation causally with past prep state, shop buys, P0 level & P1 traits."""
        if p2_obs.timestamp_sec < self._last_ts - 1e-6:
            raise ValueError(
                f"Causality violation in CausalBoardTracker: {p2_obs.timestamp_sec}s < {self._last_ts}s"
            )
        self._last_ts = p2_obs.timestamp_sec

        if p0_snap is not None:
            self._enqueue_buys(p0_snap.inferred_actions, p2_obs.timestamp_sec)

        # Capture latest observed opponent layout (scouting or combat) strictly causally
        if p2_obs.scout_summary is not None and p2_obs.scout_summary.total_enemies >= 2:
            self._latest_scout = p2_obs.scout_summary.model_copy()
        elif self._latest_scout is not None and (p2_obs.timestamp_sec - self._latest_scout.observed_at_ts) > self.scout_ttl_sec:
            self._latest_scout = None

        # Codex Decision #4: Combat or occluded frames NEVER overwrite confirmed prep board!
        if p2_obs.phase != "prep":
            if self._confirmed_board or self._confirmed_bench:
                carried_board = [u.model_copy() for u in self._confirmed_board]
                carried_bench = [u.model_copy() for u in self._confirmed_bench]
                return p2_obs.model_copy(
                    update={
                        "board_units": carried_board,
                        "bench_units": carried_bench,
                        "scout_summary": self._latest_scout,
                        "confirmed_at_ts": self._confirmed_ts,
                        "roster_status": ObservationStatus.INFERRED,
                        "roster_source": f"prep_board_carry_forward(from_{self._confirmed_ts:.1f}s)",
                    }
                )
            return p2_obs.model_copy(
                update={
                    "scout_summary": self._latest_scout,
                    "roster_status": ObservationStatus.UNKNOWN,
                    "roster_source": "no_confirmed_prep_board_yet",
                }
            )

        # Extract observed displayed board traits from P1 for Bayesian board-unit reranking
        active_traits: set[str] = set()
        if p1_obs is not None and p1_obs.traits:
            for t in p1_obs.traits:
                if t.status != ObservationStatus.UNKNOWN and t.trait_name:
                    active_traits.add(t.trait_name.strip())

        # Prep frame: associate current units with previous confirmed roster
        prev_all = list(self._confirmed_board) + list(self._confirmed_bench)
        curr_all = list(p2_obs.board_units) + list(p2_obs.bench_units)
        used_prev: set[int] = set()
        bound_curr: list[UnitObservation] = [u.model_copy() for u in curr_all]
        matched_curr: set[int] = set()

        # Pass 1: exact same position (stationary hex or bench slot) with same or upgraded star
        for ci, cu in enumerate(bound_curr):
            for pi, pu in enumerate(prev_all):
                if pi in used_prev:
                    continue
                same_pos = (
                    (cu.zone == "bench" and pu.zone == "bench" and cu.bench_slot == pu.bench_slot)
                    or (
                        cu.zone == "board"
                        and pu.zone == "board"
                        and cu.hex_row == pu.hex_row
                        and cu.hex_col == pu.hex_col
                    )
                )
                if same_pos and cu.star_level >= pu.star_level:
                    sim = _cosine_sim(cu.appearance_feat, pu.appearance_feat)
                    if not cu.appearance_feat or not pu.appearance_feat or sim >= 0.45:
                        cu.unit_uid = pu.unit_uid
                        if pu.champion_name and _source_priority(pu.identity_source) >= _source_priority(cu.identity_source):
                            cu.champion_id = pu.champion_id
                            cu.champion_name = pu.champion_name
                            cu.identity_status = pu.identity_status
                            cu.identity_source = pu.identity_source
                            cu.identity_confidence = pu.identity_confidence
                        used_prev.add(pi)
                        matched_curr.add(ci)
                        break

        # Pass 2: cross-position drag/reposition matching (e.g. bench -> board or hex -> hex)
        unmatched_prev = [pi for pi in range(len(prev_all)) if pi not in used_prev]
        unmatched_curr = [ci for ci in range(len(bound_curr)) if ci not in matched_curr]
        cand_pairs: list[tuple[float, int, int]] = []
        for ci in unmatched_curr:
            cu = bound_curr[ci]
            for pi in unmatched_prev:
                pu = prev_all[pi]
                if cu.star_level < pu.star_level:
                    continue
                sim = _cosine_sim(cu.appearance_feat, pu.appearance_feat)
                item_bonus = 0.08 if len(cu.equipped_items) == len(pu.equipped_items) and len(cu.equipped_items) > 0 else 0.0
                score = sim + item_bonus
                if score >= 0.62:
                    cand_pairs.append((score, ci, pi))
        cand_pairs.sort(key=lambda x: -x[0])
        for score, ci, pi in cand_pairs:
            if ci in matched_curr or pi in used_prev:
                continue
            cu = bound_curr[ci]
            pu = prev_all[pi]
            cu.unit_uid = pu.unit_uid
            if pu.champion_name and _source_priority(pu.identity_source) >= _source_priority(cu.identity_source):
                cu.champion_id = pu.champion_id
                cu.champion_name = pu.champion_name
                cu.identity_status = ObservationStatus.INFERRED
                cu.identity_source = f"tracked_move({pu.zone}->{cu.zone})"
                cu.identity_confidence = round(min(pu.identity_confidence, score), 4)
            used_prev.add(pi)
            matched_curr.add(ci)

        # Pass 3: Bind newly appeared 1* bench units to recent causal shop `buy` actions!
        for ci in range(len(bound_curr)):
            if ci in matched_curr:
                continue
            cu = bound_curr[ci]
            cu.unit_uid = self._new_uid()
            if cu.zone == "bench" and cu.star_level == 1 and self._pending_buys:
                buy = self._pending_buys.popleft()
                cu.champion_id = buy.champion_id
                cu.champion_name = buy.champion_name
                cu.identity_status = ObservationStatus.INFERRED
                cu.identity_source = "causal_shop_buy_binding"
                cu.identity_confidence = 0.85

        # Pass 4: Causal Multi-Frame EMA Voting + Soft Bayesian Trait-Prior Fusion!
        for cu in bound_curr:
            self._accumulate_visual_vote(cu, active_traits)

        # Garbage-collect stale track vote histories no longer on board/bench
        live_uids = {u.unit_uid for u in bound_curr}
        for stale in list(self._vote_scores.keys()):
            if stale not in live_uids:
                self._vote_scores.pop(stale, None)
                self._vote_frames.pop(stale, None)
                self._vote_used_prior.pop(stale, None)

        new_board = [u for u in bound_curr if u.zone == "board"]
        new_bench = [u for u in bound_curr if u.zone == "bench"]

        # Cross-validate board unit count against P0 level and P1 traits
        warnings = list(p2_obs.warnings)
        if p0_snap is not None and p0_snap.level.status != ObservationStatus.UNKNOWN and p0_snap.level.value is not None:
            lv = int(p0_snap.level.value)
            b_cnt = len(new_board)
            if b_cnt < lv and len(new_bench) > 0:
                warnings.append(f"棋盘人口未上满（场上 {b_cnt} / 等级 {lv}），备战席还有 {len(new_bench)} 个棋子可上场！")
            elif b_cnt > lv:
                warnings.append(f"场上检测到 {b_cnt} 个绿色血条（高于等级 {lv}），可能包含训练假人/召唤物或冠冕。")

        if p1_obs is not None and p1_obs.traits:
            active_sum = sum(t.count for t in p1_obs.traits if t.active and t.count)
            if active_sum > 0 and len(new_board) == 0:
                warnings.append("羁绊栏有激活羁绊但棋盘未检测到己方单位，可能处于视角切换或遮挡。")

        self._confirmed_board = [u.model_copy() for u in new_board]
        self._confirmed_bench = [u.model_copy() for u in new_bench]
        self._confirmed_ts = p2_obs.timestamp_sec

        return p2_obs.model_copy(
            update={
                "board_units": new_board,
                "bench_units": new_bench,
                "scout_summary": self._latest_scout,
                "confirmed_at_ts": p2_obs.timestamp_sec,
                "roster_status": ObservationStatus.OBSERVED,
                "roster_source": "prep_frame_confirmed",
                "warnings": warnings,
            }
        )
