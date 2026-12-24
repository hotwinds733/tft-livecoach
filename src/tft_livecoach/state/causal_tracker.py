"""Strictly causal real-time state tracker (Task 4).

Invariant: state at timestamp t depends ONLY on observations at timestamps <= t.
No future frames, final placement, or lookahead smoothing are permitted.
"""

from __future__ import annotations

import re
from collections import deque
from typing import Optional

from tft_livecoach.core.schemas import (
    CausalStateSnapshot,
    FieldObservation,
    InferredAction,
    ObservationStatus,
    P0Observation,
    ShopSlotObservation,
    ShopSlotState,
)


def _stage_tuple(stage: Optional[str]) -> Optional[tuple[int, int]]:
    if not stage:
        return None
    m = re.fullmatch(r"(\d+)-(\d+)", stage.strip())
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)))


class CausalGameStateTracker:
    """Maintains causal game state from frame 0..t with explicit observed/inferred/unknown tags."""

    def __init__(self, confirm_frames: int = 2, max_stale_sec: float = 15.0) -> None:
        self.confirm_frames = max(1, confirm_frames)
        self.max_stale_sec = max_stale_sec
        self._last_ts: float = -1.0

        self._cur_stage: Optional[str] = None
        self._cur_stage_ts: float = -1.0
        self._stage_buf: deque[str] = deque(maxlen=confirm_frames)

        self._cur_level: Optional[int] = None
        self._cur_level_ts: float = -1.0
        self._level_buf: deque[int] = deque(maxlen=confirm_frames)

        self._cur_hp: Optional[int] = None
        self._cur_hp_ts: float = -1.0
        self._hp_buf: deque[int] = deque(maxlen=confirm_frames)

        self._cur_gold: Optional[int] = None
        self._cur_gold_ts: float = -1.0
        self._gold_buf: deque[int] = deque(maxlen=confirm_frames)

        self._prev_shop: list[ShopSlotObservation] = []
        self.history: list[CausalStateSnapshot] = []

    def reset(self) -> None:
        self.__init__(confirm_frames=self.confirm_frames, max_stale_sec=self.max_stale_sec)

    def update(self, obs: P0Observation, p1_obs: Optional[object] = None) -> CausalStateSnapshot:
        """Process a single observation strictly forward in time (optional P1Observation supported)."""
        if obs.timestamp_sec < self._last_ts - 1e-6:
            raise ValueError(
                f"Causality violation: received timestamp {obs.timestamp_sec}s < last {self._last_ts}s"
            )
        self._last_ts = obs.timestamp_sec
        actions: list[InferredAction] = []

        if not obs.scene_valid:
            snap = CausalStateSnapshot(
                frame_index=obs.frame_index,
                timestamp_sec=obs.timestamp_sec,
                scene_valid=False,
                stage=FieldObservation(status=ObservationStatus.UNKNOWN, reason=obs.scene_reason or "invalid_scene"),
                gold=FieldObservation(status=ObservationStatus.UNKNOWN, reason=obs.scene_reason or "invalid_scene"),
                level=FieldObservation(status=ObservationStatus.UNKNOWN, reason=obs.scene_reason or "invalid_scene"),
                hp=FieldObservation(status=ObservationStatus.UNKNOWN, reason=obs.scene_reason or "invalid_scene"),
                shop=[
                    ShopSlotObservation(
                        slot_index=i,
                        state=ShopSlotState.UNKNOWN,
                        status=ObservationStatus.UNKNOWN,
                        reason=obs.scene_reason or "invalid_scene",
                    )
                    for i in range(5)
                ],
                inferred_actions=[],
                raw_observation=obs,
            )
            self.history.append(snap)
            return snap

        # 1. Stage (monotonic forward progression within a single match)
        stage_out = self._update_stage(obs, actions)

        # 2. Level (monotonic non-decreasing 1..10)
        level_out = self._update_level(obs, actions)

        # 3. HP (usually non-increasing, small heals possible via augments like Tiniest Titan)
        hp_out = self._update_hp(obs, actions)

        # 4. Gold (can jump up/down rapidly when buying/selling/rolling)
        gold_out = self._update_gold(obs, actions)

        # 5. Shop & causal buy/refresh inference
        shop_out = obs.shop if len(obs.shop) == 5 else [
            ShopSlotObservation(slot_index=i, state=ShopSlotState.UNKNOWN, status=ObservationStatus.UNKNOWN)
            for i in range(5)
        ]
        self._infer_shop_actions(obs, shop_out, actions)
        if len(self._prev_shop) != 5:
            self._prev_shop = list(shop_out)
        else:
            self._prev_shop = [
                cur_s if cur_s.state != ShopSlotState.UNKNOWN else prev_s
                for prev_s, cur_s in zip(self._prev_shop, shop_out)
            ]

        snap_kwargs = dict(
            frame_index=obs.frame_index,
            timestamp_sec=obs.timestamp_sec,
            scene_valid=True,
            stage=stage_out,
            gold=gold_out,
            level=level_out,
            hp=hp_out,
            shop=shop_out,
            inferred_actions=actions,
            raw_observation=obs,
        )
        if p1_obs is not None:
            from tft_livecoach.core.schemas import P1StubObservation

            snap_kwargs["p1"] = P1StubObservation(
                traits=[t.model_dump() for t in getattr(p1_obs, "traits", [])],
                items=[it.model_dump() for it in getattr(p1_obs, "items", []) if it.state != "empty"],
                augments=[a.model_dump() for a in getattr(p1_obs, "augments", [])],
                status=ObservationStatus.OBSERVED,
            )

        snap = CausalStateSnapshot(**snap_kwargs)
        self.history.append(snap)
        return snap

    def _update_stage(self, obs: P0Observation, actions: list[InferredAction]) -> FieldObservation[str]:
        raw = obs.stage
        if raw.status == ObservationStatus.OBSERVED and raw.value is not None:
            cand_t = _stage_tuple(raw.value)
            cur_t = _stage_tuple(self._cur_stage)
            if cand_t is not None:
                # Reject impossible backward jump unless uninitialized
                if cur_t is None or cand_t >= cur_t:
                    # Reject huge forward jump > 2 stages on single frame without confirmation
                    big_jump = cur_t is not None and (cand_t[0] - cur_t[0]) > 1
                    if not raw.from_cache:
                        self._stage_buf.append(raw.value)
                    is_same_as_cur = self._cur_stage is not None and raw.value == self._cur_stage
                    confirmed = (
                        is_same_as_cur
                        or (not raw.from_cache and self._cur_stage is None and raw.confidence >= 0.72)
                        or (not raw.from_cache and not big_jump and raw.confidence >= 0.85)
                        or (
                            not raw.from_cache
                            and len(self._stage_buf) >= self.confirm_frames
                            and len(set(self._stage_buf)) == 1
                        )
                    )
                    if confirmed:
                        if self._cur_stage is not None and raw.value != self._cur_stage:
                            actions.append(
                                InferredAction(
                                    timestamp_sec=obs.timestamp_sec,
                                    frame_index=obs.frame_index,
                                    action_type="stage_advance",
                                    details={"from": self._cur_stage, "to": raw.value},
                                    confidence=raw.confidence,
                                )
                            )
                        self._cur_stage = raw.value
                        self._cur_stage_ts = obs.timestamp_sec
                        return raw
        # Carry forward only briefly as INFERRED; otherwise UNKNOWN
        if self._cur_stage is not None and (obs.timestamp_sec - self._cur_stage_ts) <= self.max_stale_sec:
            return FieldObservation(
                value=self._cur_stage,
                status=ObservationStatus.INFERRED,
                confidence=0.6,
                raw_text=raw.raw_text,
                reason="causal_carry_forward",
            )
        return FieldObservation(status=ObservationStatus.UNKNOWN, raw_text=raw.raw_text, reason=raw.reason or "unobserved")

    def _update_level(self, obs: P0Observation, actions: list[InferredAction]) -> FieldObservation[int]:
        raw = obs.level
        if raw.status == ObservationStatus.OBSERVED and raw.value is not None:
            val = int(raw.value)
            if 1 <= val <= 11:
                if self._cur_level is None or val >= self._cur_level:
                    # Level almost always increases by +1 (occasionally +2 with fast clicks)
                    big_jump = self._cur_level is not None and (val - self._cur_level) > 2
                    if not raw.from_cache:
                        self._level_buf.append(val)
                    is_same_as_cur = self._cur_level is not None and val == self._cur_level
                    confirmed = (
                        is_same_as_cur
                        or (not raw.from_cache and not big_jump and raw.confidence >= 0.80)
                        or (
                            not raw.from_cache
                            and len(self._level_buf) >= self.confirm_frames
                            and len(set(self._level_buf)) == 1
                        )
                    )
                    if confirmed:
                        if self._cur_level is not None and val > self._cur_level:
                            actions.append(
                                InferredAction(
                                    timestamp_sec=obs.timestamp_sec,
                                    frame_index=obs.frame_index,
                                    action_type="level_up",
                                    details={"from": self._cur_level, "to": val},
                                    confidence=raw.confidence,
                                )
                            )
                        self._cur_level = val
                        self._cur_level_ts = obs.timestamp_sec
                        return raw
        if self._cur_level is not None and (obs.timestamp_sec - self._cur_level_ts) <= self.max_stale_sec:
            return FieldObservation(
                value=self._cur_level,
                status=ObservationStatus.INFERRED,
                confidence=0.6,
                raw_text=raw.raw_text,
                reason="causal_carry_forward",
            )
        return FieldObservation(status=ObservationStatus.UNKNOWN, raw_text=raw.raw_text, reason=raw.reason or "unobserved")

    def _update_hp(self, obs: P0Observation, actions: list[InferredAction]) -> FieldObservation[int]:
        raw = obs.hp
        if raw.status == ObservationStatus.OBSERVED and raw.value is not None:
            val = int(raw.value)
            if 0 <= val <= 130:
                # Require 2 independent fresh frames (from_cache=False) for suspicious heal (> +10)
                # OR extreme single-frame drop (< -28, e.g. 64->1 transient digit truncation).
                # Cached replays (from_cache=True) can NEVER supply a confirmation vote for a new value.
                delta = (val - self._cur_hp) if self._cur_hp is not None else 0
                suspicious_jump = self._cur_hp is not None and (delta > 10 or delta < -28)
                is_same_as_cur = self._cur_hp is not None and val == self._cur_hp
                if not raw.from_cache:
                    self._hp_buf.append(val)
                confirmed = (
                    is_same_as_cur
                    or (not raw.from_cache and not suspicious_jump and raw.confidence >= 0.72)
                    or (
                        not raw.from_cache
                        and len(self._hp_buf) >= self.confirm_frames
                        and len(set(self._hp_buf)) == 1
                    )
                )
                if confirmed:
                    if self._cur_hp is not None and val != self._cur_hp:
                        actions.append(
                            InferredAction(
                                timestamp_sec=obs.timestamp_sec,
                                frame_index=obs.frame_index,
                                action_type="hp_change",
                                details={"from": self._cur_hp, "to": val, "delta": val - self._cur_hp},
                                confidence=raw.confidence,
                            )
                        )
                    self._cur_hp = val
                    self._cur_hp_ts = obs.timestamp_sec
                    return raw
        if self._cur_hp is not None and (obs.timestamp_sec - self._cur_hp_ts) <= self.max_stale_sec:
            return FieldObservation(
                value=self._cur_hp,
                status=ObservationStatus.INFERRED,
                confidence=0.6,
                raw_text=raw.raw_text,
                reason="causal_carry_forward",
            )
        return FieldObservation(status=ObservationStatus.UNKNOWN, raw_text=raw.raw_text, reason=raw.reason or "unobserved")

    def _update_gold(self, obs: P0Observation, actions: list[InferredAction]) -> FieldObservation[int]:
        raw = obs.gold
        if raw.status == ObservationStatus.OBSERVED and raw.value is not None:
            val = int(raw.value)
            if 0 <= val <= 300:
                delta = (val - self._cur_gold) if self._cur_gold is not None else 0
                shop_all_unknown = bool(obs.shop) and all(s.state == ShopSlotState.UNKNOWN for s in obs.shop)
                suspicious_gold = self._cur_gold is not None and abs(delta) >= 35 and (
                    shop_all_unknown or raw.confidence < 0.88
                )
                is_same_as_cur = self._cur_gold is not None and val == self._cur_gold
                if not hasattr(self, "_gold_buf"):
                    self._gold_buf: deque[int] = deque(maxlen=self.confirm_frames)
                if not raw.from_cache:
                    self._gold_buf.append(val)
                confirmed = (
                    is_same_as_cur
                    or (not raw.from_cache and not suspicious_gold)
                    or (
                        not raw.from_cache
                        and len(self._gold_buf) >= self.confirm_frames
                        and len(set(self._gold_buf)) == 1
                    )
                )
                if confirmed:
                    if self._cur_gold is not None and val != self._cur_gold:
                        actions.append(
                            InferredAction(
                                timestamp_sec=obs.timestamp_sec,
                                frame_index=obs.frame_index,
                                action_type="gold_change",
                                details={"from": self._cur_gold, "to": val, "delta": val - self._cur_gold},
                                confidence=raw.confidence,
                            )
                        )
                    self._cur_gold = val
                    self._cur_gold_ts = obs.timestamp_sec
                    return raw
                if self._cur_gold is not None and (obs.timestamp_sec - self._cur_gold_ts) <= self.max_stale_sec:
                    return FieldObservation(
                        value=self._cur_gold,
                        status=ObservationStatus.INFERRED,
                        confidence=0.6,
                        raw_text=raw.raw_text,
                        reason="causal_gold_glitch_guard",
                    )
        return FieldObservation(status=ObservationStatus.UNKNOWN, raw_text=raw.raw_text, reason=raw.reason or "unobserved")

    def _infer_shop_actions(
        self,
        obs: P0Observation,
        cur_shop: list[ShopSlotObservation],
        actions: list[InferredAction],
    ) -> None:
        if len(self._prev_shop) != 5 or len(cur_shop) != 5:
            return
        changed_champs = 0
        bought_slots: list[dict] = []
        for prev_s, cur_s in zip(self._prev_shop, cur_shop):
            if prev_s.state == ShopSlotState.CHAMPION and cur_s.state == ShopSlotState.EMPTY_OR_BOUGHT:
                bought_slots.append(
                    {
                        "slot": cur_s.slot_index,
                        "champion_name": prev_s.champion_name,
                        "champion_id": prev_s.champion_id,
                        "cost": prev_s.cost,
                    }
                )
            elif (
                (
                    prev_s.state == ShopSlotState.CHAMPION
                    and cur_s.state == ShopSlotState.CHAMPION
                    and prev_s.champion_name != cur_s.champion_name
                )
                or (
                    prev_s.state == ShopSlotState.EMPTY_OR_BOUGHT
                    and cur_s.state == ShopSlotState.CHAMPION
                )
            ):
                changed_champs += 1

        if changed_champs >= 3:
            actions.append(
                InferredAction(
                    timestamp_sec=obs.timestamp_sec,
                    frame_index=obs.frame_index,
                    action_type="refresh",
                    details={"changed_slots": changed_champs},
                    confidence=0.8,
                )
            )
        elif bought_slots:
            for b in bought_slots:
                actions.append(
                    InferredAction(
                        timestamp_sec=obs.timestamp_sec,
                        frame_index=obs.frame_index,
                        action_type="buy",
                        details=b,
                        confidence=0.75,
                    )
                )
