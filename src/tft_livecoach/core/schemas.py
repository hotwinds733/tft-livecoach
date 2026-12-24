"""Core strongly-typed schemas for TFT-LiveCoach Phase 1 perception & causal state."""

from __future__ import annotations

from enum import Enum
from typing import Any, Generic, Literal, Optional, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


class ObservationStatus(str, Enum):
    """Explicit epistemic status required by Codex architecture review."""

    OBSERVED = "observed"
    INFERRED = "inferred"
    UNKNOWN = "unknown"


class FieldObservation(BaseModel, Generic[T]):
    """A single recognized scalar field with confidence and provenance."""

    value: Optional[T] = None
    status: ObservationStatus = ObservationStatus.UNKNOWN
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    raw_text: str = ""
    reason: str = ""
    from_cache: bool = False


class ShopSlotState(str, Enum):
    CHAMPION = "champion"
    EMPTY_OR_BOUGHT = "empty_or_bought"
    UNKNOWN = "unknown"


class ShopSlotObservation(BaseModel):
    """Single shop slot (0..4) recognition output."""

    slot_index: int = Field(ge=0, le=4)
    state: ShopSlotState = ShopSlotState.UNKNOWN
    status: ObservationStatus = ObservationStatus.UNKNOWN
    champion_id: Optional[str] = None
    champion_name: Optional[str] = None
    cost: Optional[int] = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    ocr_text: str = ""
    ocr_score: float = 0.0
    visual_match_id: Optional[str] = None
    visual_score: float = 0.0
    reason: str = ""
    from_cache: bool = False


class ROIRect(BaseModel):
    """Normalized rectangle inside the virtual 16:9 game viewport (0.0..1.0)."""

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    w: float = Field(gt=0.0, le=1.0)
    h: float = Field(gt=0.0, le=1.0)
    label: str = ""
    group: str = "p0"


class P0Observation(BaseModel):
    """Phase 1 P0 recognition result for one single frame (strictly single-frame)."""

    frame_index: int
    timestamp_sec: float
    source_id: str = ""
    frame_width: int = 0
    frame_height: int = 0
    scene_valid: bool = True
    scene_reason: str = ""

    stage: FieldObservation[str] = Field(default_factory=FieldObservation)
    gold: FieldObservation[int] = Field(default_factory=FieldObservation)
    level: FieldObservation[int] = Field(default_factory=FieldObservation)
    hp: FieldObservation[int] = Field(default_factory=FieldObservation)
    shop: list[ShopSlotObservation] = Field(default_factory=list)

    latency_ms: float = 0.0
    sub_latencies_ms: dict[str, float] = Field(default_factory=dict)


class P1StubObservation(BaseModel):
    """Placeholder schema for P1 (traits, items, augments) to be expanded after P0."""

    traits: list[dict[str, Any]] = Field(default_factory=list)
    items: list[dict[str, Any]] = Field(default_factory=list)
    augments: list[dict[str, Any]] = Field(default_factory=list)
    status: ObservationStatus = ObservationStatus.UNKNOWN


class P2StubObservation(BaseModel):
    """Placeholder schema for P2 (board units, bench, stars, item ownership, hexes)."""

    board_units: list[dict[str, Any]] = Field(default_factory=list)
    bench_units: list[dict[str, Any]] = Field(default_factory=list)
    status: ObservationStatus = ObservationStatus.UNKNOWN


class InferredAction(BaseModel):
    """Player action inferred strictly causally from frame t-1 -> t."""

    timestamp_sec: float
    frame_index: int
    action_type: Literal["buy", "refresh", "level_up", "stage_advance", "hp_change", "gold_change"]
    status: ObservationStatus = ObservationStatus.INFERRED
    details: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class CausalStateSnapshot(BaseModel):
    """Strictly causal state at timestamp t (only depends on observations <= t)."""

    frame_index: int
    timestamp_sec: float
    scene_valid: bool = True

    stage: FieldObservation[str] = Field(default_factory=FieldObservation)
    gold: FieldObservation[int] = Field(default_factory=FieldObservation)
    level: FieldObservation[int] = Field(default_factory=FieldObservation)
    hp: FieldObservation[int] = Field(default_factory=FieldObservation)
    shop: list[ShopSlotObservation] = Field(default_factory=list)

    p1: P1StubObservation = Field(default_factory=P1StubObservation)
    p2: P2StubObservation = Field(default_factory=P2StubObservation)

    inferred_actions: list[InferredAction] = Field(default_factory=list)
    raw_observation: Optional[P0Observation] = None
