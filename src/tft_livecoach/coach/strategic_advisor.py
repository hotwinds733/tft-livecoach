"""Phase 4 Text-Only Strategic Advisor (Gemini 2.5 Flash on key rounds / hotkey + Local Deterministic Fallback).

Strictly adheres to user requirements & cost/safety guardrails:
- Text-only prompts (NO TTS / voice audio): outputs 1 concise headline + 2~3 razor-sharp Chinese bullets.
- Hard rate-limiting & cost caps:
  - Minimum cooldown (`min_interval_sec=25.0s`) between Gemini API calls.
  - Key-round auto-trigger (`2-1`, `3-2`, `4-2`, `5-1`) fires at most ONCE per key round per match.
  - Hard per-match API cap (`max_calls_per_match=12`) so quota can never run away.
- API key strictly via `os.environ["GEMINI_API_KEY"]` (never stored in files or git).
- Seamless deterministic local fallback (`source="local_fallback"`) when `GEMINI_API_KEY` is unset
  or unreachable, so the strategic text overlay always works immediately at `< 1 ms`.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Literal, Optional

from pydantic import BaseModel, Field

from tft_livecoach.coach.tactical_coach import TacticalAdvice

KEY_STRATEGIC_STAGES: frozenset[str] = frozenset({"2-1", "3-2", "4-2", "5-1"})


class StrategicTextAdvice(BaseModel):
    """Glanceable 2~3 bullet Chinese strategic text prompt (zero TTS)."""

    stage: Optional[str] = None
    trigger_reason: Literal["key_round_auto", "manual_hotkey", "cooldown_cache"] = "manual_hotkey"
    source: Literal["gemini", "local_fallback", "cache"] = "local_fallback"
    model: str = "local_deterministic_v1"

    summary: str = ""
    bullets: list[str] = Field(default_factory=list)
    risk_alert: Optional[str] = None
    recommended_comp: Optional[str] = None

    latency_ms: float = 0.0
    calls_used_this_match: int = 0
    cooldown_remaining_sec: float = 0.0
    note: str = ""


def _build_compact_state_payload(advice: TacticalAdvice, p1: Optional[object] = None, p2: Optional[object] = None) -> dict:
    """Distill P0+P1+P2+Local Advice into a tiny (~350-token) structured JSON for Gemini."""
    active_traits = []
    items = []
    augs = []
    if p1 is not None:
        active_traits = [
            f"{t.trait_name}({t.count or '?'})"
            for t in getattr(p1, "traits", [])
            if getattr(t, "active", False) and getattr(t, "trait_name", None)
        ]
        items = [
            it.item_name
            for it in getattr(p1, "items", [])
            if getattr(it, "state", "") == "item" and getattr(it, "item_name", None)
        ]
        if getattr(p1, "augment_modal_open", False):
            augs = [
                f"{a.augment_name}[{a.tier}]"
                for a in getattr(p1, "augments", [])
                if getattr(a, "augment_name", None)
            ]

    board_units = []
    bench_units = []
    if p2 is not None:
        board_units = [
            f"{u.champion_name or '?'}({u.star_level}★)"
            for u in getattr(p2, "board_units", [])
        ]
        bench_units = [
            f"{u.champion_name or '?'}({u.star_level}★)"
            for u in getattr(p2, "bench_units", [])
        ]

    top_comps = [
        {
            "name": c.comp_name,
            "fit": c.fit_score,
            "owned": c.owned_units[:4],
            "missing": c.missing_units[:4],
            "shop_hits": c.shop_hits,
        }
        for c in getattr(advice, "comp_routes", [])[:3]
    ]

    pos_info = None
    pos_adv = getattr(advice, "positioning_advice", None)
    if pos_adv is not None:
        pos_info = {
            "scout_basis": pos_adv.scout_basis,
            "own_carry": pos_adv.own_carry_label,
            "opponent": pos_adv.opponent_summary,
            "recommended_corner": pos_adv.recommended_carry_corner,
            "alerts": pos_adv.alerts,
        }

    return {
        "season": "CN PC TFT Set 19 (棱彩音乐盛典 / 16.24)",
        "stage": advice.stage,
        "gold": advice.gold,
        "level": advice.level,
        "hp": advice.hp,
        "active_traits": active_traits,
        "bench_items": items,
        "craftable_slams": [s.item_name for s in advice.item_slams[:3]],
        "augment_choices": augs,
        "board_units": board_units,
        "bench_units": bench_units,
        "top_comp_routes": top_comps,
        "positioning": pos_info,
        "local_economy_call": advice.economy_summary,
        "warnings": advice.warnings[:2],
    }


def _build_local_strategic_fallback(
    advice: TacticalAdvice,
    trigger_reason: Literal["key_round_auto", "manual_hotkey", "cooldown_cache"],
    calls_used: int,
    note: str = "",
) -> StrategicTextAdvice:
    """Zero-network deterministic 3-bullet Chinese strategic text card (<1ms)."""
    top_comp = advice.comp_routes[0] if getattr(advice, "comp_routes", None) else None
    pos_adv = getattr(advice, "positioning_advice", None)
    stage_tag = f"[{advice.stage}] " if advice.stage else ""

    bullets: list[str] = []
    if advice.economy_summary:
        bullets.append(f"运营节奏：{advice.economy_summary}")

    if top_comp is not None:
        gap_txt = "、".join(top_comp.missing_units[:3]) if top_comp.missing_units else "核心已齐"
        shop_txt = f"（商店正刷到：{'、'.join(top_comp.shop_hits[:2])}，立刻拿下！）" if top_comp.shop_hits else ""
        bullets.append(
            f"首选路线：{top_comp.comp_name}（契合度 {top_comp.fit_score:.0f}）— 缺口：{gap_txt}{shop_txt}"
        )

    if advice.augment_advice and advice.augment_advice.recommended_name:
        bullets.append(f"海克斯推荐：优先拿【{advice.augment_advice.recommended_name}】。")
    elif pos_adv is not None and pos_adv.scout_basis != "own_board_geometry_only" and pos_adv.tips:
        bullets.append(f"侦察站位：{pos_adv.tips[0]}")
    elif advice.item_slams:
        s0 = advice.item_slams[0]
        bullets.append(f"合装建议：立刻合【{s0.item_name}】（{'+'.join(s0.component_names)}），别空等神装掉血。")
    elif pos_adv is not None and pos_adv.tips:
        bullets.append(f"站位建议：{pos_adv.tips[0]}")
    elif top_comp is not None:
        bullets.append(f"过渡与出装：{top_comp.tempo_plan}；主C优先 {' / '.join(top_comp.recommended_items[:2])}。")

    risk = advice.warnings[0] if advice.warnings else None
    if top_comp is not None:
        summary = f"{stage_tag}主走{top_comp.comp_name.split('（')[0]} · {advice.headline[:22]}"
    else:
        summary = f"{stage_tag}{advice.headline[:34]}"

    return StrategicTextAdvice(
        stage=advice.stage,
        trigger_reason=trigger_reason,
        source="local_fallback",
        model="local_deterministic_v1",
        summary=summary,
        bullets=bullets[:3],
        risk_alert=risk,
        recommended_comp=top_comp.comp_name if top_comp else None,
        latency_ms=0.2,
        calls_used_this_match=calls_used,
        note=note or "本地结构化战略建议（配置环境变量 GEMINI_API_KEY 后自动启用 Gemini 2.5 Flash 深度复盘）",
    )


class StrategicTextAdvisor:
    """Rate-limited, text-only strategic advisor backed by Gemini 2.5 Flash with local fallback."""

    def __init__(
        self,
        model_name: str = "gemini-2.5-flash",
        min_interval_sec: float = 25.0,
        max_calls_per_match: int = 12,
        timeout_sec: float = 8.0,
        api_key_env: str = "GEMINI_API_KEY",
    ) -> None:
        self.model_name = model_name
        self.min_interval_sec = min_interval_sec
        self.max_calls_per_match = max_calls_per_match
        self.timeout_sec = timeout_sec
        self.api_key_env = api_key_env

        self._last_call_mono: float = -1e9
        self._calls_used: int = 0
        self._triggered_key_stages: set[str] = set()
        self._last_advice: Optional[StrategicTextAdvice] = None

    def reset_match(self) -> None:
        self._last_call_mono = -1e9
        self._calls_used = 0
        self._triggered_key_stages.clear()
        self._last_advice = None

    def should_auto_trigger(self, stage: Optional[str]) -> bool:
        """Return True at most ONCE per key round (`2-1`, `3-2`, `4-2`, `5-1`) per match."""
        if not stage or stage not in KEY_STRATEGIC_STAGES:
            return False
        return stage not in self._triggered_key_stages

    def _call_gemini_rest(self, api_key: str, state_payload: dict) -> dict:
        prompt = (
            "你是国服《云顶之弈》S19（棱彩音乐盛典）王者局实时文字军师。"
            "请仅根据下方结构化局势 JSON，给出极其简短、一眼看完的实战决策文字（绝不废话、绝不虚构未观测数据）。\n"
            "严格返回 JSON 对象（不要 markdown 代码块），字段如下：\n"
            '{"summary":"25字以内的一句话核心结论","bullets":["运营/经济建议(<=32字)","阵容/拿牌/转阵建议(<=32字)","装备/海克斯建议(<=32字)"],"risk_alert":"可选1句风险预警或null"}\n\n'
            f"当前局势 JSON:\n{json.dumps(state_payload, ensure_ascii=False)}"
        )
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_name}:generateContent?key={api_key}"
        )
        body = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.25,
                "maxOutputTokens": 320,
                "responseMimeType": "application/json",
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        text = raw["candidates"][0]["content"]["parts"][0]["text"].strip()
        if text.startswith("```"):
            text = text.strip("`").lstrip("json").strip()
        return json.loads(text)

    def advise(
        self,
        tactical_advice: TacticalAdvice,
        p1: Optional[object] = None,
        p2: Optional[object] = None,
        *,
        manual: bool = True,
        force_local: bool = False,
    ) -> StrategicTextAdvice:
        """Generate crisp 2~3 bullet strategic text advice with strict debounce & quota guardrails."""
        t0 = time.perf_counter()
        stage = tactical_advice.stage
        trigger_reason: Literal["key_round_auto", "manual_hotkey", "cooldown_cache"] = (
            "manual_hotkey" if manual else "key_round_auto"
        )

        if not manual and stage in KEY_STRATEGIC_STAGES:
            self._triggered_key_stages.add(stage)

        now = time.monotonic()
        elapsed = now - self._last_call_mono
        api_key = "" if force_local else os.environ.get(self.api_key_env, "").strip()

        # Respect cooldown if we already have a recent Gemini response
        if api_key and self._last_advice is not None and self._last_advice.source == "gemini" and elapsed < self.min_interval_sec:
            rem = round(self.min_interval_sec - elapsed, 1)
            return self._last_advice.model_copy(
                update={
                    "trigger_reason": "cooldown_cache",
                    "source": "cache",
                    "cooldown_remaining_sec": rem,
                    "note": f"防抖冷却中（剩余 {rem}s），展示上一条 Gemini 战略建议。",
                }
            )

        if not api_key:
            res = _build_local_strategic_fallback(tactical_advice, trigger_reason, self._calls_used)
            self._last_advice = res
            return res

        if self._calls_used >= self.max_calls_per_match:
            res = _build_local_strategic_fallback(
                tactical_advice,
                trigger_reason,
                self._calls_used,
                note=f"已达单局 Gemini 调用安全上限（{self.max_calls_per_match} 次），自动切回本地零成本建议。",
            )
            self._last_advice = res
            return res

        payload = _build_compact_state_payload(tactical_advice, p1=p1, p2=p2)
        try:
            parsed = self._call_gemini_rest(api_key, payload)
            self._last_call_mono = time.monotonic()
            self._calls_used += 1
            bullets = [str(b).strip() for b in (parsed.get("bullets") or []) if str(b).strip()][:3]
            top_comp = tactical_advice.comp_routes[0].comp_name if getattr(tactical_advice, "comp_routes", None) else None
            res = StrategicTextAdvice(
                stage=stage,
                trigger_reason=trigger_reason,
                source="gemini",
                model=self.model_name,
                summary=str(parsed.get("summary") or tactical_advice.headline).strip(),
                bullets=bullets or [tactical_advice.economy_summary],
                risk_alert=(str(parsed["risk_alert"]).strip() if parsed.get("risk_alert") else None),
                recommended_comp=top_comp,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                calls_used_this_match=self._calls_used,
                note=f"Gemini ({self.model_name}) 实时战略文字建议（本局已用 {self._calls_used}/{self.max_calls_per_match} 次）",
            )
            self._last_advice = res
            return res
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError, json.JSONDecodeError) as exc:
            res = _build_local_strategic_fallback(
                tactical_advice,
                trigger_reason,
                self._calls_used,
                note=f"Gemini 暂不可用（{type(exc).__name__}），已无缝降级为本地战略文字建议。",
            )
            res.latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            self._last_advice = res
            return res
