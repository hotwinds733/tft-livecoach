"""Phase 2 Local Tactical Decision Engine MVP (<2ms pure-local real-time coaching).

Consumes strictly causal P0 + P1 observations (stage, gold, level, hp, shop, items, traits, augments)
and produces structured, actionable Chinese coaching advice with explicit provenance.

Epistemic honesty:
- Item recipes are cross-verified against official Data Dragon 16.24.1 & CommunityDragon.
- Augment descriptions are loaded verbatim from official Data Dragon 16.24.1 zh_CN.
- Tactical rankings are tagged `local_tactical_rules_v1` (heuristic tempo/synergy rules, NOT
  fabricated Riot average placement statistics; empirical winrate tables arrive in Phase 3).
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field

from tft_livecoach.coach.comp_recommender import (
    CompRouteRecommendation,
    CompRouteRecommender,
)
from tft_livecoach.coach.item_recipes import (
    BASE_COMPONENTS,
    ItemSlamRecommendation,
    recommend_item_slams,
)
from tft_livecoach.coach.meta_brain import HighEloMetaBrain
from tft_livecoach.coach.positioning_advisor import (
    PositioningAdvice,
    analyze_positioning,
)
from tft_livecoach.core.schemas import (
    CausalStateSnapshot,
    ObservationStatus,
    P0Observation,
    ShopSlotState,
)
from tft_livecoach.vision.p1_recognizer import P1Observation


class ShopHighlight(BaseModel):
    slot_index: int = Field(ge=0, le=4)
    champion_name: str
    cost: Optional[int] = None
    tag: Literal["shop_pair", "comp_core", "high_cost_carry", "affordable_flex"]
    affordable: bool = True
    reason: str


class AugmentCardAdvice(BaseModel):
    card_index: int = Field(ge=0, le=2)
    augment_id: Optional[str] = None
    augment_name: str
    tier: str = "unknown"
    category: Literal["economy", "combat", "items", "emblem", "utility"] = "utility"
    score: float = 0.0
    rank: int = 1
    description: str = ""
    reasons: list[str] = Field(default_factory=list)


class AugmentModalAdvice(BaseModel):
    recommended_card_index: Optional[int] = None
    recommended_name: Optional[str] = None
    cards: list[AugmentCardAdvice] = Field(default_factory=list)
    summary: str = ""
    stats_source: str = "heuristic_context_v1 (Riot API omits augments by policy)"


class TacticalAdvice(BaseModel):
    """Complete single-tick local tactical advice (<2ms CPU, zero network wait)."""

    frame_index: int = 0
    timestamp_sec: float = 0.0
    stage: Optional[str] = None
    gold: Optional[int] = None
    level: Optional[int] = None
    hp: Optional[int] = None
    is_key_round: bool = False

    headline: str = ""
    economy_action: Literal[
        "save_interest",
        "level_up",
        "slow_roll",
        "roll_down_stabilize",
        "all_in_panic",
        "wait",
    ] = "wait"
    economy_summary: str = ""
    interest_gold: Optional[int] = None
    gold_to_next_interest: Optional[int] = None

    shop_highlights: list[ShopHighlight] = Field(default_factory=list)
    item_slams: list[ItemSlamRecommendation] = Field(default_factory=list)
    comp_routes: list[CompRouteRecommendation] = Field(default_factory=list)
    positioning_advice: Optional[PositioningAdvice] = None
    expected_placement: Optional[float] = None
    top4_prob_pct: Optional[float] = None
    meta_patch: Optional[str] = None
    has_remover: bool = False
    augment_advice: Optional[AugmentModalAdvice] = None
    warnings: list[str] = Field(default_factory=list)

    provenance: str = "local_tactical_rules_v1"
    latency_ms: float = 0.0


def _parse_stage(stage: Optional[str]) -> tuple[int, int]:
    if not stage or "-" not in stage:
        return (0, 0)
    try:
        a, b = stage.split("-", 1)
        return (int(a), int(b))
    except ValueError:
        return (0, 0)


class TacticalCoach:
    """Fast, pure-local Phase 2/3 tactical advisor combining P0 + P1 + P2 observations."""

    def __init__(
        self,
        ddragon_dir: str | Path = "data/static/ddragon",
        meta_stats_path: Optional[str | Path] = None,
    ) -> None:
        self.ddragon_dir = Path(ddragon_dir)
        self._aug_descriptions: dict[str, str] = {}
        self._load_augment_descriptions()
        stats_fp = Path(meta_stats_path) if meta_stats_path is not None else (self.ddragon_dir.parent / "meta_s19_high_elo.json")
        self.meta_brain = HighEloMetaBrain(stats_path=stats_fp)
        self.comp_recommender = CompRouteRecommender(ddragon_dir=self.ddragon_dir, meta_brain=self.meta_brain)

    def _load_augment_descriptions(self) -> None:
        fp = self.ddragon_dir / "tft-augments.json"
        if not fp.exists():
            return
        raw = json.loads(fp.read_text(encoding="utf-8")).get("data", {})
        for aid, info in raw.items():
            self._aug_descriptions[aid] = (info.get("description") or "").strip()

    def advise(
        self,
        p0: P0Observation | CausalStateSnapshot,
        p1: Optional[P1Observation] = None,
        p2: Optional[object] = None,
    ) -> TacticalAdvice:
        t0 = time.perf_counter()

        stage = p0.stage.value if p0.stage.status != ObservationStatus.UNKNOWN else None
        gold = p0.gold.value if p0.gold.status != ObservationStatus.UNKNOWN else None
        level = p0.level.value if p0.level.status != ObservationStatus.UNKNOWN else None
        hp = p0.hp.value if p0.hp.status != ObservationStatus.UNKNOWN else None

        warnings: list[str] = []

        # 1. Economy & Tempo Decision
        econ_action, econ_summary, interest, to_next = self._advise_economy(stage, gold, level, hp, warnings)

        # 2. Shop Highlights (pairs + high-cost hits)
        shop_highlights = self._advise_shop(p0.shop, gold, level)

        # 3. Item Bench Slams & Consumables (from P1)
        active_traits: list[str] = []
        active_trait_counts: dict[str, int] = {}
        displayed_traits: set[str] = set()
        observed_items: list[str] = []
        has_remover = False
        if p1 is not None:
            for t in p1.traits:
                if t.status != ObservationStatus.UNKNOWN and t.trait_name:
                    tname = t.trait_name.strip()
                    displayed_traits.add(tname)
                    if t.active:
                        active_traits.append(tname)
                        active_trait_counts[tname] = int(t.count or 1)
            for it in p1.items:
                if it.state == "item" and it.item_id:
                    observed_items.append(it.item_id)
                    if "ItemRemover" in it.item_id:
                        has_remover = True

        # 3a. Board cap check & owned champion set from P2 (extracted before item slams for holder-specific Delta!)
        owned_champions: set[str] = set()
        board_units_list: list[object] = []
        if p2 is not None:
            board_units_list = list(getattr(p2, "board_units", []))
            for u in board_units_list + list(getattr(p2, "bench_units", [])):
                cname = getattr(u, "champion_name", None)
                if cname:
                    owned_champions.add(str(cname))
            if getattr(p2, "phase", None) == "prep":
                b_cnt = len(board_units_list)
                bench_cnt = len(getattr(p2, "bench_units", []))
                if level is not None and b_cnt < level and bench_cnt > 0:
                    warnings.append(f"棋盘人口未上满（场上 {b_cnt} / 等级 {level}），备战席还有 {bench_cnt} 个棋子可补上场！")
                for w in getattr(p2, "warnings", []):
                    if w not in warnings:
                        warnings.append(w)

        # 3b. Pure-Python LightGBM + Ridge Expected Placement Prediction (<0.5ms)
        exp_pl: Optional[float] = None
        top4_prob: Optional[float] = None
        meta_patch: Optional[str] = None
        prov = "local_tactical_rules_v1"
        board_context: Optional[dict] = None
        if self.meta_brain.loaded:
            prov = self.meta_brain.provenance_tag
            meta_patch = str(self.meta_brain.meta.get("patch") or "V19.2")
            pred = self.meta_brain.predict_board_placement(
                level=level,
                active_trait_counts=active_trait_counts,
                board_units=board_units_list,
                observed_item_ids=observed_items,
            )
            if pred is not None:
                exp_pl = pred.expected_placement
                top4_prob = pred.top4_prob_pct
                board_context = {
                    "base_pred": exp_pl,
                    "level": level,
                    "active_trait_counts": active_trait_counts,
                    "board_units": board_units_list,
                    "observed_item_ids": observed_items,
                }

        item_slams = recommend_item_slams(
            observed_items,
            active_traits,
            stage=stage,
            hp=hp,
            top_k=3,
            meta_brain=self.meta_brain,
            candidate_holders=sorted(owned_champions),
            board_context=board_context,
        )
        comp_count = sum(1 for iid in observed_items if iid in BASE_COMPONENTS)
        if comp_count >= 4:
            if has_remover:
                warnings.append(f"备战区积压 {comp_count} 件散件且有拆卸器：立刻合 1~2 件打工装稳血，后期无损拆给主C！")
            else:
                warnings.append(f"备战区积压 {comp_count} 件散件：建议立即合 1 件泛用装保血，避免空等神装掉血。")
        elif has_remover and item_slams:
            item_slams[0] = item_slams[0].model_copy(
                update={"reason": item_slams[0].reason + "（备战区有拆卸器，可放心先合打工）"}
            )

        # 3c. Dynamic Top-3 Set 19 Comp Routes (<0.5ms CPU)
        shop_champs = [
            s.champion_name
            for s in p0.shop
            if s.state == ShopSlotState.CHAMPION and s.champion_name
        ]
        comp_routes = self.comp_recommender.recommend(
            active_traits=active_trait_counts,
            displayed_traits=displayed_traits,
            owned_champions=owned_champions,
            shop_champions=shop_champs,
            owned_item_ids=observed_items,
            item_slams=item_slams,
            stage=stage,
            gold=gold,
            level=level,
            hp=hp,
            top_k=3,
        )
        # Highlight shop cards that directly fill our #1 recommended comp route
        if comp_routes:
            top1 = comp_routes[0]
            already_slots = {h.slot_index for h in shop_highlights}
            top1_targets = set(top1.shop_hits)
            for s in p0.shop:
                if (
                    s.state == ShopSlotState.CHAMPION
                    and s.champion_name
                    and s.champion_name in top1_targets
                    and s.slot_index not in already_slots
                ):
                    affordable = True if (gold is None or s.cost is None) else (gold >= s.cost)
                    shop_highlights.append(
                        ShopHighlight(
                            slot_index=s.slot_index,
                            champion_name=s.champion_name,
                            cost=s.cost,
                            tag="comp_core",
                            affordable=affordable,
                            reason=f"首选路线【{top1.comp_name.split('（')[0]}】核心拼图",
                        )
                    )

        # 3d. Opponent Scouting & Positioning Text Advice (<0.5ms CPU)
        top_comp_name = comp_routes[0].comp_name if comp_routes else None
        positioning_advice = analyze_positioning(p2, stage=stage, top_comp_name=top_comp_name)
        if positioning_advice is not None:
            for al in positioning_advice.alerts:
                if al not in warnings:
                    warnings.append(al)

        # 4. Augment 3-Choice Modal Advice (from P1, only when open)
        augment_advice: Optional[AugmentModalAdvice] = None
        if p1 is not None and p1.augment_modal_open and p1.augments:
            augment_advice = self._advise_augments(p1, active_traits, stage, gold, hp)

        # 5. Synthesize 1 crisp live headline (priority: Augment > Panic All-in > Urgent Roll > Item Slam > Economy)
        headline = self._compose_headline(
            econ_action=econ_action,
            econ_summary=econ_summary,
            item_slams=item_slams,
            augment_advice=augment_advice,
            shop_highlights=shop_highlights,
            comp_count=comp_count,
        )

        is_key_round = stage in {"2-1", "3-2", "4-2", "5-1"}
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return TacticalAdvice(
            frame_index=p0.frame_index,
            timestamp_sec=p0.timestamp_sec,
            stage=stage,
            gold=gold,
            level=level,
            hp=hp,
            is_key_round=is_key_round,
            headline=headline,
            economy_action=econ_action,
            economy_summary=econ_summary,
            interest_gold=interest,
            gold_to_next_interest=to_next,
            shop_highlights=shop_highlights,
            item_slams=item_slams,
            comp_routes=comp_routes,
            positioning_advice=positioning_advice,
            expected_placement=exp_pl,
            top4_prob_pct=top4_prob,
            meta_patch=meta_patch,
            has_remover=has_remover,
            augment_advice=augment_advice,
            warnings=warnings,
            provenance=prov,
            latency_ms=latency_ms,
        )

    def _advise_economy(
        self,
        stage: Optional[str],
        gold: Optional[int],
        level: Optional[int],
        hp: Optional[int],
        warnings: list[str],
    ) -> tuple[
        Literal["save_interest", "level_up", "slow_roll", "roll_down_stabilize", "all_in_panic", "wait"],
        str,
        Optional[int],
        Optional[int],
    ]:
        if gold is None:
            return "wait", "当前金币未确认，等待下一帧稳定读取。", None, None

        interest = min(5, max(0, gold // 10))
        to_next = (10 - (gold % 10)) if gold < 50 else 0
        if gold < 50 and gold % 10 == 0:
            to_next = 10

        stg_m, stg_r = _parse_stage(stage)

        # Critical low-HP survival overrides first
        if hp is not None and hp <= 25 and gold >= 12:
            warnings.append(f"残血警报（HP={hp}, 金币={gold}）：严禁留钱吃利息，立刻花光提战力保命！")
            return (
                "all_in_panic",
                f"残血生死局（HP {hp}，手握 {gold} 金）：别存利息了，立刻全 D 找 2 星核心/拉人口锁血！",
                interest,
                to_next,
            )

        if hp is not None and hp <= 40 and stg_m >= 4 and gold >= 24:
            warnings.append(f"血量告急（HP={hp}）且手握 {gold} 金，建议本回合大 D 锁血。")
            return (
                "roll_down_stabilize",
                f"HP {hp} 偏低、{gold} 金充足：立刻 D 牌补齐关键 2 星前排与主C，先锁血再谈上人口。",
                interest,
                to_next,
            )

        # Standard TFT stage tempo checkpoints
        if (stg_m, stg_r) == (2, 1):
            if level is not None and level <= 3 and gold >= 4:
                return (
                    "level_up",
                    f"2-1 关键节点（{gold} 金，当前 {level} 级）：战力不错/装备好可拉 4 级保连胜；走连败则留钱冲 10 利息。",
                    interest,
                    to_next,
                )
        elif (stg_m, stg_r) == (2, 5):
            if level is not None and level <= 4 and gold >= 8:
                return (
                    "level_up",
                    f"2-5 节点（{gold} 金，{level} 级）：连胜局直接拉 5 级保节奏；否则存钱吃满利息。",
                    interest,
                    to_next,
                )
        elif (stg_m, stg_r) == (3, 2):
            if level is not None and level <= 5 and gold >= 16:
                return (
                    "level_up",
                    f"3-2 节点（{gold} 金，{level} 级）：标准节奏拉 6 级补羁绊；若血量 <65 可小 D 10~15 金稳血。",
                    interest,
                    to_next,
                )
        elif stg_m == 4 and stg_r in (1, 2):
            if level is not None and level == 7 and gold >= 36:
                return (
                    "level_up",
                    f"{stage} 关键转阵节点（{gold} 金，7 级）：经济充裕，可冲 8 级大 D 成型 4 费主C阵容。",
                    interest,
                    to_next,
                )
            if level is not None and level >= 8 and gold >= 30:
                return (
                    "roll_down_stabilize",
                    f"{stage} 已 8 级手握 {gold} 金：启动搜牌找 2 星 4 费核心与关键羁绊。",
                    interest,
                    to_next,
                )

        # General interest & slow-roll discipline
        if gold >= 50:
            surplus = gold - 50
            if level is not None and level >= 8:
                return (
                    "slow_roll",
                    f"满 50 利息（溢出 {surplus} 金，{level} 级）：用 50 以上溢出经济慢 D 提质量或攒钱冲 9 级。",
                    interest,
                    0,
                )
            return (
                "slow_roll",
                f"满 50 利息（溢出 {surplus} 金）：吃满 +5 利息，用多余金币拉人口或慢 D 追核心 3 星。",
                interest,
                0,
            )

        if to_next is not None and to_next <= 3 and gold >= 7:
            next_tier = ((gold // 10) + 1) * 10
            return (
                "save_interest",
                f"当前 {gold} 金（利息 +{interest}），仅差 {to_next} 金吃 {next_tier} 利息，无关键卡建议先存钱。",
                interest,
                to_next,
            )

        return (
            "save_interest",
            f"当前 {gold} 金（利息 +{interest}，距下一档差 {to_next} 金），保持经济节奏，优先拿体系对子。",
            interest,
            to_next,
        )

    @staticmethod
    def _advise_shop(shop: list, gold: Optional[int], level: Optional[int]) -> list[ShopHighlight]:
        visible = [
            s
            for s in shop
            if s.state == ShopSlotState.CHAMPION and s.champion_name
        ]
        if not visible:
            return []

        name_counts = Counter(s.champion_name for s in visible)
        highlights: list[ShopHighlight] = []
        for s in visible:
            affordable = True if (gold is None or s.cost is None) else (gold >= s.cost)
            if name_counts[s.champion_name] >= 2:
                highlights.append(
                    ShopHighlight(
                        slot_index=s.slot_index,
                        champion_name=s.champion_name,
                        cost=s.cost,
                        tag="shop_pair",
                        affordable=affordable,
                        reason=f"同商店出现 {name_counts[s.champion_name]} 张【{s.champion_name}】，买下直接听牌/凑 2 星",
                    )
                )
            elif s.cost is not None and s.cost >= 5:
                highlights.append(
                    ShopHighlight(
                        slot_index=s.slot_index,
                        champion_name=s.champion_name,
                        cost=s.cost,
                        tag="high_cost_carry",
                        affordable=affordable,
                        reason=f"5 费高价值单卡【{s.champion_name}】，注意评估外挂或转阵上限",
                    )
                )
            elif s.cost == 4 and (level is None or level >= 6):
                highlights.append(
                    ShopHighlight(
                        slot_index=s.slot_index,
                        champion_name=s.champion_name,
                        cost=s.cost,
                        tag="high_cost_carry",
                        affordable=affordable,
                        reason=f"4 费核心卡【{s.champion_name}】，可作中后期主C/主坦支点",
                    )
                )
        return highlights

    def _advise_augments(
        self,
        p1: P1Observation,
        active_traits: list[str],
        stage: Optional[str],
        gold: Optional[int],
        hp: Optional[int],
    ) -> AugmentModalAdvice:
        stg_m, _ = _parse_stage(stage)
        cards: list[AugmentCardAdvice] = []

        for c in p1.augments:
            name = c.augment_name or "未识别海克斯"
            desc = self._aug_descriptions.get(c.augment_id or "", "")
            text_all = f"{name} {desc}"

            # Classify strategic category from official Data Dragon Chinese description
            category: Literal["economy", "combat", "items", "emblem", "utility"] = "utility"
            if any(k in text_all for k in ("纹章", "之冕", "之环", "之徽", "转职")):
                category = "emblem"
            elif any(k in text_all for k in ("金币", "利息", "经验值", "免费刷新", "升级", "连胜", "连败")):
                category = "economy"
            elif any(k in text_all for k in ("装备", "散件", "锻造器", "光明", "神器", "百宝袋", "拆卸器")):
                category = "items"
            elif any(k in text_all for k in ("攻击力", "法术强度", "攻速", "护甲", "魔抗", "生命值", "吸血", "护盾", "晕眩", "伤害")):
                category = "combat"

            # Contextual heuristic fit score (clearly NOT fabricated empirical winrate)
            score = 7.0
            reasons: list[str] = []

            # Direct synergy with active Set 19 traits
            matched_traits = [t for t in active_traits if len(t) >= 2 and t in text_all]
            if matched_traits:
                score += 2.2
                reasons.append(f"直接联动当前已激活羁绊【{'/'.join(matched_traits)}】")

            if stg_m == 2:
                if category == "economy":
                    score += 1.2
                    reasons.append("2-1 前期选经济/节奏符文滚雪球收益最高")
                elif category == "items":
                    score += 0.9
                    reasons.append("2-1 装备类符文前期保血打工稳健")
                elif category == "emblem":
                    score += 0.7
                    reasons.append("2-1 转职定阵方向清晰")
            elif stg_m >= 3:
                if hp is not None and hp <= 55:
                    if category in ("combat", "items"):
                        score += 1.4
                        reasons.append(f"中后期血量偏低（HP {hp}），优先即时战力/装备锁血")
                    elif category == "economy":
                        score -= 0.9
                        reasons.append(f"当前 HP {hp} 偏低，慎选延迟收益经济符文")
                else:
                    if category == "combat":
                        score += 0.9
                        reasons.append("中后期补足即时战斗力上限")
                    elif category == "items":
                        score += 0.7
                        reasons.append("补充关键成装/散件提升主C质量")

            if c.status == ObservationStatus.UNKNOWN:
                score = 0.0
                reasons.append("该槽位尚未稳定识别")

            if not reasons:
                cat_zh = {
                    "economy": "经济节奏类",
                    "combat": "即时战力类",
                    "items": "装备资源类",
                    "emblem": "羁绊转职类",
                    "utility": "功能发育类",
                }[category]
                reasons.append(f"{cat_zh}符文，可结合当前阵容方向择优")

            cards.append(
                AugmentCardAdvice(
                    card_index=c.card_index,
                    augment_id=c.augment_id,
                    augment_name=name,
                    tier=c.tier,
                    category=category,
                    score=round(score, 2),
                    description=desc[:90] + ("..." if len(desc) > 90 else ""),
                    reasons=reasons,
                )
            )

        ranked = sorted(cards, key=lambda x: (-x.score, x.card_index))
        for r_idx, item in enumerate(ranked, 1):
            item.rank = r_idx

        best = ranked[0] if ranked and ranked[0].score > 0 else None
        summary = (
            f"海克斯推荐优先【{best.augment_name}】（位次 {best.card_index + 1}）：{best.reasons[0]}"
            if best
            else "检测到海克斯弹窗，等待完整识别 3 张符文。"
        )
        return AugmentModalAdvice(
            recommended_card_index=best.card_index if best else None,
            recommended_name=best.augment_name if best else None,
            cards=sorted(cards, key=lambda x: x.card_index),
            summary=summary,
        )

    @staticmethod
    def _compose_headline(
        econ_action: str,
        econ_summary: str,
        item_slams: list[ItemSlamRecommendation],
        augment_advice: Optional[AugmentModalAdvice],
        shop_highlights: list[ShopHighlight],
        comp_count: int,
    ) -> str:
        if augment_advice and augment_advice.recommended_name:
            return augment_advice.summary
        if econ_action == "all_in_panic":
            return econ_summary
        if comp_count >= 4 and item_slams:
            top = item_slams[0]
            return f"散件积压！建议立刻合【{top.item_name}】（{'+'.join(top.component_names)}）稳血"
        if econ_action in ("roll_down_stabilize", "level_up"):
            return econ_summary
        if item_slams:
            top = item_slams[0]
            return f"{econ_summary} | 可合【{top.item_name}】({'+'.join(top.component_names)})"
        if shop_highlights:
            return f"{econ_summary} | {shop_highlights[0].reason}"
        return econ_summary
