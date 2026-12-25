"""Phase 3 Local Dynamic Top-3 Comp Route Recommender for CN PC TFT Set 19 (棱彩音乐盛典 / 16.24).

Grounded strictly in official CN Set 19 (`2026.S19 / 16.24`) champion-to-trait mappings
(`data/static/ddragon/s19_champion_traits.json`) and verified Set 19 item recipes (`item_recipes.py`).

Design goals:
- Pure-local `< 1 ms` CPU scoring, zero network latency.
- Consumes P0 (stage/gold/level/hp/shop), P1 (traits/items/slams), and P2 (board/bench identified units).
- Outputs Top 3 smoothed transition routes with owned units, missing core units, shop buy hits,
  early/mid transition holders, and carry/tank item guidance.
- Epistemic honesty: tagged `s19_official_synergy_rules_v1` (structural synergy + tempo fit, NOT
  fabricated Riot average placement statistics).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from tft_livecoach.coach.item_recipes import ItemSlamRecommendation


@dataclass(frozen=True)
class CompTemplate:
    comp_id: str
    name: str
    playstyle: str
    tempo_plan: str
    core_traits: tuple[str, ...]
    core_units: tuple[str, ...]
    carry_units: tuple[str, ...]
    transition_units: tuple[str, ...]
    carry_items: tuple[str, ...]
    tank_items: tuple[str, ...]
    reroll_friendly: bool = False


# All 12 Set 19 archetypes cross-verified against official CN 16.24 `s19_champion_traits.json`
SET19_COMP_TEMPLATES: tuple[CompTemplate, ...] = (
    CompTemplate(
        comp_id="s19_kda_choreo_ahri",
        name="K/DA 编舞阿狸（法系84）",
        playstyle="法系运营 / 8人口D牌",
        tempo_plan="稳血存钱，4-2 上8人口大D找2星阿狸+蕾欧娜",
        core_traits=("K/DA", "编舞师", "护卫"),
        core_units=("阿狸", "蕾欧娜", "卡莎", "伊芙琳", "阿卡丽", "辛德拉", "盖伦", "妮蔻"),
        carry_units=("阿狸", "阿卡丽"),
        transition_units=("妮蔻", "莉莉娅", "古拉加斯", "烈娜塔·戈拉斯克"),
        carry_items=("蓝霸符", "珠光护手", "班克斯的魔法帽", "朔极之矛", "纳什之牙"),
        tank_items=("狂徒铠甲", "荆棘背心", "巨龙之爪", "石像鬼石板甲"),
    ),
    CompTemplate(
        comp_id="s19_ionic_95_jinx_mf",
        name="七离子九五（金克丝/女枪）",
        playstyle="高费运营 / 物理双C",
        tempo_plan="前期用离子火花+主唱连胜过渡，速8/速9找格温与厄运小姐",
        core_traits=("离子火花", "音乐制作人", "主唱"),
        core_units=("金克丝", "希瓦娜", "阿萝拉", "格温", "厄运小姐", "安妮", "拉克丝", "提伯斯"),
        carry_units=("金克丝", "厄运小姐", "格温"),
        transition_units=("伊莉丝", "芸阿娜", "安妮", "拉克丝"),
        carry_items=("鬼索的狂暴之刃", "无尽之刃", "最后的轻语", "红霸符", "巨人杀手"),
        tank_items=("狂徒铠甲", "离子火花", "日炎斗篷", "石像鬼石板甲"),
    ),
    CompTemplate(
        comp_id="s19_guofeng_95_xayah_leesin",
        name="国风九五（霞/李青/悟空）",
        playstyle="高费上限 / 物理前排双核",
        tempo_plan="前期用高强度打工牌保血存钱，4-2/4-5 速8/9搜齐4国风",
        core_traits=("国风", "音乐制作人", "天才", "经纪人"),
        core_units=("霞", "孙悟空", "李青", "迦娜", "拉露恩", "蕾欧娜", "蒙多医生", "厄运小姐"),
        carry_units=("霞", "李青", "孙悟空"),
        transition_units=("卢锡安", "崔丝塔娜", "艾克", "凯南"),
        carry_items=("鬼索的狂暴之刃", "无尽之刃", "汲取剑", "泰坦的坚决", "最后的轻语"),
        tank_items=("狂徒铠甲", "薄暮法袍", "坚定之心", "石像鬼石板甲"),
    ),
    CompTemplate(
        comp_id="s19_heartsteel_95_yone_aphelios",
        name="心之钢运营九五（厄斐琉斯/永恩）",
        playstyle="连败吃钢 / 经济上限",
        tempo_plan="2/3阶段开3~5心之钢吃奖励，4-2前后收菜锁血转高费九五",
        core_traits=("心之钢", "经纪人", "舞者"),
        core_units=("厄斐琉斯", "永恩", "拉露恩", "奎桑提", "伊泽瑞尔", "瑟提", "凯隐", "蒙多医生"),
        carry_units=("厄斐琉斯", "永恩"),
        transition_units=("凯隐", "瑟提", "伊泽瑞尔", "奎桑提"),
        carry_items=("鬼索的狂暴之刃", "汲取剑", "泰坦的坚决", "无尽之刃", "夜之锋刃"),
        tank_items=("狂徒铠甲", "薄暮法袍", "荆棘背心", "救赎"),
    ),
    CompTemplate(
        comp_id="s19_truedamage_qiyana_akali",
        name="真实伤害刺战（奇亚娜/亚索/阿卡丽）",
        playstyle="节奏突进 / 真伤爆发",
        tempo_plan="来牌顺可在6人口慢D三星奇亚娜，否则稳血上8补亚索+阿卡丽",
        core_traits=("真实伤害", "舞者", "护卫"),
        core_units=("奇亚娜", "亚索", "阿卡丽", "艾克", "赛娜", "凯南", "永恩", "蕾欧娜"),
        carry_units=("奇亚娜", "亚索", "阿卡丽"),
        transition_units=("凯南", "奇亚娜", "艾克", "赛娜"),
        carry_items=("汲取剑", "泰坦的坚决", "无尽之刃", "夜之锋刃", "正义之手"),
        tank_items=("薄暮法袍", "狂徒铠甲", "日炎斗篷", "石像鬼石板甲"),
        reroll_friendly=True,
    ),
    CompTemplate(
        comp_id="s19_hyperpop_teemo_tristana",
        name="高能流行赌狗（小炮/提莫/璐璐）",
        playstyle="低费赌三星 / 攻速法强双核",
        tempo_plan="3-2 6人口慢D三星崔丝塔娜+璐璐，后期补提莫开高能流行",
        core_traits=("高能流行", "音乐制作人", "法师"),
        core_units=("提莫", "崔丝塔娜", "璐璐", "吉格斯", "可酷伯", "卢锡安", "安妮", "斯维因"),
        carry_units=("崔丝塔娜", "提莫"),
        transition_units=("可酷伯", "吉格斯", "崔丝塔娜", "璐璐"),
        carry_items=("鬼索的狂暴之刃", "朔极之矛", "珠光护手", "最后的轻语", "纳什之牙"),
        tank_items=("狂徒铠甲", "石像鬼石板甲", "日炎斗篷", "救赎"),
        reroll_friendly=True,
    ),
    CompTemplate(
        comp_id="s19_classical_jhin_vlad",
        name="古典乐法射（烬/锤石/弗拉基米尔）",
        playstyle="8人口4/5费双核",
        tempo_plan="前期用古典乐+护卫过渡，4-2 上8人口搜二星烬与锤石锁血",
        core_traits=("古典乐", "安可", "法师"),
        core_units=("烬", "锤石", "弗拉基米尔", "莎弥拉", "烈娜塔·戈拉斯克", "内瑟斯", "卡特琳娜", "安妮"),
        carry_units=("烬", "弗拉基米尔"),
        transition_units=("卡特琳娜", "内瑟斯", "莎弥拉", "烈娜塔·戈拉斯克"),
        carry_items=("无尽之刃", "最后的轻语", "朔极之矛", "巨人杀手", "珠光护手"),
        tank_items=("狂徒铠甲", "救赎", "石像鬼石板甲", "巨龙之爪"),
    ),
    CompTemplate(
        comp_id="s19_oceansong_graves_zac",
        name="海之歌拼多多（格雷福斯/扎克/塔莉垭）",
        playstyle="前排厚实 / 中后期运营",
        tempo_plan="前期3海之歌+主宰过渡，8人口D二星扎克+格雷福斯稳血上9",
        core_traits=("海之歌", "主宰", "迅击鼓手"),
        core_units=("格雷福斯", "扎克", "塔莉垭", "辛德拉", "艾希", "雷克顿", "塔里克", "佐伊"),
        carry_units=("格雷福斯", "塔莉垭"),
        transition_units=("佐伊", "塔里克", "艾希", "雷克顿"),
        carry_items=("汲取剑", "无尽之刃", "朔极之矛", "泰坦的坚决", "珠光护手"),
        tank_items=("狂徒铠甲", "石像鬼石板甲", "救赎", "日炎斗篷"),
    ),
    CompTemplate(
        comp_id="s19_pentakill_kayle_morde",
        name="五杀乐队战法（凯尔/约里克/莫德凯撒）",
        playstyle="中后期前排冲阵",
        tempo_plan="前期3/5五杀过渡，7/8人口搜二星凯尔+约里克，上9补莫德凯撒",
        core_traits=("五杀乐队", "主宰", "舞者"),
        core_units=("莫德凯撒", "凯尔", "约里克", "佛耶戈", "卡尔萨斯", "奥拉夫", "纳尔", "蔚"),
        carry_units=("凯尔", "莫德凯撒", "佛耶戈"),
        transition_units=("奥拉夫", "纳尔", "卡尔萨斯", "佛耶戈"),
        carry_items=("鬼索的狂暴之刃", "珠光护手", "汲取剑", "泰坦的坚决", "正义之手"),
        tank_items=("狂徒铠甲", "荆棘背心", "巨龙之爪", "日炎斗篷"),
    ),
    CompTemplate(
        comp_id="s19_rockdemon_vayne_pyke",
        name="摇滚恶魔突进（薇恩/派克/斯维因）",
        playstyle="物理持续输出 + 后排切入",
        tempo_plan="中期开摇滚恶魔+花式射手稳血，8人口补二星薇恩与派克",
        core_traits=("摇滚恶魔", "花式射手", "法师"),
        core_units=("派克", "薇恩", "洛克", "斯维因", "卡蜜尔", "韦鲁斯", "奥拉夫", "德莱文"),
        carry_units=("薇恩", "派克"),
        transition_units=("奥拉夫", "韦鲁斯", "卡蜜尔", "斯维因"),
        carry_items=("鬼索的狂暴之刃", "无尽之刃", "最后的轻语", "汲取剑", "夜之锋刃"),
        tank_items=("狂徒铠甲", "离子火花", "石像鬼石板甲", "坚定之心"),
    ),
    CompTemplate(
        comp_id="s19_guardian_jax_zeri",
        name="护卫迅击（赌贾克斯/凯南转泽丽）",
        playstyle="低费锁血 / 攻速坦度双全",
        tempo_plan="前期多张凯南/贾克斯可6人口慢D三星，后期补蕾欧娜+泽丽提上限",
        core_traits=("护卫", "迅击鼓手", "真实伤害"),
        core_units=("蕾欧娜", "奎桑提", "提伯斯", "贾克斯", "内瑟斯", "凯南", "莉莉娅", "泽丽"),
        carry_units=("贾克斯", "泽丽"),
        transition_units=("凯南", "莉莉娅", "贾克斯", "内瑟斯"),
        carry_items=("泰坦的坚决", "汲取剑", "鬼索的狂暴之刃", "正义之手", "无尽之刃"),
        tank_items=("狂徒铠甲", "荆棘背心", "救赎", "石像鬼石板甲"),
        reroll_friendly=True,
    ),
    CompTemplate(
        comp_id="s19_prodigy_aurora_alune",
        name="天才非主流法核（阿萝拉/拉露恩/迦娜）",
        playstyle="多核法术回蓝",
        tempo_plan="前期用妮蔻+拉克丝+艾克过渡，8人口搜阿萝拉+拉露恩+迦娜成型",
        core_traits=("天才", "非主流", "经纪人"),
        core_units=("迦娜", "拉露恩", "阿萝拉", "艾克", "玛尔扎哈", "拉克丝", "妮蔻", "派克"),
        carry_units=("阿萝拉", "拉露恩"),
        transition_units=("妮蔻", "拉克丝", "玛尔扎哈", "艾克"),
        carry_items=("朔极之矛", "珠光护手", "班克斯的魔法帽", "蓝霸符", "纳什之牙"),
        tank_items=("离子火花", "狂徒铠甲", "石像鬼石板甲", "坚定之心"),
    ),
)


class CompRouteRecommendation(BaseModel):
    """Single dynamic Set 19 comp route recommendation."""

    rank: int = Field(ge=1, le=3)
    comp_id: str
    comp_name: str
    playstyle: str
    tempo_plan: str
    fit_score: float = Field(ge=0.0, le=100.0)
    core_traits: list[str] = Field(default_factory=list)
    owned_units: list[str] = Field(default_factory=list)
    missing_units: list[str] = Field(default_factory=list)
    shop_hits: list[str] = Field(default_factory=list)
    transition_units: list[str] = Field(default_factory=list)
    recommended_items: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    meta_tier: Optional[str] = None
    meta_avp: Optional[float] = None
    meta_top4_rate_pct: Optional[float] = None
    meta_games: Optional[int] = None
    provenance: str = "s19_official_synergy_rules_v1"


def _parse_stage_major(stage: Optional[str]) -> int:
    if not stage or "-" not in stage:
        return 0
    try:
        return int(stage.split("-", 1)[0])
    except ValueError:
        return 0


class CompRouteRecommender:
    """Fast pure-local (<1ms) dynamic Top-3 Set 19 comp route recommender."""

    def __init__(
        self,
        ddragon_dir: str | Path = "data/static/ddragon",
        meta_brain: Optional[object] = None,
    ) -> None:
        self.ddragon_dir = Path(ddragon_dir)
        self.templates: tuple[CompTemplate, ...] = SET19_COMP_TEMPLATES
        self.meta_brain = meta_brain
        self._item_names: dict[str, str] = {}
        self._load_item_names()

    def _load_item_names(self) -> None:
        fp = self.ddragon_dir / "tft-item.json"
        if not fp.exists():
            return
        raw = json.loads(fp.read_text(encoding="utf-8")).get("data", {})
        for iid, info in raw.items():
            name = (info.get("name") or "").strip()
            if name:
                self._item_names[iid] = name

    def recommend(
        self,
        *,
        active_traits: dict[str, int],
        displayed_traits: set[str],
        owned_champions: set[str],
        shop_champions: list[str],
        owned_item_ids: list[str],
        item_slams: list[ItemSlamRecommendation],
        stage: Optional[str] = None,
        gold: Optional[int] = None,
        level: Optional[int] = None,
        hp: Optional[int] = None,
        top_k: int = 3,
    ) -> list[CompRouteRecommendation]:
        """Rank Set 19 comp routes dynamically from current board/bench, traits, shop & items."""
        owned_item_names = {self._item_names[iid] for iid in owned_item_ids if iid in self._item_names}
        slam_item_names = {s.item_name for s in item_slams}
        avail_items = owned_item_names | slam_item_names
        shop_set = set(shop_champions)
        stg_m = _parse_stage_major(stage)

        scored: list[tuple[float, CompTemplate, dict]] = []
        for tpl in self.templates:
            raw_score = 10.0  # neutral base
            reasons: list[str] = []

            # 1. Trait synergy alignment (highest weight when P1 traits are active)
            matched_active: list[str] = []
            for idx, tr in enumerate(tpl.core_traits):
                weight = 1.0 if idx < 2 else 0.65
                if tr in active_traits:
                    cnt = max(1, active_traits[tr])
                    raw_score += weight * (16.0 + 4.5 * min(cnt, 7))
                    matched_active.append(f"{tr}({cnt})")
                elif tr in displayed_traits:
                    raw_score += weight * 7.5
            if matched_active:
                reasons.append("已开核心羁绊: " + " / ".join(matched_active))

            # 2. Owned board & bench champion fit (from P2 3D + shop-buy tracker)
            owned_core = [u for u in tpl.core_units if u in owned_champions]
            owned_carries = [u for u in tpl.carry_units if u in owned_champions]
            owned_trans = [u for u in tpl.transition_units if u in owned_champions and u not in owned_core]
            raw_score += len(owned_core) * 11.0 + len(owned_carries) * 9.0 + len(owned_trans) * 4.5
            if owned_core:
                reasons.append(f"已有核心牌 ({len(owned_core)}/{len(tpl.core_units)}): " + "、".join(owned_core[:4]))
            elif owned_trans:
                reasons.append("已有过渡牌: " + "、".join(owned_trans[:3]))

            # 3. Current shop hits (actionable right now!)
            shop_hits = [u for u in tpl.core_units if u in shop_set]
            if shop_hits:
                raw_score += min(len(shop_hits), 3) * 5.5
                reasons.append("商店正刷到: " + "、".join(shop_hits[:3]))

            # 4. Item / craftable slam synergy
            matched_carry_items = [it for it in tpl.carry_items if it in avail_items]
            matched_tank_items = [it for it in tpl.tank_items if it in avail_items]
            raw_score += len(matched_carry_items) * 8.5 + len(matched_tank_items) * 4.0
            if matched_carry_items:
                reasons.append("装备契合主C: " + "、".join(matched_carry_items[:2]))
            elif matched_tank_items:
                reasons.append("前排装契合: " + "、".join(matched_tank_items[:2]))

            # 5. Stage / tempo fit (early reroll vs high-econ fast-8/9)
            if tpl.reroll_friendly:
                if stg_m in (2, 3) and len(owned_core) >= 2:
                    raw_score += 7.0
                elif stg_m >= 5 and (level or 0) >= 8 and len(owned_core) <= 1:
                    raw_score -= 6.0
            else:
                if (gold or 0) >= 40 and (hp or 100) >= 55:
                    raw_score += 4.0

            # 6. Empirical V19.2 Challenger/GM meta strength adjustment (smooth tie-breaker)
            meta_tier: Optional[str] = None
            meta_avp: Optional[float] = None
            meta_top4: Optional[float] = None
            meta_games: Optional[int] = None
            prov = "s19_official_synergy_rules_v1"
            if self.meta_brain is not None and getattr(self.meta_brain, "loaded", False):
                cstats = self.meta_brain.get_comp_stats(tpl.comp_id)
                if cstats is not None:
                    meta_tier = cstats.meta_tier
                    meta_avp = cstats.avp
                    meta_top4 = cstats.top4_rate_pct
                    meta_games = cstats.games
                    raw_score += max(-5.5, min(7.5, (4.5 - cstats.avp) * 9.0))
                    prov = getattr(self.meta_brain, "provenance_tag", "riot_v19_2_challenger")
                    reasons.append(
                        f"V19.2王者[{meta_tier}]: 均名 {meta_avp:.2f} · 前四 {meta_top4:.0f}% (n={meta_games})"
                    )

            missing = [u for u in tpl.core_units if u not in owned_champions]
            # Prioritize missing carry units first in the gap list
            missing.sort(key=lambda u: (0 if u in tpl.carry_units else 1))
            rec_items = list(tpl.carry_items[:3]) + list(tpl.tank_items[:1])

            # Normalize raw score cleanly into [15, 99]
            fit_pct = round(min(99.0, max(15.0, raw_score)), 1)
            scored.append(
                (
                    raw_score,
                    tpl,
                    {
                        "fit_score": fit_pct,
                        "owned_units": owned_core,
                        "missing_units": missing[:5],
                        "shop_hits": shop_hits,
                        "recommended_items": rec_items,
                        "reasons": reasons or ["当前局势未锁阵，可作为平滑备选路线"],
                        "meta_tier": meta_tier,
                        "meta_avp": meta_avp,
                        "meta_top4_rate_pct": meta_top4,
                        "meta_games": meta_games,
                        "provenance": prov,
                    },
                )
            )

        scored.sort(key=lambda x: (-x[0], x[1].comp_id))
        out: list[CompRouteRecommendation] = []
        for rank, (_, tpl, meta) in enumerate(scored[:top_k], start=1):
            out.append(
                CompRouteRecommendation(
                    rank=rank,
                    comp_id=tpl.comp_id,
                    comp_name=tpl.name,
                    playstyle=tpl.playstyle,
                    tempo_plan=tpl.tempo_plan,
                    fit_score=meta["fit_score"],
                    core_traits=list(tpl.core_traits),
                    owned_units=meta["owned_units"],
                    missing_units=meta["missing_units"],
                    shop_hits=meta["shop_hits"],
                    transition_units=list(tpl.transition_units),
                    recommended_items=meta["recommended_items"],
                    reasons=meta["reasons"],
                    meta_tier=meta["meta_tier"],
                    meta_avp=meta["meta_avp"],
                    meta_top4_rate_pct=meta["meta_top4_rate_pct"],
                    meta_games=meta["meta_games"],
                    provenance=meta["provenance"],
                )
            )
        return out

