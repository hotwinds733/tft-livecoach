"""Verified Set 19 (Data Dragon 16.24.1 + CDragon cross-checked) 36 core item recipes & slam recommender."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Literal, Optional

from pydantic import BaseModel, Field


@dataclass(frozen=True)
class ItemRecipe:
    item_id: str
    item_name: str
    comp_a: str
    comp_b: str
    role: Literal["tank", "ad", "ap", "flex", "utility"]
    early_slam_score: float  # 1.0..10.0 heuristic tempo score (explicitly NOT Riot winrate)
    short_tip: str


BASE_COMPONENTS: dict[str, str] = {
    "DA_Component_BFSword": "暴风大剑",
    "DA_Component_RecurveBow": "反曲之弓",
    "DA_Component_NeedlesslyLargeRod": "无用大棒",
    "DA_Component_TearOfTheGoddess": "女神之泪",
    "DA_Component_ChainVest": "锁子甲",
    "DA_Component_NegatronCloak": "负极斗篷",
    "DA_Component_GiantsBelt": "巨人腰带",
    "DA_Component_SparringGloves": "拳套",
}


# All 36 core 2-component craftable items cross-verified between Riot Data Dragon 16.24.1 & CDragon zh_cn
CORE_RECIPES: tuple[ItemRecipe, ...] = (
    # Tank / Frontline
    ItemRecipe("DA_SunfireCape", "日炎斗篷", "DA_Component_ChainVest", "DA_Component_GiantsBelt", "tank", 9.6, "前期连胜神装，前排灼烧+重伤减疗"),
    ItemRecipe("DA_GargoyleStoneplate", "石像鬼石板甲", "DA_Component_ChainVest", "DA_Component_NegatronCloak", "tank", 9.2, "万金油主坦装，单顶前排双抗拉满"),
    ItemRecipe("DA_WarmogsArmor", "狂徒铠甲", "DA_Component_GiantsBelt", "DA_Component_GiantsBelt", "tank", 9.0, "前期高额血量碾压，任何主坦通用"),
    ItemRecipe("DA_Evenshroud", "薄暮法袍", "DA_Component_GiantsBelt", "DA_Component_NegatronCloak", "tank", 8.8, "物理阵容必备前排破甲装"),
    ItemRecipe("DA_IonicSpark", "离子火花", "DA_Component_NeedlesslyLargeRod", "DA_Component_NegatronCloak", "tank", 9.1, "法系阵容核心前排减魔抗+电疗"),
    ItemRecipe("DA_Crownguard", "冕卫", "DA_Component_ChainVest", "DA_Component_NeedlesslyLargeRod", "tank", 8.6, "开局护盾+法强，法系前排/战士通用"),
    ItemRecipe("DA_SteadfastHeart", "坚定之心", "DA_Component_ChainVest", "DA_Component_SparringGloves", "tank", 8.4, "通用百分比减伤，消化多余拳套/护甲"),
    ItemRecipe("DA_SpiritVisage", "振奋盔甲", "DA_Component_GiantsBelt", "DA_Component_TearOfTheGoddess", "tank", 8.3, "持续回血+减伤，耐久主坦优解"),
    ItemRecipe("DA_ProtectorsVow", "圣盾使的誓约", "DA_Component_ChainVest", "DA_Component_TearOfTheGoddess", "tank", 8.4, "快速启动大招+残血护盾，适合功能前排"),
    ItemRecipe("DA_BrambleVest", "棘刺背心", "DA_Component_ChainVest", "DA_Component_ChainVest", "tank", 7.8, "针对物理暴击外场，高护甲主坦装"),
    ItemRecipe("DA_DragonsClaw", "巨龙之爪", "DA_Component_NegatronCloak", "DA_Component_NegatronCloak", "tank", 7.9, "针对法系外场，高魔抗+最大生命回复"),
    # AD / Attack Speed
    ItemRecipe("DA_GuinsoosRageblade", "鬼索的狂暴之刃", "DA_Component_NeedlesslyLargeRod", "DA_Component_RecurveBow", "ad", 9.5, "攻速叠层核心，打工过渡与后期C位通吃"),
    ItemRecipe("DA_RedBuff", "红霸符", "DA_Component_RecurveBow", "DA_Component_RecurveBow", "ad", 9.1, "攻速+群体灼烧重伤，前中期极具统治力"),
    ItemRecipe("DA_InfinityEdge", "无尽之刃", "DA_Component_BFSword", "DA_Component_SparringGloves", "ad", 8.9, "物理技能暴击核心装"),
    ItemRecipe("DA_LastWhisper", "最后的轻语", "DA_Component_RecurveBow", "DA_Component_SparringGloves", "ad", 8.7, "物理通用破甲，无薄暮时优先合"),
    ItemRecipe("DA_GiantSlayer", "巨人杀手", "DA_Component_BFSword", "DA_Component_RecurveBow", "ad", 8.5, "通用增伤，中后期打高血量前排利器"),
    ItemRecipe("DA_KrakensFury", "海妖之怒", "DA_Component_NegatronCloak", "DA_Component_RecurveBow", "ad", 8.2, "平A攻速流输出装，消化斗篷+反曲弓"),
    ItemRecipe("DA_Deathblade", "死亡之刃", "DA_Component_BFSword", "DA_Component_BFSword", "ad", 8.1, "纯高额攻击力+增伤，物理主C直伤"),
    ItemRecipe("DA_Bloodthirster", "饮血剑", "DA_Component_BFSword", "DA_Component_NegatronCloak", "ad", 8.8, "近战战士核心续航+残血护盾"),
    ItemRecipe("DA_TitansResolve", "泰坦的坚决", "DA_Component_ChainVest", "DA_Component_RecurveBow", "ad", 8.7, "战士/副坦攻防一体，叠满双抗+免控"),
    ItemRecipe("DA_SteraksGage", "斯特拉克的挑战护手", "DA_Component_BFSword", "DA_Component_GiantsBelt", "ad", 8.5, "战士保命护盾+攻击力，前排C位神装"),
    ItemRecipe("DA_EdgeOfNight", "夜之锋刃", "DA_Component_BFSword", "DA_Component_ChainVest", "ad", 8.2, "近战C位保命脱仇恨，防被集火秒杀"),
    ItemRecipe("DA_Quicksilver", "水银", "DA_Component_NegatronCloak", "DA_Component_SparringGloves", "utility", 7.6, "前排/近战C免控+攻速，克制多控阵容"),
    # AP / Mana / Hybrid
    ItemRecipe("DA_SpearOfShojin", "朔极之矛", "DA_Component_BFSword", "DA_Component_TearOfTheGoddess", "ap", 9.4, "全阵容最强通用启动装，法系/技能物理皆可"),
    ItemRecipe("DA_BlueBuff", "蓝霸符", "DA_Component_TearOfTheGoddess", "DA_Component_TearOfTheGoddess", "ap", 8.6, "低蓝条主C高频放技能核心"),
    ItemRecipe("DA_JeweledGauntlet", "珠光护手", "DA_Component_NeedlesslyLargeRod", "DA_Component_SparringGloves", "ap", 8.9, "法系爆发核心，技能可暴击"),
    ItemRecipe("DA_Morellonomicon", "莫雷洛秘典", "DA_Component_GiantsBelt", "DA_Component_NeedlesslyLargeRod", "ap", 9.0, "AOE技能挂群体灼烧重伤，极强打工装"),
    ItemRecipe("DA_NashorsTooth", "纳什之牙", "DA_Component_GiantsBelt", "DA_Component_RecurveBow", "ap", 8.6, "放技能后爆发攻速回蓝，法系启动副装"),
    ItemRecipe("DA_ArchangelsStaff", "大天使之杖", "DA_Component_NeedlesslyLargeRod", "DA_Component_TearOfTheGoddess", "ap", 8.7, "长线残局收割装，配合扎实前排极强"),
    ItemRecipe("DA_RabadonsDeathcap", "灭世者的死亡之帽", "DA_Component_NeedlesslyLargeRod", "DA_Component_NeedlesslyLargeRod", "ap", 8.5, "纯法强暴力增伤，消化双大棒"),
    ItemRecipe("DA_VoidStaff", "虚空之杖", "DA_Component_RecurveBow", "DA_Component_TearOfTheGoddess", "ap", 8.6, "后排远程减魔抗+攻速回蓝，无离子火花时首选"),
    ItemRecipe("DA_AdaptiveHelm", "适应性头盔", "DA_Component_NegatronCloak", "DA_Component_TearOfTheGoddess", "flex", 8.8, "前排加双抗、后排加回蓝，全游戏最灵活打工装"),
    ItemRecipe("DA_HextechGunblade", "海克斯科技枪刃", "DA_Component_BFSword", "DA_Component_NeedlesslyLargeRod", "flex", 8.4, "双攻+给残血前排回血，中后期续航极佳"),
    ItemRecipe("DA_HandOfJustice", "正义之手", "DA_Component_SparringGloves", "DA_Component_TearOfTheGoddess", "flex", 8.6, "双攻+全能吸血，近战/法师/射手均可过渡"),
    ItemRecipe("DA_StrikersFlail", "强袭者的链枷", "DA_Component_GiantsBelt", "DA_Component_SparringGloves", "flex", 8.4, "破盾增伤+暴击，物法通用第三件输出装"),
    ItemRecipe("DA_ThiefsGloves", "窃贼手套", "DA_Component_SparringGloves", "DA_Component_SparringGloves", "utility", 8.5, "前期给强力副坦/副C极省经济，拉满即时战力"),
)

_PAIR_TO_RECIPE: dict[tuple[str, str], ItemRecipe] = {
    tuple(sorted((r.comp_a, r.comp_b))): r for r in CORE_RECIPES
}

# Set 19 trait archetypes used for soft role synergy weighting
_AP_TRAITS = {"法师", "离子火花", "K/DA", "EMO", "迪斯科", "天才", "海之歌", "古典乐", "主唱"}
_AD_TRAITS = {"迅击鼓手", "花式射手", "真实伤害", "五杀乐队", "8比特音乐", "乡村音乐", "舞者", "摇滚恶魔"}
_TANK_TRAITS = {"护卫", "主宰", "大触打击乐", "合奏", "心之钢"}


class ItemSlamRecommendation(BaseModel):
    """A concrete verified craftable item slam derived from bench components."""

    item_id: str
    item_name: str
    components: list[str]
    component_names: list[str]
    role: str
    score: float
    reason: str
    expected_delta: Optional[float] = None
    meta_avp: Optional[float] = None
    best_holder: Optional[str] = None
    sample_games: Optional[int] = None
    provenance: str = "verified_recipe_heuristic_v1"


def _parse_stage_num(stage: Optional[str]) -> tuple[int, int]:
    if not stage or "-" not in stage:
        return (0, 0)
    try:
        a, b = stage.split("-", 1)
        return (int(a), int(b))
    except ValueError:
        return (0, 0)


def recommend_item_slams(
    observed_item_ids: list[str],
    active_trait_names: list[str],
    stage: Optional[str] = None,
    hp: Optional[int] = None,
    top_k: int = 3,
    *,
    meta_brain: Optional[object] = None,
    candidate_holders: Optional[list[str]] = None,
    board_context: Optional[dict] = None,
) -> list[ItemSlamRecommendation]:
    """Rank top craftable completed items from currently observed bench components."""
    comps = [iid for iid in observed_item_ids if iid in BASE_COMPONENTS]
    if len(comps) < 2:
        return []

    stg_major, _ = _parse_stage_num(stage)
    active_set = set(active_trait_names)
    ap_hits = len(active_set & _AP_TRAITS)
    ad_hits = len(active_set & _AD_TRAITS)
    tank_hits = len(active_set & _TANK_TRAITS)

    # Enumerate unique craftable pairs from the multiset of components
    seen_pairs: set[tuple[str, str]] = set()
    scored: list[ItemSlamRecommendation] = []
    for a, b in combinations(comps, 2):
        pair = tuple(sorted((a, b)))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        recipe = _PAIR_TO_RECIPE.get(pair)
        if recipe is None:
            continue

        score = recipe.early_slam_score
        reasons = [recipe.short_tip]

        # Early tempo favors flexible tank / anti-heal / mana slams
        if stg_major in (1, 2, 3) and recipe.role in ("tank", "flex"):
            score += 0.45
        if hp is not None and hp <= 55 and recipe.role in ("tank", "flex"):
            score += 0.40
            reasons.append("血量偏低优先保血")

        # Soft synergy with currently active Set 19 board traits
        if recipe.role == "ap" and ap_hits > ad_hits:
            score += 0.65
            reasons.append("契合当前法系羁绊")
        elif recipe.role == "ad" and ad_hits > ap_hits:
            score += 0.65
            reasons.append("契合当前物理/攻速羁绊")
        elif recipe.role == "tank" and tank_hits >= 1:
            score += 0.35

        # Penalize double-component lock-ins early unless strongly synergistic
        if a == b and stg_major in (1, 2) and recipe.item_id not in ("DA_WarmogsArmor", "DA_RedBuff", "DA_ThiefsGloves"):
            score -= 0.45

        # Empirical V19.2 Challenger/GM + LightGBM counterfactual Delta weighting (negative = better placement)
        exp_delta: Optional[float] = None
        meta_avp: Optional[float] = None
        best_holder: Optional[str] = None
        sample_games: Optional[int] = None
        prov = "verified_recipe_heuristic_v1"

        if meta_brain is not None and getattr(meta_brain, "loaded", False):
            md = meta_brain.get_item_slam_delta(
                recipe.item_id,
                candidate_holders=candidate_holders,
                board_context=board_context,
            )
            if md is not None:
                exp_delta = md.effective_delta
                meta_avp = md.holder_avp if md.holder_avp is not None else md.global_avp
                best_holder = md.best_holder
                sample_games = md.holder_games if md.best_holder else md.global_games
                score += max(-1.2, min(1.2, -exp_delta * 2.8))
                prov = getattr(meta_brain, "provenance_tag", "riot_v19_2_lgbm")
                if best_holder:
                    reasons.append(
                        f"V19.2王者: 给{best_holder} Δ{exp_delta:+.2f} (AVP {meta_avp:.2f}, n={sample_games})"
                    )
                else:
                    reasons.append(
                        f"V19.2王者: 均值 AVP {meta_avp:.2f} (Δ{exp_delta:+.2f}, n={sample_games})"
                    )

        scored.append(
            ItemSlamRecommendation(
                item_id=recipe.item_id,
                item_name=recipe.item_name,
                components=[pair[0], pair[1]],
                component_names=[BASE_COMPONENTS[pair[0]], BASE_COMPONENTS[pair[1]]],
                role=recipe.role,
                score=round(score, 2),
                reason="；".join(reasons),
                expected_delta=exp_delta,
                meta_avp=meta_avp,
                best_holder=best_holder,
                sample_games=sample_games,
                provenance=prov,
            )
        )

    scored.sort(key=lambda r: (-r.score, r.item_name))
    return scored[:top_k]

