"""Phase 4 Pure-Vision Opponent Scouting & Positioning Text Advisor (<0.5ms CPU, zero TTS).

Compliance & Epistemic Honesty:
- Strictly pure-pixel read-only: analyzes ONLY own visible 4x7 board geometry (`board_units`)
  and publicly visible opponent red HP bars observed during scouting or combat (`scout_summary`).
- NEVER guesses or fabricates hidden unscouted opponent boards — explicitly tags `scout_basis`:
  `"scout_board"` | `"combat_snapshot"` | `"own_board_geometry_only"`.
- Outputs concise, glanceable Chinese text tips (NO voice/TTS).
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

from tft_livecoach.vision.p2_recognizer import (
    OpponentScoutSummary,
    P2BoardObservation,
    UnitObservation,
)

# Official CN Set 19 (16.24) champion role buckets for positioning heuristics
RANGED_CARRIES: frozenset[str] = frozenset({
    "阿狸", "金克丝", "厄运小姐", "霞", "厄斐琉斯", "烬", "崔丝塔娜", "提莫",
    "凯尔", "薇恩", "泽丽", "阿萝拉", "拉露恩", "辛德拉", "塔莉垭", "拉克丝",
    "玛尔扎哈", "卢锡安", "艾希", "卡尔萨斯", "卡莎", "吉格斯", "璐璐", "赛娜",
    "伊泽瑞尔", "莎弥拉", "德莱文", "崔斯特", "佐伊", "韦鲁斯", "悠米", "迦娜",
    "烈娜塔·戈拉斯克", "安妮", "斯维因", "弗拉基米尔",
})

FRONTLINE_TANKS: frozenset[str] = frozenset({
    "蕾欧娜", "孙悟空", "希瓦娜", "扎克", "布隆", "蒙多医生", "加里奥", "奎桑提",
    "锤石", "提伯斯", "约里克", "莫德凯撒", "古拉加斯", "内瑟斯", "雷克顿", "塔里克",
    "俄洛伊", "阿利斯塔", "阿木木", "可酷伯", "瑟提", "盖伦", "凯南", "莉莉娅",
    "妮蔻", "蔚", "努努和威朗普", "伊莉丝",
})

MELEE_DIVERS: frozenset[str] = frozenset({
    "奇亚娜", "亚索", "永恩", "阿卡丽", "派克", "李青", "格温", "卡特琳娜",
    "佛耶戈", "艾克", "卡蜜尔", "贝蕾亚", "贾克斯", "凯隐", "伊芙琳", "奥拉夫",
    "格雷福斯", "纳尔",
})

SHRED_OR_BURN_ITEMS: frozenset[str] = frozenset({
    "离子火花", "薄暮法袍", "日炎斗篷", "莫雷洛秘典", "红霸符",
})


class PositioningAdvice(BaseModel):
    """Concise text-only positioning & opponent counter-scouting guidance."""

    scout_basis: Literal["scout_board", "combat_snapshot", "own_board_geometry_only"] = "own_board_geometry_only"
    own_frontline_count: int = 0
    own_backline_count: int = 0
    own_carry_side: Literal["left", "center", "right", "unknown"] = "unknown"
    own_carry_label: Optional[str] = None

    opponent_heavy_side: Optional[Literal["left", "right", "balanced"]] = None
    opponent_summary: str = "未侦察对手棋盘，按通用防切/防AOE站位提示。"

    recommended_carry_corner: Literal["bottom_left(3,0)", "bottom_right(3,6)", "keep_current"] = "keep_current"
    tips: list[str] = Field(default_factory=list)
    alerts: list[str] = Field(default_factory=list)


def _side_of_col(col: Optional[int]) -> Literal["left", "center", "right"]:
    if col is None:
        return "center"
    if col <= 2:
        return "left"
    if col >= 4:
        return "right"
    return "center"


def _pick_main_carry(board_units: list[UnitObservation]) -> Optional[UnitObservation]:
    """Identify the likely main carry on our board by equipped item count, backline role & star level."""
    if not board_units:
        return None

    def _rank_key(u: UnitObservation) -> tuple[int, int, int, int]:
        is_ranged = 1 if (u.champion_name in RANGED_CARRIES) else 0
        in_back = 1 if (u.hex_row is not None and u.hex_row >= 2) else 0
        eq_cnt = len(u.equipped_items)
        # Prefer units with most equipped items, then backline/ranged carries, then higher star
        return (eq_cnt, is_ranged + in_back, u.star_level, u.hex_row or 0)

    best = max(board_units, key=_rank_key)
    if len(best.equipped_items) > 0 or (best.champion_name in RANGED_CARRIES) or (best.hex_row is not None and best.hex_row >= 2):
        return best
    return None


def analyze_positioning(
    p2: Optional[P2BoardObservation],
    *,
    stage: Optional[str] = None,
    top_comp_name: Optional[str] = None,
) -> Optional[PositioningAdvice]:
    """Generate pure-text positioning & opponent counter-scouting tips in <0.5ms."""
    if p2 is None:
        return None
    board = list(p2.board_units or [])
    scout: Optional[OpponentScoutSummary] = p2.scout_summary
    if not board and scout is None:
        return None

    front = [u for u in board if u.hex_row is not None and u.hex_row <= 1]
    back = [u for u in board if u.hex_row is not None and u.hex_row >= 2]
    tips: list[str] = []
    alerts: list[str] = []

    stg_major = 0
    if stage and "-" in stage:
        try:
            stg_major = int(stage.split("-", 1)[0])
        except ValueError:
            stg_major = 0

    # 1. Own board structural sanity checks
    main_carry = _pick_main_carry(board)
    carry_side: Literal["left", "center", "right", "unknown"] = (
        _side_of_col(main_carry.hex_col) if main_carry is not None else "unknown"
    )
    carry_label: Optional[str] = None
    if main_carry is not None:
        cname = main_carry.champion_name or "主C"
        carry_label = f"{cname}({main_carry.star_level}★ @ {main_carry.hex_row},{main_carry.hex_col})"

    # Alert: Ranged carry accidentally left in frontline rows 0..1!
    for u in front:
        if u.champion_name in RANGED_CARRIES and u.champion_name not in FRONTLINE_TANKS:
            alerts.append(
                f"站位危险：【{u.champion_name}】是脆皮远程却站在前排 ({u.hex_row},{u.hex_col})，立刻拉回底角第4排！"
            )
            break

    # Alert: Frontline tank accidentally left in backline row 3!
    for u in back:
        if u.champion_name in FRONTLINE_TANKS and u.hex_row == 3:
            alerts.append(
                f"前排错位：【{u.champion_name}】是坦克却在底排 ({u.hex_row},{u.hex_col})，拉到第1排顶伤害。"
            )
            break

    # Check frontline tank distribution & shred/burn utility items
    shred_holders = [
        u for u in board
        if any(eq.item_name in SHRED_OR_BURN_ITEMS for eq in u.equipped_items if eq.item_name)
    ]
    if shred_holders:
        sh = shred_holders[0]
        it_name = next((eq.item_name for eq in sh.equipped_items if eq.item_name in SHRED_OR_BURN_ITEMS), "功能装")
        sh_name = sh.champion_name or f"({sh.hex_row},{sh.hex_col})前排"
        tips.append(f"减抗/重伤对位：【{sh_name}】带了{it_name}，放第1排中路 (0,3) 或与主C同侧，最大化覆盖敌方主坦。")

    # Check late-game backline AoE clumping (3+ units packed into adjacent bottom hexes)
    if len(back) >= 4 and stg_major >= 4:
        cols = sorted([u.hex_col for u in back if u.hex_col is not None])
        if cols and (max(cols) - min(cols)) <= 3:
            tips.append("防AOE分散：后期后排扎堆在同侧易被阿狸/格温/女枪大招一锅端，留1个炮灰沉底角，其余左右拉开1格。")

    # General frontline / backline ratio check
    if len(board) >= 5 and len(front) <= 1:
        alerts.append(f"前排过薄（当前前排仅 {len(front)} 个）：至少顶 2~3 个前排在第1排，避免后排开局被秒。")
    elif len(board) >= 4 and main_carry is not None and main_carry.hex_row == 3 and main_carry.hex_col in (0, 6):
        # Check if carry has a corner bait / protector adjacent
        adj_col = 1 if main_carry.hex_col == 0 else 5
        has_guard = any(u.hex_row == 3 and u.hex_col == adj_col for u in back)
        if not has_guard and len(back) >= 2:
            tips.append(f"防切角位：主C在底角 ({main_carry.hex_row},{main_carry.hex_col})，建议旁边 (3,{adj_col}) 放1个工具人吃钩/吃突进。")

    # 2. Opponent Scouting Counter-Positioning (strictly from observed red bars!)
    scout_basis: Literal["scout_board", "combat_snapshot", "own_board_geometry_only"] = "own_board_geometry_only"
    opp_heavy: Optional[Literal["left", "right", "balanced"]] = None
    opp_summary = "暂未侦察对手棋盘（按1/3或点击右侧头像侦察后自动给出反制换边提示）。"
    rec_corner: Literal["bottom_left(3,0)", "bottom_right(3,6)", "keep_current"] = "keep_current"

    if scout is not None and scout.total_enemies >= 2:
        scout_basis = scout.source
        opp_heavy = scout.heavy_side
        src_cn = "刚侦察对手棋盘" if scout.source == "scout_board" else "上波交战可见布局"
        opp_summary = (
            f"{src_cn}（共 {scout.total_enemies} 敌军：左 {scout.left_count} / 中 {scout.center_count} / 右 {scout.right_count}）"
        )
        if scout.heavy_side == "left":
            rec_corner = "bottom_right(3,6)"
            if carry_side == "left":
                tips.insert(
                    0,
                    f"反制换边：对手主力偏左（左{scout.left_count} vs 右{scout.right_count}），你的主C也在左侧——怕吃控制/突进立刻换到右下角 (3,6) 对角输出！",
                )
            else:
                tips.insert(
                    0,
                    f"对位良好：对手主力偏左（左{scout.left_count} vs 右{scout.right_count}），主C留在右下角 (3,6) 打安全对角，前排主坦顶左中 (0,2)~(0,3)。",
                )
        elif scout.heavy_side == "right":
            rec_corner = "bottom_left(3,0)"
            if carry_side == "right":
                tips.insert(
                    0,
                    f"反制换边：对手主力偏右（右{scout.right_count} vs 左{scout.left_count}），你的主C也在右侧——怕被先手集火立刻换到左下角 (3,0) 对角输出！",
                )
            else:
                tips.insert(
                    0,
                    f"对位良好：对手主力偏右（右{scout.right_count} vs 左{scout.left_count}），主C留在左下角 (3,0) 打安全对角，前排主坦顶右中 (0,3)~(0,4)。",
                )
        else:
            tips.append(
                f"对手阵型居中分散（左{scout.left_count}/中{scout.center_count}/右{scout.right_count}）：主坦站第1排正中 (0,3) 聚怪，主C沉底角即可。"
            )

    if not tips and not alerts:
        comp_hint = f"（{top_comp_name.split('（')[0]}）" if top_comp_name else ""
        tips.append(f"基础站位正常{comp_hint}：主坦顶第1排中路，核心输出沉底角 (3,0) 或 (3,6) 并配1个相邻工具人防突进。")

    return PositioningAdvice(
        scout_basis=scout_basis,
        own_frontline_count=len(front),
        own_backline_count=len(back),
        own_carry_side=carry_side,
        own_carry_label=carry_label,
        opponent_heavy_side=opp_heavy,
        opponent_summary=opp_summary,
        recommended_carry_corner=rec_corner,
        tips=tips[:3],
        alerts=alerts[:2],
    )
