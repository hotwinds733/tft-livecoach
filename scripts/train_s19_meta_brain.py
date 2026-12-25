#!/usr/bin/env python3
"""Train Set 19 V19.2 High-Elo Meta Statistics & Pure-NumPy Expected Placement Model.

Reads deduplicated Ranked Challenger/GM Set 19 V19.2 matches from `data/meta_s19/matches_v19_2.jsonl`,
maps all Riot Unreal `DA_*` identifiers 1-to-1 to official CN Set 19 names, computes Empirical-Bayes
shrunk champion/item/trait/comp AVP & conditional Delta tables, and fits a 5-fold Match-Grouped
Ridge Expected Placement model exported as compact pure-NumPy JSON weights (`<0.2ms` on Win11).
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from tft_livecoach.coach.comp_recommender import SET19_COMP_TEMPLATES
from tft_livecoach.coach.item_recipes import CORE_RECIPES

CORE_ITEM_IDS: set[str] = {r.item_id for r in CORE_RECIPES}


def _load_cn_dictionaries(ddragon_dir: Path) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Load exact Riot DA_* ID -> CN Chinese display name maps for champions, items, traits."""
    champ_map: dict[str, str] = {}
    s19 = json.loads((ddragon_dir / "s19_champion_traits.json").read_text(encoding="utf-8"))
    for cid, info in s19.get("champions", {}).items():
        name = (info.get("name") or "").strip()
        if name:
            champ_map[cid] = name

    # Fallback aliases from tft-champion.json if any DA_* ID differs slightly
    if (ddragon_dir / "tft-champion.json").exists():
        raw_c = json.loads((ddragon_dir / "tft-champion.json").read_text(encoding="utf-8")).get("data", {})
        for cid, info in raw_c.items():
            if cid not in champ_map and info.get("name"):
                champ_map[cid] = str(info["name"]).strip()

    item_map: dict[str, str] = {r.item_id: r.item_name for r in CORE_RECIPES}
    if (ddragon_dir / "tft-item.json").exists():
        raw_i = json.loads((ddragon_dir / "tft-item.json").read_text(encoding="utf-8")).get("data", {})
        for iid, info in raw_i.items():
            if iid not in item_map and info.get("name"):
                item_map[iid] = str(info["name"]).strip()

    trait_map: dict[str, str] = {}
    if (ddragon_dir / "tft-trait.json").exists():
        raw_t = json.loads((ddragon_dir / "tft-trait.json").read_text(encoding="utf-8")).get("data", {})
        for tid, info in raw_t.items():
            if info.get("name"):
                trait_map[tid] = str(info["name"]).strip()

    return champ_map, item_map, trait_map


def _shrunk_delta(raw_delta: float, n: int, prior_n: float = 25.0) -> float:
    """Empirical-Bayes shrinkage toward 0 for small sample counts."""
    return raw_delta * (n / (n + prior_n))


def _meta_tier(avp: float, games: int) -> str:
    if games < 20:
        return "待观察"
    if avp <= 4.10:
        return "S"
    if avp <= 4.40:
        return "A"
    if avp <= 4.70:
        return "B"
    return "C"


def _spearman_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    def _rank(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(len(a), dtype=np.float64)
        return ranks

    rt = _rank(y_true)
    rp = _rank(y_pred)
    rt -= rt.mean()
    rp -= rp.mean()
    denom = float(np.linalg.norm(rt) * np.linalg.norm(rp))
    return float(np.dot(rt, rp) / denom) if denom > 1e-12 else 0.0


def train_placement_ridge(
    boards: list[dict[str, Any]],
    champ_map: dict[str, str],
    trait_map: dict[str, str],
    min_feature_count: int = 25,
) -> dict[str, Any]:
    """Train a 5-fold Match-Grouped Ridge Expected Placement model (zero runtime deps on Win11)."""
    # Count feature frequencies
    feat_counts: Counter[str] = Counter()
    board_feats: list[tuple[str, float, dict[str, float]]] = []

    for b in boards:
        feats: dict[str, float] = {
            "num:level": float(b["level"]) / 10.0,
            "num:n_units": float(len(b["units"])) / 10.0,
            "num:n_3star": 0.0,
            "num:n_2star_high": 0.0,
            "num:n_items": 0.0,
            "num:star_sum": 0.0,
        }
        seen_c: set[str] = set()
        seen_i: Counter[str] = Counter()
        for u in b["units"]:
            cname = champ_map.get(u["character_id"])
            tier = int(u.get("tier", 1))
            rarity = int(u.get("rarity", 0))
            feats["num:star_sum"] += tier / 20.0
            if tier >= 3:
                feats["num:n_3star"] += 1.0
            if tier >= 2 and rarity >= 3:  # 4-cost / 5-cost 2-star
                feats["num:n_2star_high"] += 1.0
            if cname:
                if cname not in seen_c:
                    seen_c.add(cname)
                    feats[f"c:{cname}"] = 1.0
                    feat_counts[f"c:{cname}"] += 1
                if tier >= 2:
                    feats[f"c2:{cname}"] = 1.0
                    feat_counts[f"c2:{cname}"] += 1
                if tier >= 3:
                    feats[f"c3:{cname}"] = 1.0
                    feat_counts[f"c3:{cname}"] += 1
            for iid in u.get("itemNames") or []:
                if iid in CORE_ITEM_IDS:
                    feats["num:n_items"] += 1.0
                    seen_i[iid] += 1
        feats["num:n_items"] /= 15.0
        for iid, cnt in seen_i.items():
            key = f"i:{iid}"
            feats[key] = float(min(cnt, 3))
            feat_counts[key] += 1

        for t in b["traits"]:
            tname = trait_map.get(t["name"])
            if not tname:
                continue
            tier_cur = int(t.get("tier_current", 0))
            if tier_cur > 0:
                key = f"t:{tname}:{tier_cur}"
                feats[key] = 1.0
                feat_counts[key] += 1

        board_feats.append((b["match_id"], float(b["placement"]), feats))

    numeric_keys = ["num:level", "num:n_units", "num:n_3star", "num:n_2star_high", "num:n_items", "num:star_sum"]
    vocab = list(numeric_keys) + sorted(k for k, c in feat_counts.items() if c >= min_feature_count)
    feat_to_idx = {k: i for i, k in enumerate(vocab)}

    n = len(board_feats)
    d = len(vocab)
    X = np.zeros((n, d), dtype=np.float64)
    y = np.zeros(n, dtype=np.float64)
    match_ids: list[str] = []

    for row, (mid, pl, fdict) in enumerate(board_feats):
        match_ids.append(mid)
        y[row] = pl
        for k, v in fdict.items():
            idx = feat_to_idx.get(k)
            if idx is not None:
                X[row, idx] = v

    # Group strictly by match_id into 5 deterministic folds (ZERO lobby leakage)
    unique_mids = sorted(set(match_ids))
    mid_to_fold = {m: (i % 5) for i, m in enumerate(unique_mids)}
    folds = np.array([mid_to_fold[m] for m in match_ids], dtype=np.int32)

    best_alpha = 80.0
    best_rmse = 1e9
    best_oof = np.full(n, 4.5, dtype=np.float64)

    for alpha in (15.0, 40.0, 80.0, 150.0, 300.0):
        oof = np.zeros(n, dtype=np.float64)
        for fold in range(5):
            tr = folds != fold
            va = folds == fold
            X_tr = X[tr]
            y_tr = y[tr]
            y_mean = float(y_tr.mean())
            X_tr_c = X_tr
            A = X_tr_c.T @ X_tr_c + alpha * np.eye(d, dtype=np.float64)
            b_vec = X_tr_c.T @ (y_tr - y_mean)
            w = np.linalg.solve(A, b_vec)
            pred = np.clip(y_mean + X[va] @ w, 1.0, 8.0)
            oof[va] = pred
        rmse = float(np.sqrt(np.mean((oof - y) ** 2)))
        if rmse < best_rmse:
            best_rmse = rmse
            best_alpha = alpha
            best_oof = oof

    cv_mae = float(np.mean(np.abs(best_oof - y)))
    cv_spearman = _spearman_corr(y, best_oof)
    top4_acc = float(np.mean((best_oof <= 4.5) == (y <= 4.5)))
    base_rmse = float(np.sqrt(np.mean((4.5 - y) ** 2)))
    base_mae = float(np.mean(np.abs(4.5 - y)))

    # Fit final production weights on all V19.2 boards using best_alpha
    y_mean_all = float(y.mean())
    w_all = np.linalg.solve(X.T @ X + best_alpha * np.eye(d, dtype=np.float64), X.T @ (y - y_mean_all))

    # Keep only non-trivial weights to keep JSON compact
    weights = {vocab[i]: round(float(w_all[i]), 5) for i in range(d) if abs(float(w_all[i])) >= 1e-4}

    return {
        "model_type": "ridge_match_grouped_v1",
        "alpha": best_alpha,
        "intercept": round(y_mean_all, 5),
        "n_features": len(weights),
        "cv_metrics": {
            "folds": 5,
            "split_unit": "match_id (zero lobby leakage)",
            "n_matches": len(unique_mids),
            "n_boards": n,
            "cv_mae": round(cv_mae, 4),
            "cv_rmse": round(best_rmse, 4),
            "cv_spearman": round(cv_spearman, 4),
            "cv_top4_accuracy": round(top4_acc, 4),
            "baseline_mae": round(base_mae, 4),
            "baseline_rmse": round(base_rmse, 4),
        },
        "weights": weights,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build S19 V19.2 High-Elo Stats & Expected Placement Model")
    parser.add_argument("--matches", default="data/meta_s19/matches_v19_2.jsonl")
    parser.add_argument("--ddragon", default="data/static/ddragon")
    parser.add_argument("--out", default="data/static/meta_s19_high_elo.json")
    args = parser.parse_args()

    matches_path = Path(args.matches)
    if not matches_path.exists():
        raise SystemExit(f"Matches file not found: {matches_path}")

    champ_map, item_map, trait_map = _load_cn_dictionaries(Path(args.ddragon))

    matches: list[dict[str, Any]] = []
    seen_mid: set[str] = set()
    region_counts: Counter[str] = Counter()
    min_dt = 10**18
    max_dt = 0

    for line in matches_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        mid = rec.get("match_id", "")
        if not mid or mid in seen_mid:
            continue
        if rec.get("tft_set_number") != 19 or rec.get("queue_id") != 1100:
            continue
        seen_mid.add(mid)
        matches.append(rec)
        region_counts[str(rec.get("platform", "unknown")).upper()] += 1
        gdt = int(rec.get("game_datetime", 0))
        if gdt > 0:
            min_dt = min(min_dt, gdt)
            max_dt = max(max_dt, gdt)

    if not matches:
        raise SystemExit("No valid Set 19 Ranked matches found!")

    # Flatten to board records
    boards: list[dict[str, Any]] = []
    for m in matches:
        for p in m.get("participants", []):
            boards.append(
                {
                    "match_id": m["match_id"],
                    "platform": m.get("platform", ""),
                    "placement": int(p["placement"]),
                    "level": int(p.get("level", 8)),
                    "units": p.get("units", []),
                    "traits": p.get("traits", []),
                }
            )

    total_boards = len(boards)

    # 1. Champion stats & Champion-Item conditional Delta
    champ_pls: dict[str, list[int]] = defaultdict(list)
    champ_itemized_pls: dict[str, list[int]] = defaultdict(list)
    champ_stars: dict[str, list[int]] = defaultdict(list)
    champ_star3_pls: dict[str, list[int]] = defaultdict(list)
    champ_id_by_name: dict[str, str] = {}
    champ_item_pls: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    item_pls: dict[str, list[int]] = defaultdict(list)
    trait_tier_pls: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))

    # 2. Comp template matching & auto-discovery
    tpl_pls: dict[str, list[int]] = defaultdict(list)
    tpl_unit_counts: dict[str, Counter[str]] = defaultdict(Counter)
    tpl_item_counts: dict[str, Counter[str]] = defaultdict(Counter)
    cluster_pls: dict[str, list[int]] = defaultdict(list)
    cluster_units: dict[str, Counter[str]] = defaultdict(Counter)

    for b in boards:
        pl = b["placement"]
        seen_champs_board: set[str] = set()
        seen_itemized_champs_board: set[str] = set()
        seen_items_board: set[str] = set()
        board_champ_names: set[str] = set()
        board_active_traits: dict[str, int] = {}

        for u in b["units"]:
            cid = u.get("character_id", "")
            cname = champ_map.get(cid)
            if not cname:
                continue
            champ_id_by_name[cname] = cid
            board_champ_names.add(cname)
            tier = int(u.get("tier", 1))

            if cname not in seen_champs_board:
                seen_champs_board.add(cname)
                champ_pls[cname].append(pl)
                champ_stars[cname].append(tier)
                if tier >= 3:
                    champ_star3_pls[cname].append(pl)

            seen_u_items: set[str] = set()
            for iid in u.get("itemNames") or []:
                if iid not in CORE_ITEM_IDS:
                    continue
                if iid not in seen_items_board:
                    seen_items_board.add(iid)
                    item_pls[iid].append(pl)
                if iid not in seen_u_items:
                    seen_u_items.add(iid)
                    champ_item_pls[cname][iid].append(pl)
            if seen_u_items and cname not in seen_itemized_champs_board:
                seen_itemized_champs_board.add(cname)
                champ_itemized_pls[cname].append(pl)

        for t in b["traits"]:
            tname = trait_map.get(t.get("name", ""))
            if not tname:
                continue
            num_u = int(t.get("num_units", 0))
            tier_cur = int(t.get("tier_current", 0))
            if tier_cur > 0:
                board_active_traits[tname] = num_u
                trait_tier_pls[tname][str(num_u)].append(pl)

        # Match against our 12 official Set 19 Comp Templates
        best_tpl = None
        best_tpl_score = 0
        for tpl in SET19_COMP_TEMPLATES:
            c_hits = len(board_champ_names & set(tpl.core_units))
            carry_hits = len(board_champ_names & set(tpl.carry_units))
            t_hits = sum(1 for tr in tpl.core_traits if tr in board_active_traits)
            if (c_hits >= 4 and carry_hits >= 1) or (c_hits >= 3 and t_hits >= 2 and carry_hits >= 1):
                sc = c_hits * 3 + carry_hits * 4 + t_hits * 2
                if sc > best_tpl_score:
                    best_tpl_score = sc
                    best_tpl = tpl

        if best_tpl is not None:
            tpl_pls[best_tpl.comp_id].append(pl)
            for cn in board_champ_names:
                tpl_unit_counts[best_tpl.comp_id][cn] += 1
            for iid in seen_items_board:
                tpl_item_counts[best_tpl.comp_id][iid] += 1

        # Auto-discover top trait-pair clusters across Challenger boards
        non_unique = [
            (tname, num_u)
            for tname, num_u in board_active_traits.items()
            if num_u >= 2
        ]
        non_unique.sort(key=lambda kv: (-kv[1], kv[0]))
        if len(non_unique) >= 2:
            sig = f"{non_unique[0][1]}{non_unique[0][0]} + {non_unique[1][1]}{non_unique[1][0]}"
            cluster_pls[sig].append(pl)
            for cn in board_champ_names:
                cluster_units[sig][cn] += 1

    # Assemble structured JSON tables
    champions_out: dict[str, Any] = {}
    for cname, pls in sorted(champ_pls.items(), key=lambda kv: -len(kv[1])):
        g = len(pls)
        avp = sum(pls) / g
        itemized_pls = champ_itemized_pls.get(cname, pls)
        itemized_base_avp = sum(itemized_pls) / len(itemized_pls) if itemized_pls else avp
        top4 = sum(1 for p in pls if p <= 4) / g
        win = sum(1 for p in pls if p == 1) / g
        s3 = champ_star3_pls.get(cname, [])

        # Per-champion item conditional delta vs itemized-champion baseline (removes naked-bot bias)
        top_items = []
        for iid, ipls in champ_item_pls[cname].items():
            ig = len(ipls)
            if ig < 15:
                continue
            iavp = sum(ipls) / ig
            raw_delta = iavp - itemized_base_avp
            shrunk = _shrunk_delta(raw_delta, ig, prior_n=35.0)
            top_items.append(
                {
                    "item_id": iid,
                    "item_name": item_map.get(iid, iid),
                    "games": ig,
                    "avp": round(iavp, 2),
                    "delta": round(raw_delta, 2),
                    "shrunk_delta": round(shrunk, 3),
                }
            )
        top_items.sort(key=lambda x: (x["shrunk_delta"], -x["games"]))

        champions_out[cname] = {
            "id": champ_id_by_name.get(cname, ""),
            "games": g,
            "play_rate_pct": round(100.0 * g / total_boards, 2),
            "avp": round(avp, 2),
            "itemized_avp": round(itemized_base_avp, 2),
            "top4_rate_pct": round(100.0 * top4, 1),
            "win_rate_pct": round(100.0 * win, 1),
            "avg_star": round(sum(champ_stars[cname]) / g, 2),
            "star3_games": len(s3),
            "star3_avp": round(sum(s3) / len(s3), 2) if len(s3) >= 5 else None,
            "top_items": top_items[:8],
        }

    # Center global item Delta against weighted mean AVP across all 36 completed items (removes item-count survivorship bias)
    all_item_pl_sum = sum(sum(pls) for pls in item_pls.values())
    all_item_pl_cnt = sum(len(pls) for pls in item_pls.values())
    global_item_baseline = (all_item_pl_sum / all_item_pl_cnt) if all_item_pl_cnt else 4.2

    items_out: dict[str, Any] = {}
    for iid in sorted(CORE_ITEM_IDS):
        pls = item_pls.get(iid, [])
        g = len(pls)
        if g == 0:
            continue
        avp = sum(pls) / g
        top4 = sum(1 for p in pls if p <= 4) / g
        win = sum(1 for p in pls if p == 1) / g
        raw_d = avp - global_item_baseline
        items_out[iid] = {
            "item_name": item_map.get(iid, iid),
            "games": g,
            "play_rate_pct": round(100.0 * g / total_boards, 2),
            "avp": round(avp, 2),
            "delta_vs_45": round(raw_d, 2),
            "shrunk_delta_vs_45": round(_shrunk_delta(raw_d, g, prior_n=50.0), 3),
            "top4_rate_pct": round(100.0 * top4, 1),
            "win_rate_pct": round(100.0 * win, 1),
        }

    traits_out: dict[str, dict[str, Any]] = {}
    for tname, tiers in sorted(trait_tier_pls.items()):
        t_dict: dict[str, Any] = {}
        for num_s, pls in sorted(tiers.items(), key=lambda kv: int(kv[0])):
            g = len(pls)
            if g < 15:
                continue
            avp = sum(pls) / g
            t_dict[num_s] = {
                "games": g,
                "avp": round(avp, 2),
                "top4_rate_pct": round(100.0 * sum(1 for p in pls if p <= 4) / g, 1),
                "win_rate_pct": round(100.0 * sum(1 for p in pls if p == 1) / g, 1),
            }
        if t_dict:
            traits_out[tname] = t_dict

    comp_stats_out: dict[str, Any] = {}
    for tpl in SET19_COMP_TEMPLATES:
        pls = tpl_pls.get(tpl.comp_id, [])
        g = len(pls)
        if g > 0:
            avp = sum(pls) / g
            top4 = 100.0 * sum(1 for p in pls if p <= 4) / g
            win = 100.0 * sum(1 for p in pls if p == 1) / g
            top_u = [u for u, _ in tpl_unit_counts[tpl.comp_id].most_common(8)]
            top_i = [item_map.get(i, i) for i, _ in tpl_item_counts[tpl.comp_id].most_common(5)]
        else:
            avp, top4, win, top_u, top_i = 4.5, 50.0, 12.5, [], []
        comp_stats_out[tpl.comp_id] = {
            "comp_name": tpl.name,
            "games": g,
            "play_rate_pct": round(100.0 * g / total_boards, 2),
            "avp": round(avp, 2),
            "top4_rate_pct": round(top4, 1),
            "win_rate_pct": round(win, 1),
            "meta_tier": _meta_tier(avp, g),
            "top_observed_units": top_u,
            "top_observed_items": top_i,
        }

    discovered_comps = []
    for sig, pls in sorted(cluster_pls.items(), key=lambda kv: -len(kv[1])):
        g = len(pls)
        if g < 25:
            continue
        avp = sum(pls) / g
        discovered_comps.append(
            {
                "signature": sig,
                "games": g,
                "avp": round(avp, 2),
                "top4_rate_pct": round(100.0 * sum(1 for p in pls if p <= 4) / g, 1),
                "win_rate_pct": round(100.0 * sum(1 for p in pls if p == 1) / g, 1),
                "meta_tier": _meta_tier(avp, g),
                "top_units": [u for u, _ in cluster_units[sig].most_common(8)],
            }
        )
    discovered_comps.sort(key=lambda x: (x["avp"], -x["games"]))

    # 3. Train Pure-NumPy Match-Grouped Ridge Expected Placement Model
    placement_model = train_placement_ridge(boards, champ_map, trait_map, min_feature_count=25)

    min_dt_str = datetime.datetime.fromtimestamp(min_dt / 1000, tz=datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    max_dt_str = datetime.datetime.fromtimestamp(max_dt / 1000, tz=datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    bundle = {
        "schema_version": "s19_high_elo_meta_v1",
        "meta": {
            "patch": "V19.2 (Set 19 棱彩音乐盛典 · 与国服 12/16 同步版本对齐)",
            "queue": "Ranked TFT (queue_id=1100, Challenger & Grandmaster)",
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "match_date_range_utc": [min_dt_str, max_dt_str],
            "total_matches": len(matches),
            "total_boards": total_boards,
            "region_matches": dict(region_counts),
            "augments_note": "Riot tft-match-v1 官方接口按公平政策不包含海克斯字段，海克斯仍采用版本上下文规则 + 大模型分析。",
        },
        "comp_templates": comp_stats_out,
        "discovered_top_comps": discovered_comps[:15],
        "items": items_out,
        "champions": champions_out,
        "traits": traits_out,
        "placement_model": placement_model,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")

    cv = placement_model["cv_metrics"]
    print(f"Saved high-elo V19.2 meta brain -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    print(f"Matches: {len(matches)} ({total_boards} boards) | Regions: {dict(region_counts)}")
    print(f"Date range: {min_dt_str} -> {max_dt_str}")
    print(
        f"5-fold Match-Grouped CV: MAE={cv['cv_mae']:.3f} (base {cv['baseline_mae']:.3f}), "
        f"RMSE={cv['cv_rmse']:.3f} (base {cv['baseline_rmse']:.3f}), "
        f"Spearman={cv['cv_spearman']:.3f}, Top4 Acc={cv['cv_top4_accuracy']*100:.1f}%"
    )
    print("\nTop 6 V19.2 Challenger Comps (by AVP):")
    for c in discovered_comps[:6]:
        print(f"  [{c['meta_tier']}] {c['signature']:22s} | AVP {c['avp']:.2f} | Top4 {c['top4_rate_pct']:4.1f}% | n={c['games']}")
    print("\nTop 6 Craftable Items (by V19.2 Challenger AVP):")
    for iid, info in sorted(items_out.items(), key=lambda kv: kv[1]["avp"])[:6]:
        print(f"  {info['item_name']:10s} | AVP {info['avp']:.2f} (Δ{info['delta_vs_45']:+.2f}) | n={info['games']}")


if __name__ == "__main__":
    main()
