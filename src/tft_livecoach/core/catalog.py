"""Static TFT Set catalog loader & Chinese fuzzy matcher (Riot Data Dragon zh_CN)."""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class ChampionEntry:
    champion_id: str
    name: str
    tier: int
    image_filename: str
    icon_path: Optional[Path] = None


def _clean_cn(text: str) -> str:
    """Keep Chinese characters and alphanumerics for robust fuzzy matching."""
    return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", text).strip()


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


class TFTCatalog:
    """Loads official Riot Data Dragon zh_CN champion/trait/item/augment catalog with explicit provenance."""

    def __init__(
        self,
        ddragon_dir: Path,
        patch_version: str = "16.24.1",
        cn_patch: str = "19.2",
        cn_hotfix: str = "19.2b",
    ) -> None:
        self.ddragon_dir = Path(ddragon_dir)
        self.patch_version = patch_version
        self.icons_dir = self.ddragon_dir / "icons"
        self.champions: dict[str, ChampionEntry] = {}
        self.name_to_entries: dict[str, list[ChampionEntry]] = {}
        self.traits: dict[str, str] = {}
        self.items: dict[str, str] = {}
        self.augments: dict[str, str] = {}
        self.champion_traits: dict[str, list[str]] = {}
        self.provenance: dict[str, object] = {
            "source": "Riot Data Dragon zh_CN",
            "ddragon_bundle_version": patch_version,
            "json_internal_versions": {},
            "cn_patch": cn_patch,
            "cn_hotfix": cn_hotfix,
            "field_provenance": {
                "champion_names_ids_tiers_icons": "ddragon:tft-champion.json (verified)",
                "trait_names_ids": "ddragon:tft-trait.json (verified)",
                "item_names_ids": "ddragon:tft-item.json (verified)",
                "augment_names_ids": "ddragon:tft-augments.json (verified)",
                "champion_traits": "unknown",
                "item_recipes": "unknown (absent from Data Dragon 16.24.1; requires official patch verification)",
                "champion_ability_numbers": "unknown (absent from Data Dragon 16.24.1; requires official patch verification)",
            },
        }
        self._load()

    def _load(self) -> None:
        champ_file = self.ddragon_dir / "tft-champion.json"
        if not champ_file.exists():
            raise FileNotFoundError(
                f"Missing {champ_file}. Run `tft-livecoach sync-catalog` first."
            )
        with champ_file.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        self.patch_version = raw.get("version", self.patch_version)
        self.provenance["ddragon_bundle_version"] = self.patch_version
        self.provenance["json_internal_versions"]["tft-champion.json"] = raw.get("version", "unknown")
        for cid, info in raw.get("data", {}).items():
            name = info.get("name", "").strip()
            tier = int(info.get("tier") or 1)
            img = info.get("image", {}).get("full", "")
            icon_p = self.icons_dir / img if img else None
            if icon_p and not icon_p.exists():
                icon_p = None
            entry = ChampionEntry(
                champion_id=cid,
                name=name,
                tier=tier,
                image_filename=img,
                icon_path=icon_p,
            )
            self.champions[cid] = entry
            clean = _clean_cn(name)
            if clean:
                self.name_to_entries.setdefault(clean, []).append(entry)

        for attr, fn in [
            ("traits", "tft-trait.json"),
            ("items", "tft-item.json"),
            ("augments", "tft-augments.json"),
        ]:
            fp = self.ddragon_dir / fn
            if fp.exists():
                with fp.open("r", encoding="utf-8") as f:
                    raw_obj = json.load(f)
                self.provenance["json_internal_versions"][fn] = raw_obj.get("version", "unknown")
                d = raw_obj.get("data", {})
                setattr(self, attr, {k: v.get("name", "") for k, v in d.items()})

        ct_file = self.ddragon_dir / "s19_champion_traits.json"
        if ct_file.exists():
            with ct_file.open("r", encoding="utf-8") as f:
                ct_obj = json.load(f)
            for cid, cinfo in ct_obj.get("champions", {}).items():
                tr_list = [str(t).strip() for t in cinfo.get("traits", []) if str(t).strip()]
                if tr_list:
                    self.champion_traits[cid] = tr_list
            fp_prov = self.provenance.get("field_provenance")
            if isinstance(fp_prov, dict):
                fp_prov["champion_traits"] = (
                    f"cn_official_gtimg:{ct_obj.get('version', '?')}:{ct_obj.get('season', '?')} (verified)"
                )

    def get_champion_traits(self, champion_id: str) -> list[str]:
        """Return official Chinese trait names for a champion_id (empty list if unavailable)."""
        return self.champion_traits.get(champion_id, [])

    @classmethod
    def sync_from_ddragon(cls, ddragon_dir: Path, download_icons: bool = False) -> "TFTCatalog":
        """Download latest Riot Data Dragon zh_CN TFT JSON files (and optionally icons)."""
        ddragon_dir = Path(ddragon_dir)
        ddragon_dir.mkdir(parents=True, exist_ok=True)
        headers = {"User-Agent": "TFT-LiveCoach/0.1"}

        req = urllib.request.Request(
            "https://ddragon.leagueoflegends.com/api/versions.json", headers=headers
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            version = json.loads(resp.read().decode("utf-8"))[0]

        for fn in ["tft-champion.json", "tft-trait.json", "tft-item.json", "tft-augments.json"]:
            url = f"https://ddragon.leagueoflegends.com/cdn/{version}/data/zh_CN/{fn}"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                content = resp.read()
            (ddragon_dir / fn).write_bytes(content)

        catalog = cls(ddragon_dir, patch_version=version)
        if download_icons:
            catalog.download_champion_icons()
        return catalog

    def download_champion_icons(self) -> int:
        """Download Set champion splash tiles from Data Dragon for visual matching."""
        self.icons_dir.mkdir(parents=True, exist_ok=True)
        headers = {"User-Agent": "TFT-LiveCoach/0.1"}
        downloaded = 0
        for cid, entry in list(self.champions.items()):
            if not entry.image_filename:
                continue
            dst = self.icons_dir / entry.image_filename
            if not dst.exists():
                url = (
                    f"https://ddragon.leagueoflegends.com/cdn/{self.patch_version}"
                    f"/img/tft-champion/{entry.image_filename}"
                )
                try:
                    req = urllib.request.Request(url, headers=headers)
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        dst.write_bytes(resp.read())
                    downloaded += 1
                except Exception:
                    continue
            if dst.exists():
                updated = ChampionEntry(
                    champion_id=entry.champion_id,
                    name=entry.name,
                    tier=entry.tier,
                    image_filename=entry.image_filename,
                    icon_path=dst,
                )
                self.champions[cid] = updated
        # Refresh name index with icon paths
        self.name_to_entries.clear()
        for entry in self.champions.values():
            clean = _clean_cn(entry.name)
            if clean:
                self.name_to_entries.setdefault(clean, []).append(entry)
        return downloaded

    def match_champion_name(
        self,
        raw_text: str,
        cost_hint: Optional[int] = None,
        min_score: float = 0.55,
    ) -> tuple[Optional[ChampionEntry], float]:
        """Match noisy Chinese OCR text to the closest Set champion name."""
        cleaned = _clean_cn(raw_text)
        if not cleaned:
            return None, 0.0

        # 1. Exact match first
        if cleaned in self.name_to_entries:
            entries = self.name_to_entries[cleaned]
            if cost_hint is not None:
                for e in entries:
                    if e.tier == cost_hint:
                        return e, 1.0
            return entries[0], 1.0

        # 2. Substring / edit-distance fuzzy match
        best_entry: Optional[ChampionEntry] = None
        best_score = 0.0
        for name_key, entries in self.name_to_entries.items():
            max_len = max(len(cleaned), len(name_key))
            dist = _levenshtein(cleaned, name_key)
            sim = 1.0 - (dist / max_len)

            # Bonus if one cleanly contains the other (handles leading/trailing OCR artifact)
            if len(name_key) >= 2 and name_key in cleaned:
                sim = max(sim, 0.88 - 0.04 * (len(cleaned) - len(name_key)))
            elif len(cleaned) >= 2 and cleaned in name_key:
                sim = max(sim, len(cleaned) / len(name_key) * 0.90)

            # Character overlap boost for 2-3 char Chinese names with 1 misread stroke
            overlap = len(set(cleaned) & set(name_key)) / max(len(set(name_key)), 1)
            score = 0.75 * sim + 0.25 * overlap

            # Soft cost tie-breaker
            chosen = entries[0]
            if cost_hint is not None:
                matched_cost = [e for e in entries if e.tier == cost_hint]
                if matched_cost:
                    chosen = matched_cost[0]
                    score = min(1.0, score + 0.04)
                else:
                    score = max(0.0, score - 0.05)

            if score > best_score:
                best_score = score
                best_entry = chosen

        if best_entry is not None and best_score >= min_score:
            return best_entry, round(min(best_score, 1.0), 4)
        return None, round(best_score, 4)
