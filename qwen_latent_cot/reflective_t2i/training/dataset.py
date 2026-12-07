"""Generator-agnostic edit-pair dataset with split-isolation and aspect-ratio invariants."""

from __future__ import annotations

import glob
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Sequence

from PIL import Image
import torch
from torch.utils.data import Dataset


DEFAULT_PATH_REMAPS: tuple[tuple[str, str], ...] = (
    ("/mnt/sfs/unimoe_dataset", "/data/unimoe_dataset"),
)


def _active_path_remaps(
    path_remaps: Sequence[tuple[str, str]] = DEFAULT_PATH_REMAPS,
) -> tuple[tuple[str, str], ...]:
    """Activate a prefix remap only on hosts where old_prefix is absent and new_prefix exists."""
    active = []
    for old_prefix, new_prefix in path_remaps:
        if not Path(old_prefix).exists() and Path(new_prefix).exists():
            active.append((old_prefix, new_prefix))
    return tuple(active)


def _resolve_path(
    root: Path,
    value: str,
    active_remaps: Sequence[tuple[str, str]] = (),
) -> Path:
    raw = str(value)
    for old_prefix, new_prefix in active_remaps:
        if raw.startswith(old_prefix):
            return Path(new_prefix + raw[len(old_prefix) :])
    p = Path(raw)
    return p if p.is_absolute() else (root / p)


def _crop_dimensions(size: tuple[int, int], box: Sequence[float] | None) -> tuple[int, int]:
    w, h = int(size[0]), int(size[1])
    if not box or len(box) != 4:
        return w, h
    x0, y0, x1, y1 = [float(v) for v in box]
    if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.0 + 1e-4:
        x0, x1 = x0 * w, x1 * w
        y0, y1 = y0 * h, y1 * h
    left = max(0, min(w - 1, int(round(x0))))
    top = max(0, min(h - 1, int(round(y0))))
    right = max(left + 1, min(w, int(round(x1))))
    bottom = max(top + 1, min(h, int(round(y1))))
    return right - left, bottom - top


def _crop_box(img: Image.Image, box: Sequence[float] | None) -> Image.Image:
    if not box or len(box) != 4:
        return img
    w, h = img.size
    x0, y0, x1, y1 = [float(v) for v in box]
    if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.0 + 1e-4:
        x0, x1 = x0 * w, x1 * w
        y0, y1 = y0 * h, y1 * h
    left = max(0, min(w - 1, int(round(x0))))
    top = max(0, min(h - 1, int(round(y0))))
    right = max(left + 1, min(w, int(round(x1))))
    bottom = max(top + 1, min(h, int(round(y1))))
    return img.crop((left, top, right, bottom))


def compute_aspect_ratio_rel_diff(src_size: tuple[int, int], tar_size: tuple[int, int]) -> float:
    sw, sh = max(1, int(src_size[0])), max(1, int(src_size[1]))
    tw, th = max(1, int(tar_size[0])), max(1, int(tar_size[1]))
    src_ar = float(sw) / float(sh)
    tar_ar = float(tw) / float(th)
    return abs(src_ar - tar_ar) / max(src_ar, tar_ar, 1e-6)


def check_pair_aspect_ratio(
    source_path: str | Path,
    target_path: str | Path,
    *,
    geometry: dict[str, Any] | None = None,
    max_aspect_ratio_rel_diff: float = 0.02,
) -> tuple[bool, tuple[int, int], tuple[int, int], float]:
    """Header-only check verifying post-crop source and target aspect ratios match within tolerance."""
    with Image.open(source_path) as s_im:
        src_sz = s_im.size
    with Image.open(target_path) as t_im:
        tar_sz = t_im.size
    if isinstance(geometry, dict):
        src_sz = _crop_dimensions(src_sz, geometry.get("source_crop"))
        tar_sz = _crop_dimensions(tar_sz, geometry.get("target_crop"))
    rel_diff = compute_aspect_ratio_rel_diff(src_sz, tar_sz)
    return rel_diff <= float(max_aspect_ratio_rel_diff), src_sz, tar_sz, rel_diff


def load_shared_fov_pair(
    source_path: str | Path,
    target_path: str | Path,
    width: int,
    height: int,
    *,
    geometry: dict[str, Any] | None = None,
    max_aspect_ratio_rel_diff: float = 0.02,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load `(source, target, valid_mask)` in [-1, 1] RGB aligned on a shared letterbox canvas."""
    with Image.open(source_path) as s_im:
        src = s_im.convert("RGB")
    with Image.open(target_path) as t_im:
        tar = t_im.convert("RGB")

    if isinstance(geometry, dict):
        src = _crop_box(src, geometry.get("source_crop"))
        tar = _crop_box(tar, geometry.get("target_crop"))

    sw, sh = src.size
    tw, th = tar.size
    rel_ar_diff = compute_aspect_ratio_rel_diff((sw, sh), (tw, th))
    if rel_ar_diff > float(max_aspect_ratio_rel_diff):
        raise ValueError(
            f"Source/target aspect ratio mismatch ({sw}x{sh} vs {tw}x{th}, "
            f"rel_diff={rel_ar_diff:.4f} > {max_aspect_ratio_rel_diff}) for {source_path} -> {target_path}"
        )

    scale = min(float(width) / max(sw, 1), float(height) / max(sh, 1))
    rw = max(1, min(int(width), int(round(sw * scale))))
    rh = max(1, min(int(height), int(round(sh * scale))))
    x_off = (int(width) - rw) // 2
    y_off = (int(height) - rh) // 2

    src_resized = src.resize((rw, rh), Image.Resampling.BICUBIC)
    tar_resized = tar.resize((rw, rh), Image.Resampling.BICUBIC)

    import numpy as np

    src_arr = np.asarray(src_resized, dtype=np.float32)
    tar_arr = np.asarray(tar_resized, dtype=np.float32)
    pad_top = y_off
    pad_bottom = max(0, int(height) - rh - y_off)
    pad_left = x_off
    pad_right = max(0, int(width) - rw - x_off)
    if pad_top or pad_bottom or pad_left or pad_right:
        src_arr = np.pad(src_arr, ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)), mode="edge")
        tar_arr = np.pad(tar_arr, ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)), mode="edge")

    src_t = torch.from_numpy(src_arr).permute(2, 0, 1) / 127.5 - 1.0
    tar_t = torch.from_numpy(tar_arr).permute(2, 0, 1) / 127.5 - 1.0
    valid = torch.zeros((1, int(height), int(width)), dtype=torch.float32)
    valid[:, y_off : y_off + rh, x_off : x_off + rw] = 1.0
    return src_t, tar_t, valid


def _resolve_prompt_family(raw: dict[str, Any]) -> str:
    explicit = str(raw.get("prompt_family") or "").strip()
    if explicit:
        return explicit
    scene = " ".join(
        str(
            raw.get("source_caption")
            or raw.get("original_prompt")
            or raw.get("target_caption")
            or raw.get("tail_condition")
            or ""
        )
        .lower()
        .split()
    )
    if scene:
        return "prompt_sha1:" + hashlib.sha1(scene.encode("utf-8")).hexdigest()[:16]
    return ""


class ReflectiveEditPairDataset(Dataset):
    """Loads approved edit pairs from JSONL manifests with split-isolation and geometry checks."""

    def __init__(
        self,
        manifest_paths: str | Sequence[str | Path],
        *,
        width: int,
        height: int,
        split: str = "train",
        max_records: int | None = None,
        seed: int = 31,
        verify_files: bool = False,
        verify_geometry: bool = False,
        strict_geometry: bool = True,
        max_aspect_ratio_rel_diff: float = 0.02,
        move_oversample: int = 1,
        count_remove_oversample: int = 1,
        count_add_oversample: int = 1,
        filter_style: bool = False,
        filter_ambiguous: bool = False,
        require_target_caption: bool = False,
        path_remaps: Sequence[tuple[str, str]] = DEFAULT_PATH_REMAPS,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.split = str(split)
        self.max_aspect_ratio_rel_diff = float(max_aspect_ratio_rel_diff)
        self.path_remaps = _active_path_remaps(path_remaps)

        if isinstance(manifest_paths, (str, Path)):
            expanded = sorted(glob.glob(str(manifest_paths)))
            paths = [Path(p).resolve() for p in (expanded if expanded else [str(manifest_paths)])]
        else:
            paths = []
            for item in manifest_paths:
                expanded = sorted(glob.glob(str(item)))
                paths.extend(Path(p).resolve() for p in (expanded if expanded else [str(item)]))

        rows: list[dict[str, Any]] = []
        source_family_splits: dict[str, str] = {}
        prompt_family_splits: dict[str, str] = {}
        split_source_families: set[str] = set()
        split_prompt_families: set[str] = set()

        total_manifest_rows = 0
        split_candidate_rows = 0
        rejected_unapproved = 0
        rejected_style_filter = 0
        rejected_ambiguous = 0
        rejected_missing_caption = 0
        rejected_missing_fields = 0
        rejected_missing_files = 0
        aspect_mismatches: list[dict[str, Any]] = []

        for mpath in paths:
            root = mpath.parent
            with mpath.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    total_manifest_rows += 1
                    raw = json.loads(line)
                    row_split = str(raw.get("split", "train"))

                    sfam = str(
                        raw.get("source_family")
                        or hashlib.sha1(str(raw.get("source_image", "")).encode("utf-8")).hexdigest()[:16]
                    )
                    prev_s_split = source_family_splits.setdefault(sfam, row_split)
                    if prev_s_split != row_split:
                        raise ValueError(f"source_family {sfam} crosses splits ({prev_s_split} vs {row_split})")

                    pfam = _resolve_prompt_family(raw)
                    if pfam:
                        prev_p_split = prompt_family_splits.setdefault(pfam, row_split)
                        if prev_p_split != row_split:
                            raise ValueError(f"prompt_family {pfam} crosses splits ({prev_p_split} vs {row_split})")

                    if row_split != self.split:
                        continue
                    split_candidate_rows += 1

                    if not bool(raw.get("semantic_approved", raw.get("approved", True))):
                        rejected_unapproved += 1
                        continue
                    if filter_style and bool(raw.get("is_global_style_filter", False)):
                        rejected_style_filter += 1
                        continue
                    if filter_ambiguous and bool(raw.get("is_ambiguous", False)):
                        rejected_ambiguous += 1
                        continue
                    src = raw.get("source_image")
                    tar = raw.get("target_image")
                    edit = " ".join(
                        str(raw.get("edit_instruction") or raw.get("edit_condition") or raw.get("instruction") or "").split()
                    )
                    if not src or not tar or not edit:
                        rejected_missing_fields += 1
                        continue
                    target_cap = str(raw.get("target_caption") or raw.get("tail_condition") or "").strip()
                    short_target = str(raw.get("short_target_prompt") or "").strip()
                    if require_target_caption and not (target_cap or short_target):
                        rejected_missing_caption += 1
                        continue
                    src_p = _resolve_path(root, src, self.path_remaps)
                    tar_p = _resolve_path(root, tar, self.path_remaps)
                    uid = str(raw.get("uid") or f"{mpath.stem}_{len(rows)}")

                    if verify_files or verify_geometry:
                        if not src_p.exists() or not tar_p.exists():
                            rejected_missing_files += 1
                            continue
                    if verify_geometry:
                        ok_ar, src_sz, tar_sz, rel_diff = check_pair_aspect_ratio(
                            src_p,
                            tar_p,
                            geometry=raw.get("geometry"),
                            max_aspect_ratio_rel_diff=self.max_aspect_ratio_rel_diff,
                        )
                        if not ok_ar:
                            if strict_geometry:
                                raise ValueError(
                                    f"Aspect ratio mismatch in uid={uid}: {src_sz} vs {tar_sz} "
                                    f"(rel_diff={rel_diff:.4f} > {self.max_aspect_ratio_rel_diff})"
                                )
                            aspect_mismatches.append(
                                {
                                    "uid": uid,
                                    "source_size": src_sz,
                                    "target_size": tar_sz,
                                    "rel_diff": round(rel_diff, 5),
                                }
                            )
                            continue

                    split_source_families.add(sfam)
                    if pfam:
                        split_prompt_families.add(pfam)

                    action_tag = (
                        raw.get("edit_semantics", {}).get("edit_action")
                        if isinstance(raw.get("edit_semantics"), dict)
                        else None
                    ) or raw.get("verified_task_type") or raw.get("semantic_task") or raw.get("task") or "other"
                    rows.append(
                        {
                            "uid": uid,
                            "source_image": str(src_p),
                            "target_image": str(tar_p),
                            "edit_instruction": edit,
                            "original_prompt": str(raw.get("source_caption") or raw.get("original_prompt") or "").strip(),
                            "target_caption": target_cap,
                            "short_target_prompt": short_target,
                            "geometry": raw.get("geometry"),
                            "semantic_task": str(action_tag),
                            "source_family": sfam,
                            "prompt_family": pfam,
                        }
                    )

        base_rows_for_oversample = list(rows)
        if move_oversample > 1:
            moves = [
                row
                for row in base_rows_for_oversample
                if row["semantic_task"].strip().lower() in {"move", "spatial_move", "spatial"}
            ]
            rows.extend(moves * (int(move_oversample) - 1))
        if count_remove_oversample > 1:
            cnt_rem = [
                row
                for row in base_rows_for_oversample
                if row["semantic_task"].strip().lower() in {"count_remove", "count_reduce"}
            ]
            rows.extend(cnt_rem * (int(count_remove_oversample) - 1))
        if count_add_oversample > 1:
            cnt_add = [
                row
                for row in base_rows_for_oversample
                if row["semantic_task"].strip().lower() in {"count_add", "count_increase"}
            ]
            rows.extend(cnt_add * (int(count_add_oversample) - 1))

        if max_records is not None and len(rows) > int(max_records):
            rng = random.Random(int(seed))
            rng.shuffle(rows)
            rows = rows[: int(max_records)]

        if not rows:
            raise ValueError(f"No valid rows found for split={self.split} in {paths}")
        self.rows = rows
        self.stats: dict[str, Any] = {
            "split": self.split,
            "total_manifest_rows": total_manifest_rows,
            "split_candidate_rows": split_candidate_rows,
            "kept_rows": len(self.rows),
            "rejected_unapproved": rejected_unapproved,
            "rejected_style_filter": rejected_style_filter,
            "rejected_ambiguous": rejected_ambiguous,
            "rejected_missing_caption": rejected_missing_caption,
            "rejected_missing_fields": rejected_missing_fields,
            "rejected_missing_files": rejected_missing_files,
            "rejected_aspect_mismatch": len(aspect_mismatches),
            "aspect_mismatches": aspect_mismatches,
            "unique_source_families": len(split_source_families),
            "unique_prompt_families": len(split_prompt_families),
        }

    def audit_geometry(self, *, max_samples: int | None = None) -> dict[str, Any]:
        """Audit image header aspect-ratio consistency across loaded rows without decoding full RGB arrays."""
        subset = self.rows if max_samples is None else self.rows[: int(max_samples)]
        missing_uids: list[str] = []
        mismatches: list[dict[str, Any]] = []
        for row in subset:
            sp = Path(row["source_image"])
            tp = Path(row["target_image"])
            if not sp.exists() or not tp.exists():
                missing_uids.append(row["uid"])
                continue
            ok_ar, src_sz, tar_sz, rel_diff = check_pair_aspect_ratio(
                sp,
                tp,
                geometry=row["geometry"],
                max_aspect_ratio_rel_diff=self.max_aspect_ratio_rel_diff,
            )
            if not ok_ar:
                mismatches.append(
                    {
                        "uid": row["uid"],
                        "source_size": src_sz,
                        "target_size": tar_sz,
                        "rel_diff": round(rel_diff, 5),
                    }
                )
        return {
            "split": self.split,
            "audited_pairs": len(subset),
            "missing_files": len(missing_uids),
            "missing_uids": missing_uids,
            "aspect_mismatch_count": len(mismatches),
            "aspect_mismatches": mismatches,
        }

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        src, tar, valid = load_shared_fov_pair(
            row["source_image"],
            row["target_image"],
            self.width,
            self.height,
            geometry=row["geometry"],
            max_aspect_ratio_rel_diff=self.max_aspect_ratio_rel_diff,
        )
        return {
            "uid": row["uid"],
            "source_rgb": src,
            "target_rgb": tar,
            "valid": valid,
            "edit_instruction": row["edit_instruction"],
            "original_prompt": row["original_prompt"],
            "target_caption": row["target_caption"],
            "short_target_prompt": row["short_target_prompt"],
            "semantic_task": row["semantic_task"],
        }


class PreencodedEditPairDataset(Dataset):
    """Zero-VAE, memory-mapped dataset loading sharded bf16 latents from `scripts/preencode_latents64.py`.

    Eliminates online PIL decode and frozen VAE encoding during training while preserving
    identical Phase 2 filtering, split-isolation checks, and action-bucket oversampling.
    """

    def __init__(
        self,
        preencoded_dir: str | Path,
        *,
        split: str = "train",
        max_records: int | None = None,
        seed: int = 31,
        move_oversample: int = 1,
        count_remove_oversample: int = 1,
        count_add_oversample: int = 1,
        filter_style: bool = False,
        filter_ambiguous: bool = False,
        require_target_caption: bool = False,
    ) -> None:
        import numpy as np

        self.root = Path(preencoded_dir).resolve()
        self.split = str(split)

        done_paths = sorted(self.root.glob("shard_*.done.json"))
        if not done_paths:
            raise FileNotFoundError(f"No pre-encoded shard_*.done.json found under {self.root}")

        self._shard_meta: dict[int, dict[str, Any]] = {}
        self._mmaps: dict[int, tuple[np.memmap, np.memmap, np.memmap]] = {}

        rows: list[dict[str, Any]] = []
        source_family_splits: dict[str, str] = {}
        prompt_family_splits: dict[str, str] = {}
        total_manifest_rows = 0
        rejected_unapproved = 0
        rejected_style_filter = 0
        rejected_ambiguous = 0
        rejected_missing_caption = 0
        rejected_missing_fields = 0

        for dp in done_paths:
            sinfo = json.loads(dp.read_text(encoding="utf-8"))
            sidx = int(sinfo["shard_idx"])
            count = int(sinfo["count"])
            lat_shape = tuple(int(v) for v in sinfo["latent_shape"])
            self._shard_meta[sidx] = {
                "count": count,
                "latent_shape": lat_shape,
                "storage_dtype": str(sinfo.get("storage_dtype", "bfloat16")),
                "src_path": self.root / f"shard_{sidx:03d}.src.bin",
                "tar_path": self.root / f"shard_{sidx:03d}.tar.bin",
                "mask_path": self.root / f"shard_{sidx:03d}.mask.bin",
            }
            meta_path = self.root / f"shard_{sidx:03d}.meta.jsonl"
            with meta_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    total_manifest_rows += 1
                    raw = json.loads(line)
                    row_split = str(raw.get("split", "train"))
                    sfam = str(raw.get("source_family") or raw.get("uid") or "")
                    if sfam:
                        prev_s = source_family_splits.setdefault(sfam, row_split)
                        if prev_s != row_split:
                            raise ValueError(f"source_family {sfam} crosses splits ({prev_s} vs {row_split})")
                    pfam = _resolve_prompt_family(raw)
                    if pfam:
                        prev_p = prompt_family_splits.setdefault(pfam, row_split)
                        if prev_p != row_split:
                            raise ValueError(f"prompt_family {pfam} crosses splits ({prev_p} vs {row_split})")

                    if row_split != self.split:
                        continue
                    if not bool(raw.get("semantic_approved", True)):
                        rejected_unapproved += 1
                        continue
                    if filter_style and bool(raw.get("is_global_style_filter", False)):
                        rejected_style_filter += 1
                        continue
                    if filter_ambiguous and bool(raw.get("is_ambiguous", False)):
                        rejected_ambiguous += 1
                        continue
                    edit = " ".join(str(raw.get("edit_instruction") or "").split()).strip()
                    if not edit:
                        rejected_missing_fields += 1
                        continue
                    target_cap = str(raw.get("target_caption") or "").strip()
                    short_target = str(raw.get("short_target_prompt") or "").strip()
                    if require_target_caption and not (target_cap or short_target):
                        rejected_missing_caption += 1
                        continue
                    rows.append(
                        {
                            "shard_idx": sidx,
                            "row_idx": int(raw["row_idx"]),
                            "uid": str(raw["uid"]),
                            "edit_instruction": edit,
                            "original_prompt": str(raw.get("source_caption") or "").strip(),
                            "target_caption": target_cap,
                            "short_target_prompt": short_target,
                            "semantic_task": str(raw.get("semantic_task") or "other"),
                        }
                    )

        base_rows = list(rows)
        if move_oversample > 1:
            moves = [r for r in base_rows if r["semantic_task"].strip().lower() in {"move", "spatial_move", "spatial"}]
            rows.extend(moves * (int(move_oversample) - 1))
        if count_remove_oversample > 1:
            crem = [r for r in base_rows if r["semantic_task"].strip().lower() in {"count_remove", "count_reduce"}]
            rows.extend(crem * (int(count_remove_oversample) - 1))
        if count_add_oversample > 1:
            cadd = [r for r in base_rows if r["semantic_task"].strip().lower() in {"count_add", "count_increase"}]
            rows.extend(cadd * (int(count_add_oversample) - 1))

        if max_records is not None and len(rows) > int(max_records):
            rng = random.Random(int(seed))
            rng.shuffle(rows)
            rows = rows[: int(max_records)]

        if not rows:
            raise ValueError(f"No valid pre-encoded rows found for split={self.split} in {self.root}")
        self.rows = rows
        self.stats: dict[str, Any] = {
            "split": self.split,
            "preencoded": True,
            "total_manifest_rows": total_manifest_rows,
            "kept_rows": len(self.rows),
            "rejected_unapproved": rejected_unapproved,
            "rejected_style_filter": rejected_style_filter,
            "rejected_ambiguous": rejected_ambiguous,
            "rejected_missing_caption": rejected_missing_caption,
            "rejected_missing_fields": rejected_missing_fields,
        }

    def _get_shard_mmaps(self, shard_idx: int):
        pair = self._mmaps.get(shard_idx)
        if pair is not None:
            return pair
        import numpy as np

        info = self._shard_meta[shard_idx]
        count = int(info["count"])
        c, lh, lw = info["latent_shape"]
        src_mm = np.memmap(info["src_path"], dtype=np.uint16, mode="r", shape=(count, c, lh, lw))
        tar_mm = np.memmap(info["tar_path"], dtype=np.uint16, mode="r", shape=(count, c, lh, lw))
        msk_mm = np.memmap(info["mask_path"], dtype=np.uint8, mode="r", shape=(count, 1, lh, lw))
        pair = (src_mm, tar_mm, msk_mm)
        self._mmaps[shard_idx] = pair
        return pair

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        src_mm, tar_mm, msk_mm = self._get_shard_mmaps(int(row["shard_idx"]))
        ridx = int(row["row_idx"])
        src_u16 = torch.from_numpy(src_mm[ridx].copy())
        tar_u16 = torch.from_numpy(tar_mm[ridx].copy())
        msk_u8 = torch.from_numpy(msk_mm[ridx].copy())
        return {
            "uid": row["uid"],
            "source_latent": src_u16.view(torch.bfloat16).float(),
            "target_latent": tar_u16.view(torch.bfloat16).float(),
            "valid": msk_u8.float() / 255.0,
            "edit_instruction": row["edit_instruction"],
            "original_prompt": row["original_prompt"],
            "target_caption": row["target_caption"],
            "short_target_prompt": row["short_target_prompt"],
            "semantic_task": row["semantic_task"],
        }
