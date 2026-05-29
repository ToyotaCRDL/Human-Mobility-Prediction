from __future__ import annotations

import argparse
import glob
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataloader import CitySplitDataset, get_candidate_nrst_cache_path
from model_predict import PredictModel
from utility import (
    build_candidates_from_history,
    build_poi_neighbor_table_grid,
    build_poihistid_features_init,
    build_targets_from_groups,
    hard_negative_softmax_rank_loss,
    init_csv_test,
    init_detail_csv_test,
    merge_candidates,
    output_csv_test,
    output_detail_csv_test,
)


def load_config_strict(path: str) -> dict:
    import yaml

    config_path = Path(path).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"config not found: {path}")

    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    for section in ["paths", "data", "model", "train"]:
        if section not in cfg:
            raise KeyError(f"[config] missing section: {section}")

    for key in ["traj_root", "poi_dir", "work_dir", "model_work_dir", "cache_dir"]:
        if key not in cfg["paths"]:
            raise KeyError(f"[config] missing key: paths.{key}")

    for key in ["cities", "T", "split_train", "split_test"]:
        if key not in cfg["data"]:
            raise KeyError(f"[config] missing key: data.{key}")

    for key in ["d_model", "nhead", "nlayers", "dropout"]:
        if key not in cfg["model"]:
            raise KeyError(f"[config] missing key: model.{key}")

    for key in ["device", "seed", "batch_size"]:
        if key not in cfg["train"]:
            raise KeyError(f"[config] missing key: train.{key}")

    cfg["paths"]["model_predict"] = cfg["paths"].get("model_predict", "")
    cfg["model"]["d_time_proj"] = cfg["model"].get("d_time_proj", 64)

    config_dir = config_path.parent
    for key in ["traj_root", "poi_dir", "work_dir", "model_work_dir", "cache_dir"]:
        raw = Path(cfg["paths"][key])
        if raw.is_absolute():
            cfg["paths"][key] = str(raw.resolve())
        else:
            cfg["paths"][key] = str((config_dir / raw).resolve())

    model_predict = str(cfg["paths"].get("model_predict", ""))
    if model_predict != "":
        raw_model_predict = Path(model_predict)
        if raw_model_predict.is_absolute():
            cfg["paths"]["model_predict"] = str(raw_model_predict.resolve())

    return cfg


def validate_supported_route(model_cfg: dict) -> None:
    for name in ["use_llm", "use_revisit_only"]:
        if int(model_cfg.get(name, 0)) != 0:
            raise ValueError(f"unsupported config route in MOXEL_organize: model.{name} must be 0")
    if int(model_cfg.get("use_neighbor", 0)) != 0:
        raise ValueError("test_zeroshot.py expects model.use_neighbor=0 in config_zeroshot.yaml")


def resolve_work_dir(base_work_dir: str, batch_dir: str, config_path: str) -> str:
    if batch_dir == "":
        return base_work_dir
    return str((Path(batch_dir) / Path(config_path).stem).resolve())


def resolve_test_filter_flag(data_cfg: dict) -> bool:
    use_test_sthgcn_filter = int(data_cfg.get("use_test_sthgcn_filter", 1))
    if use_test_sthgcn_filter not in (0, 1):
        raise ValueError("data.use_test_sthgcn_filter must be 0 or 1")
    return use_test_sthgcn_filter == 1


def infer_coord_slice(poi_feat_opt, poi_feat_dim) -> Tuple[Optional[int], Optional[int]]:
    feat_names = list(poi_feat_opt)
    feat_dims = [int(d) for d in poi_feat_dim]

    offset = 0
    for i, (name, dim) in enumerate(zip(feat_names, feat_dims)):
        lname = str(name).lower()
        if lname in {"pos_enu", "pos_xy", "xy", "coord", "coords"} and dim >= 2:
            return offset, offset + 2
        if lname == "east" and dim == 1:
            next_is_north = (
                i + 1 < len(feat_names)
                and str(feat_names[i + 1]).lower() == "north"
                and int(feat_dims[i + 1]) == 1
            )
            if next_is_north:
                return offset, offset + 2
        offset += dim

    return None, None


def build_revisit_label(
    seq_pid_local: torch.Tensor,
    seq_mask_past: torch.Tensor,
    seq_mask_cur: torch.Tensor,
    poi_gt: torch.Tensor,
) -> torch.Tensor:
    seq_mask_all = seq_mask_past.bool() | seq_mask_cur.bool()
    revisit = ((seq_pid_local == poi_gt.unsqueeze(1)) & seq_mask_all).any(dim=1)
    return revisit.float()


def checkpoint_epoch(path: Path) -> int:
    try:
        return int(path.stem.rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return -1


def find_latest_checkpoint(models_dir: Path, pattern: str) -> Optional[Path]:
    matches = list(models_dir.glob(pattern))
    if len(matches) == 0:
        return None
    return max(matches, key=lambda path: (checkpoint_epoch(path), path.name))



def resolve_global_checkpoint_path(model_work_dir: str, config_model_name: str) -> Path:
    work_dir = Path(model_work_dir)
    candidate_dirs = [work_dir / "models", work_dir / "model", work_dir]

    config_model_path = Path(config_model_name) if config_model_name else None
    if config_model_path is not None and config_model_path.is_absolute():
        if config_model_path.exists():
            return config_model_path.resolve()

    for ckpt_dir in candidate_dirs:
        if config_model_name:
            configured_path = ckpt_dir / config_model_name
            if configured_path.exists():
                return configured_path.resolve()

    matches: List[Path] = []
    for ckpt_dir in candidate_dirs:
        matches.extend(Path(p) for p in glob.glob(str(ckpt_dir / "model_predict_top1_*.pt")))

    if matches:
        matches = sorted(set(matches), key=lambda path: (checkpoint_epoch(path), path.name))
        return matches[-1]

    searched = [str(p) for p in candidate_dirs]
    raise FileNotFoundError(
        f"global checkpoint not found under any of: {searched} "
        f"(configured model_predict={config_model_name!r})"
    )


def load_candidate_nrst_cache(
    cache_root: str,
    city: str,
    split: str,
    expected_batch: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    cache_path = get_candidate_nrst_cache_path(cache_root, city, split)
    if not cache_path.exists():
        raise FileNotFoundError(f"candidate_nrst cache not found: {cache_path}. Run build_cache.py first.")

    obj = torch.load(cache_path, map_location="cpu")
    if not isinstance(obj, dict) or "meta" not in obj or not isinstance(obj["meta"], dict):
        raise RuntimeError(
            f"candidate_nrst cache has unsupported format for {cache_path}. "
            "Run build_cache.py to regenerate this cache."
        )

    meta = obj["meta"]
    mismatches = []
    for key, expected_value in {
        "city": city,
        "split": split,
        "B": int(expected_batch),
    }.items():
        actual_value = meta.get(key, "<missing>")
        if actual_value != expected_value:
            mismatches.append(f"{key}: expected {expected_value}, found {actual_value}")

    if "candidate_ids" not in obj or "candidate_mask" not in obj:
        mismatches.append("payload: missing candidate_ids/candidate_mask")
    else:
        candidate_ids = obj["candidate_ids"]
        candidate_mask = obj["candidate_mask"]
        if candidate_ids.ndim != 2:
            mismatches.append(f"candidate_ids.ndim: expected 2, found {candidate_ids.ndim}")
        if tuple(candidate_mask.shape) != tuple(candidate_ids.shape):
            mismatches.append(
                f"candidate_mask.shape: expected {tuple(candidate_ids.shape)}, found {tuple(candidate_mask.shape)}"
            )
        if int(candidate_ids.shape[0]) != int(expected_batch):
            mismatches.append(
                f"candidate_ids.shape[0]: expected {expected_batch}, found {int(candidate_ids.shape[0])}"
            )

    if mismatches:
        detail = "; ".join(mismatches)
        raise RuntimeError(
            f"candidate_nrst cache mismatch for {cache_path}: {detail}. "
            "Run build_cache.py to regenerate this cache."
        )

    return obj["candidate_ids"].long(), obj["candidate_mask"].bool()


def build_candidates_from_recent_nearest(
    seq_pid_local: List[torch.Tensor],
    seq_mask: List[torch.Tensor],
    candidate_ids_nrst_base: torch.Tensor,
    candidate_mask_nrst_base: torch.Tensor,
    poi_pos_city: torch.Tensor,
    r: float = 2000.0,
    max_candidates: int = 600,
    num_recent: int = 3,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    candidate_nrst_test_<city>.pt を最新 anchor の近傍候補として再利用しつつ、
    2個目以降の recent anchor だけ近傍表から補強する。
    """
    if r <= 0:
        raise ValueError(f"r must be positive, got {r}")
    if max_candidates <= 0:
        raise ValueError(f"max_candidates must be positive, got {max_candidates}")
    if num_recent <= 0:
        raise ValueError(f"num_recent must be positive, got {num_recent}")

    bsz = len(seq_pid_local)
    if candidate_ids_nrst_base.shape != candidate_mask_nrst_base.shape:
        raise ValueError("candidate_ids_nrst_base and candidate_mask_nrst_base must have the same shape")
    if candidate_ids_nrst_base.ndim != 2 or candidate_ids_nrst_base.shape[0] != bsz:
        raise ValueError("candidate_nrst base cache must be [B,L] and aligned with the dataset")

    pad_id = -1
    out_ids = torch.full((bsz, max_candidates), pad_id, dtype=torch.long)
    out_mask = torch.zeros((bsz, max_candidates), dtype=torch.bool)

    cell = 100.0
    include_self = True
    extra_anchor_count = max(0, int(num_recent) - 1)
    poi_neigh_ids = None
    poi_neigh_mask = None
    if extra_anchor_count > 0:
        cache = getattr(build_candidates_from_recent_nearest, "_cache", None)
        if cache is None:
            cache = {}
            setattr(build_candidates_from_recent_nearest, "_cache", cache)

        poi_cpu = poi_pos_city.detach().cpu()
        storage_id = poi_cpu.untyped_storage().data_ptr()
        key = (storage_id, tuple(poi_cpu.shape), float(r), float(cell), int(max_candidates), bool(include_self))
        if key in cache:
            poi_neigh_ids, poi_neigh_mask = cache[key]
        else:
            poi_neigh_ids, poi_neigh_mask = build_poi_neighbor_table_grid(
                poi_cpu,
                r=r,
                cell=cell,
                max_nearest=max_candidates,
                include_self=include_self,
            )
            cache[key] = (poi_neigh_ids, poi_neigh_mask)
        v_size = int(poi_cpu.shape[0])
    else:
        v_size = int(poi_pos_city.shape[0])

    for b in range(bsz):
        pid_seq = seq_pid_local[b].detach().cpu().long()
        mask_seq = seq_mask[b].detach().cpu().bool()
        valid_pids = pid_seq[mask_seq]

        if valid_pids.numel() == 0:
            out_ids[b, 0] = 0
            out_mask[b, 0] = True
            continue

        seen = set()
        fill = 0

        base_ids = candidate_ids_nrst_base[b].detach().cpu().long()
        base_mask = candidate_mask_nrst_base[b].detach().cpu().bool()
        for cand in base_ids[base_mask].tolist():
            cand = int(cand)
            if cand <= 0 or cand in seen:
                continue
            out_ids[b, fill] = cand
            out_mask[b, fill] = True
            seen.add(cand)
            fill += 1
            if fill >= max_candidates:
                break

        if fill < max_candidates and extra_anchor_count > 0:
            anchor_pids = valid_pids[-min(num_recent, valid_pids.numel()) :].flip(0).tolist()[1:]
            for anchor_pid in anchor_pids:
                anchor_pid = int(anchor_pid)
                if anchor_pid < 0 or anchor_pid >= v_size:
                    continue
                neigh_ids = poi_neigh_ids[anchor_pid]
                neigh_mask = poi_neigh_mask[anchor_pid]
                for cand in neigh_ids[neigh_mask].tolist():
                    cand = int(cand)
                    if cand <= 0 or cand in seen:
                        continue
                    out_ids[b, fill] = cand
                    out_mask[b, fill] = True
                    seen.add(cand)
                    fill += 1
                    if fill >= max_candidates:
                        break
                if fill >= max_candidates:
                    break

        if fill == 0:
            out_ids[b, 0] = 0
            out_mask[b, 0] = True

    return out_ids, out_mask


def get_poi_coord(dataset: CitySplitDataset) -> torch.Tensor:
    if dataset.coord_slice is not None:
        coord_start, coord_end = dataset.coord_slice
        return dataset.poi_table_tensor[:, coord_start:coord_end]
    return dataset.poi_table_tensor[:, 1:3]


def apply_zeroshot_candidates(
    dataset: CitySplitDataset,
    cache_root: str,
    zeroshot_cfg: dict,
    disable_neighbor_signal: bool = False,
) -> None:
    candidate_ids_hist, candidate_mask_hist = build_candidates_from_history(
        dataset.seq_pid_local,
        dataset.seq_mask_cur,
        dataset.seq_mask_past,
        max_candidates=dataset.T,
    )

    candidate_ids_nrst_base, candidate_mask_nrst_base = load_candidate_nrst_cache(
        cache_root=cache_root,
        city=dataset.city,
        split=dataset.split,
        expected_batch=len(dataset.poi_gt),
    )

    seq_mask_all = [mask_past.bool() | mask_cur.bool() for mask_past, mask_cur in zip(dataset.seq_mask_past, dataset.seq_mask_cur)]
    candidate_ids_recent, candidate_mask_recent = build_candidates_from_recent_nearest(
        seq_pid_local=dataset.seq_pid_local,
        seq_mask=seq_mask_all,
        candidate_ids_nrst_base=candidate_ids_nrst_base,
        candidate_mask_nrst_base=candidate_mask_nrst_base,
        poi_pos_city=get_poi_coord(dataset),
        r=float(zeroshot_cfg.get("recent_r", 2000.0)),
        max_candidates=int(zeroshot_cfg.get("max_recent_candidates", 600)),
        num_recent=int(zeroshot_cfg.get("num_recent", 3)),
    )

    candidate_ids, candidate_mask, groups = merge_candidates(
        candidate_ids_hist,
        candidate_mask_hist,
        candidate_ids_recent,
        candidate_mask_recent,
    )
    target_idx = build_targets_from_groups(dataset.poi_gt, groups)

    (
        feat_poihistid_user_past,
        feat_poihistid_user_cur,
        feat_poihistid_candidate_past,
        feat_poihistid_candidate_cur,
    ) = build_poihistid_features_init(
        dataset.seq_pid_local,
        dataset.seq_mask_past,
        dataset.seq_mask_cur,
        candidate_ids,
        candidate_mask,
    )

    dataset.candidate_ids = candidate_ids.long()
    dataset.candidate_mask = candidate_mask.bool()
    dataset.target_idx = target_idx.long()
    dataset.feat_poihistid_user_past = feat_poihistid_user_past.long()
    dataset.feat_poihistid_user_cur = feat_poihistid_user_cur.long()
    dataset.feat_poihistid_candidate_past = feat_poihistid_candidate_past.long()
    dataset.feat_poihistid_candidate_cur = feat_poihistid_candidate_cur.long()
    dataset.feat_cnt_candidate = torch.zeros(
        (candidate_ids.shape[0], candidate_ids.shape[1], 3),
        dtype=torch.float32,
    )

    if disable_neighbor_signal:
        if isinstance(dataset.feat_cnt_user_past, list):
            dataset.feat_cnt_user_past = [
                torch.zeros_like(feat, dtype=torch.float32) for feat in dataset.feat_cnt_user_past
            ]
        else:
            dataset.feat_cnt_user_past = torch.zeros_like(dataset.feat_cnt_user_past, dtype=torch.float32)

        if isinstance(dataset.feat_cnt_user_cur, list):
            dataset.feat_cnt_user_cur = [
                torch.zeros_like(feat, dtype=torch.float32) for feat in dataset.feat_cnt_user_cur
            ]
        else:
            dataset.feat_cnt_user_cur = torch.zeros_like(dataset.feat_cnt_user_cur, dtype=torch.float32)

        dataset.feat_cnt_candidate = torch.zeros_like(dataset.feat_cnt_candidate, dtype=torch.float32)


def make_zeroshot_dataset(
    traj_root: str,
    poi_dir: str,
    cache_root: str,
    city: str,
    split_test: str,
    split_train: str,
    T: int,
    poi_feat_opt: List[str],
    zeroshot_cfg: dict,
    should_filter_sthgcn: bool,
    disable_neighbor_signal: bool,
) -> CitySplitDataset:
    dataset = CitySplitDataset(
        root=traj_root,
        poi_dir=poi_dir,
        city=city,
        split=split_test,
        T=T,
        hist_split=split_train,
        filter_opt_revisit="all",
        filter_opt_benchtype="default",
        poi_feat_opt=poi_feat_opt,
        cache_root=cache_root,
        neigh_max_neigh=2000,
        load_cache=True,
    )

    apply_zeroshot_candidates(
        dataset,
        cache_root=cache_root,
        zeroshot_cfg=zeroshot_cfg,
        disable_neighbor_signal=disable_neighbor_signal,
    )

    if should_filter_sthgcn:
        dataset.filter_opt_benchtype = "sthgcn"
        dataset._filter_by_sthgcn_benchtype()

    return dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config_zeroshot.yaml")
    ap.add_argument("--batch", type=str, default="")
    args = ap.parse_args()

    cfg = load_config_strict(args.config)
    paths = cfg["paths"]
    data = cfg["data"]
    train = cfg["train"]
    model_cfg = cfg["model"]
    zeroshot_cfg = cfg.get("zeroshot", {})
    validate_supported_route(model_cfg)

    traj_root = paths["traj_root"]
    poi_dir = paths["poi_dir"]
    work_dir = resolve_work_dir(paths["work_dir"], args.batch, args.config)
    model_work_dir = paths["model_work_dir"]
    cache_dir = paths["cache_dir"]

    cities = list(data["cities"])
    T = int(data["T"])
    split_train = data["split_train"]
    split_test = data["split_test"]
    should_filter_sthgcn = resolve_test_filter_flag(data)

    device_name = str(train["device"])
    seed = int(train["seed"])
    batch_size = int(train["batch_size"])
    num_workers = int(train.get("num_workers", 0))

    flag_poihistid = int(model_cfg.get("use_poi_hist_id", 1))
    flag_neighbor = int(model_cfg.get("use_neighbor", 0))
    flag_timepred = int(model_cfg.get("use_timepred", 1))
    flag_catpred = int(model_cfg.get("use_catpred", 1))
    flag_revisit_aux = int(model_cfg.get("use_revisit_aux", 0))
    disable_neighbor_signal = True
    flag_relative_pos_from_last_poi = int(model_cfg.get("use_relative_pos_from_last_poi", 0))
    revisit_loss_weight = float(model_cfg.get("revisit_loss_weight", 0.1))

    torch.manual_seed(seed)

    print("=== Paths ===")
    print(f"traj_root: {traj_root}")
    print(f"poi_dir  : {poi_dir}")
    print(f"work_dir : {work_dir}")
    print(f"model_dir: {model_work_dir}")
    print(f"cache_dir: {cache_dir}")
    print(f"cities   : {cities}")
    print("============")

    Path(work_dir).mkdir(parents=True, exist_ok=True)
    Path(cache_dir).mkdir(parents=True, exist_ok=True)

    csv_path = Path(work_dir) / "test_metrics_predict.csv"
    init_csv_test(csv_path, cities)
    csv_path_detail = Path(work_dir) / "test_predictions_detail.csv"
    init_detail_csv_test(csv_path_detail)

    device = torch.device(device_name if (device_name == "cpu" or torch.cuda.is_available()) else "cpu")
    poi_feat_opt = model_cfg.get(
        "poi_feat_opt",
        ["cat_id", "east", "north", "cat_area_poi_r300", "cat_area_poi_r1000", "time_hist"],
    )

    ckpt_path = resolve_global_checkpoint_path(model_work_dir, str(paths.get("model_predict", "")))
    print(f"loading checkpoint: {ckpt_path}")
    state = torch.load(str(ckpt_path), map_location=device)
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]

    datasets: Dict[str, CitySplitDataset] = {}
    for city in cities:
        datasets[city] = make_zeroshot_dataset(
            traj_root=traj_root,
            poi_dir=poi_dir,
            cache_root=cache_dir,
            city=city,
            split_test=split_test,
            split_train=split_train,
            T=T,
            poi_feat_opt=poi_feat_opt,
            zeroshot_cfg=zeroshot_cfg,
            should_filter_sthgcn=should_filter_sthgcn,
            disable_neighbor_signal=True,
        )

    loaders_test: Dict[str, DataLoader] = {
        city: DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )
        for city, dataset in datasets.items()
    }

    poi_feat_dim = list(datasets.values())[0].poi_feat_class
    coord_start, coord_end = infer_coord_slice(poi_feat_opt, poi_feat_dim)
    if flag_relative_pos_from_last_poi and (coord_start is None or coord_end is None):
        raise ValueError(
            f"use_relative_pos_from_last_poi=1 but coordinate feature was not found in "
            f"poi_feat_opt={poi_feat_opt} with poi_feat_dim={list(map(int, poi_feat_dim))}"
        )

    id_sizes = []
    for feat in poi_feat_opt:
        if feat == "cat_id":
            id_sizes.append(160)
        if feat == "poi_gid":
            id_sizes.append(500000)

    model = PredictModel(
        d_time=48 + 7 + 12,
        d_time_proj=int(model_cfg.get("d_time_proj", 64)),
        poi_feat_dim=poi_feat_dim,
        ID_sizes=id_sizes,
        d_user_poi=T,
        d_model=int(model_cfg["d_model"]),
        nhead=int(model_cfg["nhead"]),
        nlayers=int(model_cfg["nlayers"]),
        dropout=float(model_cfg["dropout"]),
        flag_poihistid=flag_poihistid,
        flag_neighbor=flag_neighbor,
        flag_timepred=flag_timepred,
        flag_catpred=flag_catpred,
        flag_revisit_aux=flag_revisit_aux,
        flag_relative_pos_from_last_poi=flag_relative_pos_from_last_poi,
        coord_start=coord_start,
        coord_end=coord_end,
    ).to(device)

    model.load_state_dict(state, strict=True)
    model.eval()

    city_correct_top1 = {city: 0 for city in cities}
    city_correct_top5 = {city: 0 for city in cities}
    city_val_count = {city: 0 for city in cities}

    correct_top1 = 0
    correct_top5 = 0
    n_val = 0

    with torch.no_grad():
        for city, loader in loaders_test.items():
            poi_feat_city = loader.dataset.poi_table_tensor.to(device)

            for batch in loader:
                seq_time_oh = batch["seq_time_oh"].to(device)
                seq_pid_local = batch["seq_pid_local"].to(device)
                seq_mask_past = batch["seq_mask_past"].to(device)
                seq_mask_cur = batch["seq_mask_cur"].to(device)
                poi_gt = batch["poi_gt"].to(device)
                time_slot_gt = batch["time_slot_gt"][:, :48].to(device)
                cat_gt = batch["cat_gt"].to(device)
                candidate_ids = batch["candidate_ids"].to(device)
                candidate_mask = batch["candidate_mask"].to(device)
                feat_poihistid_user_past = batch["feat_poihistid_user_past"].to(device)
                feat_poihistid_user_cur = batch["feat_poihistid_user_cur"].to(device)
                feat_neighbor_user_past = batch["feat_neighbor_user_past"].to(device)
                feat_neighbor_user_cur = batch["feat_neighbor_user_cur"].to(device)
                feat_poihistid_cand_past = batch["feat_poihistid_cand_past"].to(device)
                feat_poihistid_cand_cur = batch["feat_poihistid_cand_cur"].to(device)
                feat_neighbor_cand = batch["feat_neighbor_cand"].to(device)
                target_idx = batch["target_idx"].to(device)

                logits, time_slot_pred, cat_slot_pred, revisit_logits = model(
                    seq_time_oh=seq_time_oh,
                    seq_pid_local=seq_pid_local,
                    seq_mask_past=seq_mask_past,
                    seq_mask_cur=seq_mask_cur,
                    poi_feat_city=poi_feat_city,
                    candidate_ids=candidate_ids,
                    candidate_mask=candidate_mask,
                    feat_poihistid_user_past=feat_poihistid_user_past,
                    feat_poihistid_user_cur=feat_poihistid_user_cur,
                    feat_neighbor_user_past=feat_neighbor_user_past,
                    feat_neighbor_user_cur=feat_neighbor_user_cur,
                    feat_poihistid_cand_past=feat_poihistid_cand_past,
                    feat_poihistid_cand_cur=feat_poihistid_cand_cur,
                    feat_neighbor_cand=feat_neighbor_cand,
                )

                valid_target = target_idx != -1
                if valid_target.any():
                    top_k = max(0, min(20, logits.shape[1] - 1))
                    loss = hard_negative_softmax_rank_loss(
                        logits=logits[valid_target],
                        target_idx=target_idx[valid_target],
                        candidate_mask=candidate_mask[valid_target],
                        top_k=top_k,
                        margin=0.0,
                        temperature=1.0,
                    )
                else:
                    loss = torch.zeros((), device=device)

                if flag_revisit_aux and valid_target.any():
                    revisit_label = build_revisit_label(
                        seq_pid_local=seq_pid_local,
                        seq_mask_past=seq_mask_past,
                        seq_mask_cur=seq_mask_cur,
                        poi_gt=poi_gt,
                    )
                    if revisit_logits is None:
                        raise RuntimeError("flag_revisit_aux=1 but model returned revisit_logits=None")
                    loss_revisit = F.binary_cross_entropy_with_logits(
                        revisit_logits[valid_target].float(),
                        revisit_label[valid_target].float(),
                    )
                    loss = loss + revisit_loss_weight * loss_revisit

                if flag_timepred == 1 and valid_target.any():
                    if time_slot_pred is None:
                        raise RuntimeError("flag_timepred=1 but model returned time_slot_pred=None")
                    loss_time = F.binary_cross_entropy_with_logits(
                        time_slot_pred[valid_target].float(),
                        time_slot_gt[valid_target].float(),
                    )
                    loss = loss + 0.1 * loss_time

                if flag_catpred == 1 and valid_target.any():
                    if cat_slot_pred is None:
                        raise RuntimeError("flag_catpred=1 but model returned cat_slot_pred=None")
                    cat_labels = F.one_hot(cat_gt[valid_target], num_classes=160)
                    cat_log_probs = F.log_softmax(cat_slot_pred[valid_target], dim=-1)
                    loss_cat = -(cat_labels * cat_log_probs).sum(dim=1).mean()
                    loss = loss + 0.1 * loss_cat

                del loss

                top1_pred = logits.argmax(dim=1)
                correct_top1_batch = (top1_pred == target_idx) & valid_target
                correct_top1 += int(correct_top1_batch.sum().item())

                k = min(5, logits.shape[1])
                match_top5 = torch.zeros_like(valid_target, dtype=torch.bool)
                if k >= 1:
                    topk_indices = logits.topk(k, dim=1).indices
                    match_top5 = valid_target & (topk_indices == target_idx.unsqueeze(1)).any(dim=1)
                correct_top5 += int(match_top5.sum().item())

                batch_size_cur = seq_time_oh.size(0)
                city_correct_top1[city] += int(correct_top1_batch.sum().item())
                city_correct_top5[city] += int(match_top5.sum().item())
                city_val_count[city] += batch_size_cur
                n_val += batch_size_cur

                output_detail_csv_test(
                    csv_path=csv_path_detail,
                    city=city,
                    B=batch_size_cur,
                    candidate_ids=candidate_ids,
                    target_idx=target_idx,
                    logits=logits,
                    seq_pid_local=seq_pid_local,
                    poi_gt=poi_gt,
                    seq_mask_past=seq_mask_past,
                    seq_mask_cur=seq_mask_cur,
                    user_id=batch["user_id"],
                    traj_id_org=batch["traj_id_org"],
                )

    val_top1 = correct_top1 / max(1, n_val)
    val_top5 = correct_top5 / max(1, n_val)
    city_top1 = {city: city_correct_top1[city] / max(1, city_val_count[city]) for city in cities}
    city_top5 = {city: city_correct_top5[city] / max(1, city_val_count[city]) for city in cities}

    output_csv_test(
        csv_path=csv_path,
        val_top1=val_top1,
        val_top5=val_top5,
        city_top1=city_top1,
        city_top5=city_top5,
    )


if __name__ == "__main__":
    main()
