from __future__ import annotations

import copy
import json
import os
import pickle
from itertools import groupby
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from utility import (
    build_candidates_from_history,
    build_candidates_from_nearest,
    build_candidates_from_neighbors,
    build_poihistid_features_init,
    build_targets_from_groups,
    gather_cnt_for_input_pid,
    get_poi_connection_batch,
    get_poi_connection_city,
    merge_candidates,
    normalize_neighbor_feature_list,
)

# Runtime caches use fixed widths because the model only consumes the leading candidate slices.
N_SLOT = 48
N_DOW = 7
N_MON = 12
TIME_VEC_DIM = N_SLOT + N_DOW + N_MON
CACHED_NEIGH_CANDIDATES = 300
CACHED_NRST_CANDIDATES = 300


def get_poi_connection_cache_path(cache_root: str, city: str) -> Path:
    return Path(cache_root) / f"poi_connection_{city}.pt"


def get_neigh_cache_path(
    cache_root: str,
    city: str,
    split: str,
    T: Optional[int] = None,
    max_neigh: Optional[int] = None,
) -> Path:
    return Path(cache_root) / f"neigh_{split}_{city}.pt"


def get_candidate_neigh_cache_path(cache_root: str, city: str, split: str) -> Path:
    return Path(cache_root) / f"candidate_neigh_{split}_{city}.pt"


def get_candidate_nrst_cache_path(cache_root: str, city: str, split: str) -> Path:
    return Path(cache_root) / f"candidate_nrst_{split}_{city}.pt"


def get_feat_poihist_cache_path(
    cache_root: str,
    city: str,
    split: str,
    expected_batch: Optional[int] = None,
    candidate_len: Optional[int] = None,
) -> Path:
    return Path(cache_root) / f"feat_poihist_{split}_{city}.pt"


# Validate every runtime cache through metadata before reusing it.
def _load_cache_container(cache_path: Path, cache_name: str) -> dict:
    obj = torch.load(cache_path, map_location="cpu")
    if not isinstance(obj, dict) or "meta" not in obj or not isinstance(obj["meta"], dict):
        raise RuntimeError(
            f"{cache_name} cache has unsupported format for {cache_path}. "
            "Run build_cache.py to regenerate this cache."
        )
    return obj


def _collect_meta_mismatches(meta: dict, expected: dict) -> List[str]:
    mismatches: List[str] = []
    for key, expected_value in expected.items():
        actual_value = meta.get(key, "<missing>")
        if actual_value != expected_value:
            mismatches.append(f"{key}: expected {expected_value}, found {actual_value}")
    return mismatches


def _raise_cache_mismatch(cache_name: str, cache_path: Path, mismatches: List[str]) -> None:
    detail = "; ".join(mismatches)
    raise RuntimeError(
        f"{cache_name} cache mismatch for {cache_path}: {detail}. "
        "Run build_cache.py to regenerate this cache."
    )


def get_testidx_sthgcn(dir: str, city: str) -> List[str]:
    file_path = os.path.join(dir, city, "test_sample.csv")
    if not os.path.exists(file_path):
        print(f"Error: File not found at {file_path}")
        return []

    try:
        df = pd.read_csv(file_path)
    except Exception as exc:
        print(f"Error reading CSV file {file_path}: {exc}")
        return []

    if "trajectory_id" in df.columns:
        return df["trajectory_id"].dropna().astype(str).tolist()

    print(f"Error: 'trajectory_id' column not found in {file_path}")
    if df.shape[1] > 0:
        last_col_name = df.columns[-1]
        print(f"Warning: Using last column '{last_col_name}' instead.")
        return df[last_col_name].dropna().astype(str).tolist()
    return []


def _load_cat_vocab(poi_dir: str) -> Tuple[Dict[str, int], List[str]]:
    vocab_path = Path(poi_dir) / "cat_vocab.json"
    if not vocab_path.exists():
        raise FileNotFoundError(f"{vocab_path} not found")

    with vocab_path.open("r", encoding="utf-8") as f:
        obj = json.load(f)

    if isinstance(obj, list) and all(isinstance(x, str) for x in obj):
        name2id = {name: i for i, name in enumerate(obj)}
        return name2id, list(obj)

    if isinstance(obj, dict) and all(isinstance(k, str) for k in obj) and all(isinstance(v, int) for v in obj.values()):
        name2id = dict(obj)
        if not name2id:
            raise RuntimeError(f"{vocab_path} contains empty dict")
        max_id = max(name2id.values())
        if max_id < 0:
            raise RuntimeError(f"{vocab_path} has negative ids")

        id2name = [f"__PAD_{i}__" for i in range(max_id + 1)]
        for name, cid in name2id.items():
            if cid < 0:
                raise RuntimeError(f"{vocab_path} has negative id for {name}")
            if cid >= len(id2name):
                need = cid + 1 - len(id2name)
                id2name.extend([f"__PAD_{len(id2name) + j}__" for j in range(need)])
            id2name[cid] = name
        return name2id, id2name

    raise RuntimeError(
        f"{vocab_path} must be either a list[str] (row index == cat id) or a dict[str,int] (name->id)"
    )


class _NumpyCompatUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("numpy._core"):
            module = module.replace("numpy._core", "numpy.core", 1)
        return super().find_class(module, name)


def _read_pickle_compat(path: Path):
    with path.open("rb") as f:
        return _NumpyCompatUnpickler(f).load()


def load_poi_feature(poi_dir, city, poi_feat_opt):
    meta_path = Path(poi_dir) / f"{city}_poi_feat_df.pkl"
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path} not found")

    df = _read_pickle_compat(meta_path)
    poi_feat_class = []

    for idx, feat in enumerate(poi_feat_opt):
        values = df[feat].to_numpy()
        if isinstance(values, np.ndarray):
            values = np.array(values.tolist())
        if values.ndim == 1:
            values = values.reshape(-1, 1)

        poi_feat_class.append(values.shape[1])
        if idx == 0:
            poi_feat = values
        else:
            poi_feat = np.concatenate([poi_feat, values], axis=1)

    if not isinstance(poi_feat, np.ndarray) or poi_feat.ndim != 2:
        raise RuntimeError("expected 2-D numpy array")
    if poi_feat.shape[0] != len(df):
        raise RuntimeError("V mismatch: {poi_feat.shape[0]} != {V_city} (meta rows)")

    return poi_feat.astype(np.float32), np.array(poi_feat_class).astype(np.int16)


def _load_city_vocab_from_meta(poi_dir: str, city: str) -> Tuple[Dict[int, int], np.ndarray]:
    name2id, _ = _load_cat_vocab(poi_dir)

    meta_path = Path(poi_dir) / f"{city}_poi_feat_df.pkl"
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path} not found")

    df = _read_pickle_compat(meta_path)
    gids = df["poi_gid"].astype(np.int32).to_list()
    cat_names = df["cat_name"].astype(str).to_list()

    gid2local = {gid: i for i, gid in enumerate(gids)}
    try:
        cat_local = np.asarray([name2id[name] for name in cat_names], dtype=np.int64)
    except KeyError as exc:
        raise RuntimeError(f"{meta_path}: unknown category name not found in cat_vocab.json -> {exc}") from exc

    return gid2local, cat_local


def _strict_parse_line(line: str) -> Tuple[str, str, List[Tuple[int, int, int, int]]]:
    tok = line.strip().split()
    if len(tok) != 3:
        raise RuntimeError(f"malformed line (expect 3 columns): [{line.strip()}]")

    traj_id, uid, seq_str = tok
    seq: List[Tuple[int, int, int, int]] = []
    for item in seq_str.split(";"):
        parts = item.split(",")
        if len(parts) != 4:
            raise RuntimeError(f"token must have 4 fields [pid,dow,mon,slot]: got [{item}]")

        pid = int(parts[0])
        dow = int(parts[1])
        mon_raw = int(parts[2])
        slot = int(parts[3])

        if not (0 <= dow < N_DOW):
            raise RuntimeError(f"dow out of range [0,{N_DOW - 1}] in token [{item}]")
        if 1 <= mon_raw <= 12:
            mon = mon_raw - 1
        elif 0 <= mon_raw < N_MON:
            mon = mon_raw
        else:
            raise RuntimeError(f"mon out of range [0,11] (or 1..12) in token [{item}]")
        if not (0 <= slot < N_SLOT):
            raise RuntimeError(f"slot out of range [0,{N_SLOT - 1}] in token [{item}]")

        seq.append((pid, dow, mon, slot))

    return traj_id, uid, seq


def _one_hot_time(dow: int, mon: int, slot: int) -> np.ndarray:
    vec = np.zeros(TIME_VEC_DIM, dtype=np.float32)
    vec[slot] = 1.0
    vec[N_SLOT + dow] = 1.0
    vec[N_SLOT + N_DOW + mon] = 1.0
    return vec


# Materialize one split at a time, with an optional prepended history split for evaluation.
class CitySplitDataset(Dataset):
    def __init__(
        self,
        root: str,
        poi_dir: str,
        city: str,
        split: str,
        T: int,
        hist_split: str = "",
        filter_opt_revisit: str = "all",
        filter_opt_benchtype: str = "default",
        poi_feat_opt: Optional[List[str]] = None,
        cache_root: Optional[str] = None,
        neigh_max_neigh: int = 500,
        neigh_chunk_size: int = 256,
        neigh_force_rebuild: bool = False,
        neigh_pad_id: int = -1,
        load_cache: bool = True,
    ):
        self.root = str(Path(root))
        self.poi_dir = str(Path(poi_dir))
        self.city = city
        self.split = split
        self.hist_split = hist_split
        self.T = int(T)
        self.filter_opt_revisit = filter_opt_revisit
        self.filter_opt_benchtype = filter_opt_benchtype
        self.poi_feat_opt = list(poi_feat_opt or ["cat_id", "east", "north", "time_hist"])

        gid2local, cat_local = _load_city_vocab_from_meta(self.poi_dir, self.city)
        poi_feat, poi_feat_class = load_poi_feature(self.poi_dir, city, self.poi_feat_opt)

        self.poi_feat_class = poi_feat_class
        self.d_poi_feat = poi_feat.shape[1]
        self.gid2local = gid2local
        self.cat_local = cat_local
        self.poi_table_tensor = torch.from_numpy(poi_feat)
        self.V_city = int(poi_feat.shape[0])
        self.coord_slice = self._infer_coord_slice(self.poi_feat_opt, self.poi_feat_class)

        self.seq_time_oh = []
        self.seq_pid_local = []
        self.seq_mask_past = []
        self.seq_mask_cur = []
        self.poi_gt = []
        self.time_slot_gt = []
        self.cat_gt = []
        self.user_id = []
        self.traj_id_org = []
        self.neigh_cnt = None
        self.neigh_pid = None
        self.candidate_ids = None
        self.candidate_mask = None
        self.target_idx = None
        self.feat_cnt_user_cur = None
        self.feat_cnt_user_past = None
        self.feat_cnt_candidate = None
        self.feat_poihistid_user_past = None
        self.feat_poihistid_user_cur = None
        self.feat_poihistid_candidate_past = None
        self.feat_poihistid_candidate_cur = None
        self.has_label_sthgcn = []
        self.sthgcn_label_ids = set()

        data_path = Path(self.root) / split / f"{city}_{split}.txt"
        if split == "test":
            self.sthgcn_label_ids = set(get_testidx_sthgcn(dir=self.root + "/test/test_labels_sthgcn", city=self.city))
        target_samples = self.load_data(path=data_path)

        # Prepend the configured history split before the target split for validation and test samples.
        if hist_split != "":
            hist_samples = self.load_data(path=Path(self.root) / hist_split / f"{city}_{hist_split}.txt")
            for uid in list(target_samples.keys()):
                if uid in hist_samples:
                    key_index = self.get_key_idx(target_samples[uid]["traj_id"])
                    target_samples[uid]["seq_time_oh"] = hist_samples[uid]["seq_time_oh"] + target_samples[uid]["seq_time_oh"]
                    target_samples[uid]["seq_cat"] = hist_samples[uid]["seq_cat"] + target_samples[uid]["seq_cat"]
                    target_samples[uid]["seq_pid_local"] = hist_samples[uid]["seq_pid_local"] + target_samples[uid]["seq_pid_local"]
                    target_samples[uid]["traj_id"] = (np.array(hist_samples[uid]["traj_id"]) + 1000).tolist() + target_samples[uid]["traj_id"]
                    target_samples[uid]["gt_idx"] = (np.array(key_index) + len(hist_samples[uid]["traj_id"])).tolist()
                    target_samples[uid]["hist_past_idx"] = [[0, len(hist_samples[uid]["traj_id"]) - 1] for _ in range(len(target_samples[uid]["gt_idx"]))]
                    target_samples[uid]["hist_cur_idx"] = [[len(hist_samples[uid]["traj_id"]), target_samples[uid]["gt_idx"][0] - 1]] + [
                        [target_samples[uid]["gt_idx"][i - 1] + 1, target_samples[uid]["gt_idx"][i] - 1]
                        for i in range(1, len(target_samples[uid]["gt_idx"]))
                    ]
                    target_samples[uid]["traj_id_org"] = [str(x) for x in np.array(target_samples[uid]["traj_id_org"])[key_index]]
                else:
                    target_samples[uid]["gt_idx"] = self.get_key_idx(target_samples[uid]["traj_id"])
                    target_samples[uid]["hist_past_idx"] = [[] for _ in range(len(target_samples[uid]["gt_idx"]))]
                    target_samples[uid]["hist_cur_idx"] = [[0, target_samples[uid]["gt_idx"][0] - 1]] + [
                        [target_samples[uid]["gt_idx"][i - 1] + 1, target_samples[uid]["gt_idx"][i] - 1]
                        for i in range(1, len(target_samples[uid]["gt_idx"]))
                    ]

        # Derive both past and current windows from the train split for training samples.
        if split == "train":
            for uid in list(target_samples.keys()):
                target_samples[uid]["gt_idx"] = self.get_key_idx(target_samples[uid]["traj_id"])
                target_samples[uid]["hist_past_idx"] = [[]] + [[0, target_samples[uid]["gt_idx"][i - 1]] for i in range(1, len(target_samples[uid]["gt_idx"]))]
                target_samples[uid]["hist_cur_idx"] = [[0, target_samples[uid]["gt_idx"][0] - 1]] + [
                    [target_samples[uid]["gt_idx"][i - 1] + 1, target_samples[uid]["gt_idx"][i] - 1]
                    for i in range(1, len(target_samples[uid]["gt_idx"]))
                ]

        if len(target_samples) == 0:
            raise RuntimeError(f"no usable rows for city={city}, split={split}")

        self.set_tensor_package(target_samples)

        if self.filter_opt_revisit != "all":
            self._filter_by_history_mode()

        # Return raw sample tensors only when cache loading is intentionally disabled.
        if not load_cache:
            if self.filter_opt_benchtype == "sthgcn":
                self._filter_by_sthgcn_benchtype()
            print(f"data_loader processed...{city}_{split}: number of data = {len(self.poi_gt)}")
            return
        if cache_root is None:
            raise ValueError("cache_root is required when load_cache=True")

        poi_connection_city = self._load_poi_connection_cache(cache_root)
        self.neigh_pid, self.neigh_cnt = self._load_neigh_cache_all(
            cache_root=cache_root,
            max_neigh=neigh_max_neigh,
        )

        # Merge history, graph-neighbor, and nearest-POI proposals into the runtime candidate set.
        candidate_ids_hist, candidate_mask_hist = build_candidates_from_history(
            self.seq_pid_local,
            self.seq_mask_cur,
            self.seq_mask_past,
            max_candidates=T,
        )

        expected_batch = len(self.poi_gt)
        candidate_ids_neigh, candidate_mask_neigh = self._load_candidate_cache(
            cache_path=get_candidate_neigh_cache_path(cache_root, city, split),
            expected_batch=expected_batch,
            expected_width=CACHED_NEIGH_CANDIDATES,
            cache_name="candidate_neigh",
        )
        candidate_ids_nrst, candidate_mask_nrst = self._load_candidate_cache(
            cache_path=get_candidate_nrst_cache_path(cache_root, city, split),
            expected_batch=expected_batch,
            expected_width=CACHED_NRST_CANDIDATES,
            cache_name="candidate_nrst",
        )

        candidate_ids, candidate_mask, _ = merge_candidates(
            candidate_ids_hist,
            candidate_mask_hist,
            candidate_ids_neigh,
            candidate_mask_neigh,
            return_groups=False,
        )
        self.candidate_ids, self.candidate_mask, groups = merge_candidates(
            candidate_ids,
            candidate_mask,
            candidate_ids_nrst,
            candidate_mask_nrst,
        )
        self.target_idx = build_targets_from_groups(self.poi_gt, groups)

        (
            self.feat_cnt_user_cur,
            self.feat_cnt_user_past,
            self.feat_cnt_candidate,
            self.feat_poihistid_user_past,
            self.feat_poihistid_user_cur,
            self.feat_poihistid_candidate_past,
            self.feat_poihistid_candidate_cur,
        ) = self._load_feat_cache(
            cache_path=get_feat_poihist_cache_path(
                cache_root,
                city,
                split,
                expected_batch,
                int(self.candidate_ids.shape[1]),
            ),
            expected_batch=expected_batch,
        )

        self.feat_cnt_user_cur = normalize_neighbor_feature_list(self.feat_cnt_user_cur, self.seq_mask_cur)
        self.feat_cnt_user_past = normalize_neighbor_feature_list(self.feat_cnt_user_past, self.seq_mask_past)
        self.feat_cnt_candidate = normalize_neighbor_feature_list(self.feat_cnt_candidate, self.candidate_mask)

        if self.filter_opt_benchtype == "sthgcn":
            self._filter_by_sthgcn_benchtype()
        print(f"data_loader processed...{city}_{split}: number of data = {len(self.poi_gt)}")

    def _load_poi_connection_cache(self, cache_root: str) -> dict:
        cache_path = get_poi_connection_cache_path(cache_root, self.city)
        if not cache_path.exists():
            raise FileNotFoundError(f"poi connection cache not found: {cache_path}. Run build_cache.py first.")

        obj = _load_cache_container(cache_path, "poi_connection")
        mismatches = _collect_meta_mismatches(
            obj["meta"],
            {
                "city": self.city,
                "split": "train",
                "T": int(self.T),
            },
        )
        if mismatches:
            _raise_cache_mismatch("poi_connection", cache_path, mismatches)
        if "data" not in obj:
            raise RuntimeError(
                f"poi_connection cache is missing data for {cache_path}. "
                "Run build_cache.py to regenerate this cache."
            )
        return obj["data"]

    def _load_neigh_cache_all(
        self,
        cache_root: str,
        max_neigh: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n_data = len(self.poi_gt)
        cache_path = get_neigh_cache_path(cache_root, self.city, self.split, self.T, int(max_neigh))
        if not cache_path.exists():
            raise FileNotFoundError(f"neighbor cache not found: {cache_path}. Run build_cache.py first.")

        obj = _load_cache_container(cache_path, "neighbor")
        print(f"data loaded...{cache_path}")
        mismatches = _collect_meta_mismatches(
            obj["meta"],
            {
                "city": self.city,
                "split": self.split,
                "T": int(self.T),
                "B": int(n_data),
                "M": int(max_neigh),
            },
        )
        if "neigh_pid" not in obj or "neigh_cnt" not in obj:
            mismatches.append("payload: missing neigh_pid/neigh_cnt")
        else:
            neigh_pid = obj["neigh_pid"]
            neigh_cnt = obj["neigh_cnt"]
            expected_pid_shape = (n_data, int(max_neigh))
            expected_cnt_shape = (n_data, int(max_neigh), 3)
            if tuple(neigh_pid.shape) != expected_pid_shape:
                mismatches.append(f"neigh_pid.shape: expected {expected_pid_shape}, found {tuple(neigh_pid.shape)}")
            if tuple(neigh_cnt.shape) != expected_cnt_shape:
                mismatches.append(f"neigh_cnt.shape: expected {expected_cnt_shape}, found {tuple(neigh_cnt.shape)}")
        if mismatches:
            _raise_cache_mismatch("neighbor", cache_path, mismatches)
        return obj["neigh_pid"].long(), obj["neigh_cnt"].long()

    def _build_neigh_cache_all(
        self,
        poi_connection_city: Optional[dict],
        max_neigh: int,
        chunk_size: int,
        pad_id: int = -1,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n_data = len(self.poi_gt)
        max_neigh = int(max_neigh)

        total_items = max(n_data, 1)
        if progress_callback is not None:
            progress_callback(0, total_items)

        if poi_connection_city is None:
            neigh_pid = torch.full((n_data, max_neigh), pad_id, dtype=torch.long)
            neigh_cnt = torch.zeros((n_data, max_neigh, 3), dtype=torch.long)
            if progress_callback is not None:
                progress_callback(total_items, total_items)
            return neigh_pid, neigh_cnt

        neigh_pid_all = torch.full((n_data, max_neigh), pad_id, dtype=torch.long)
        neigh_cnt_all = torch.zeros((n_data, max_neigh, 3), dtype=torch.long)

        for start in range(0, n_data, int(chunk_size)):
            end = min(n_data, start + int(chunk_size))
            seq_pid = torch.stack([self.seq_pid_local[i].long() for i in range(start, end)], dim=0)
            mask_past = torch.stack([self.seq_mask_past[i].bool() for i in range(start, end)], dim=0)
            mask_cur = torch.stack([self.seq_mask_cur[i].bool() for i in range(start, end)], dim=0)

            pid_b, cnt_b = get_poi_connection_batch(seq_pid, mask_past, mask_cur, poi_connection_city)

            for batch_index in range(pid_b.shape[0]):
                pid_i = pid_b[batch_index].long()
                cnt_i = cnt_b[batch_index].long()
                valid = pid_i != pad_id
                pid_i = pid_i[valid]
                cnt_i = cnt_i[valid]

                if pid_i.numel() > max_neigh:
                    pid_i = pid_i[:max_neigh]
                    cnt_i = cnt_i[:max_neigh]

                length = pid_i.numel()
                neigh_pid_all[start + batch_index, :length] = pid_i
                neigh_cnt_all[start + batch_index, :length] = cnt_i

            if progress_callback is not None:
                progress_callback(end, total_items)

        return neigh_pid_all, neigh_cnt_all

    def _load_candidate_cache(
        self,
        cache_path: Path,
        expected_batch: int,
        expected_width: int,
        cache_name: str,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not cache_path.exists():
            raise FileNotFoundError(f"{cache_name} cache not found: {cache_path}. Run build_cache.py first.")

        obj = _load_cache_container(cache_path, cache_name)
        mismatches = _collect_meta_mismatches(
            obj["meta"],
            {
                "city": self.city,
                "split": self.split,
                "B": int(expected_batch),
                "M": int(expected_width),
            },
        )
        if "candidate_ids" not in obj or "candidate_mask" not in obj:
            mismatches.append("payload: missing candidate_ids/candidate_mask")
        else:
            candidate_ids = obj["candidate_ids"]
            candidate_mask = obj["candidate_mask"]
            expected_shape = (expected_batch, expected_width)
            if tuple(candidate_ids.shape) != expected_shape:
                mismatches.append(f"candidate_ids.shape: expected {expected_shape}, found {tuple(candidate_ids.shape)}")
            if tuple(candidate_mask.shape) != expected_shape:
                mismatches.append(f"candidate_mask.shape: expected {expected_shape}, found {tuple(candidate_mask.shape)}")
        if mismatches:
            _raise_cache_mismatch(cache_name, cache_path, mismatches)
        return obj["candidate_ids"].long(), obj["candidate_mask"].bool()

    def _load_feat_cache(
        self,
        cache_path: Path,
        expected_batch: int,
    ):
        if not cache_path.exists():
            raise FileNotFoundError(f"feat_poihist cache not found: {cache_path}. Run build_cache.py first.")

        obj = _load_cache_container(cache_path, "feat_poihist")
        expected_candidate_shape = tuple(self.candidate_ids.shape)
        mismatches = _collect_meta_mismatches(
            obj["meta"],
            {
                "city": self.city,
                "split": self.split,
                "B": int(expected_batch),
                "T": int(self.T),
                "L": int(expected_candidate_shape[1]),
            },
        )
        required_keys = [
            "feat_cnt_user_cur",
            "feat_cnt_user_past",
            "feat_cnt_candidate",
            "feat_poihistid_user_past",
            "feat_poihistid_user_cur",
            "feat_poihistid_candidate_past",
            "feat_poihistid_candidate_cur",
        ]
        missing_keys = [key for key in required_keys if key not in obj]
        if missing_keys:
            mismatches.append(f"payload: missing keys {missing_keys}")
        else:
            feat_cnt_user_cur = obj["feat_cnt_user_cur"]
            feat_cnt_user_past = obj["feat_cnt_user_past"]
            feat_cnt_candidate = obj["feat_cnt_candidate"]
            feat_poihistid_user_past = obj["feat_poihistid_user_past"]
            feat_poihistid_user_cur = obj["feat_poihistid_user_cur"]
            feat_poihistid_candidate_past = obj["feat_poihistid_candidate_past"]
            feat_poihistid_candidate_cur = obj["feat_poihistid_candidate_cur"]
            if len(feat_cnt_user_cur) != expected_batch:
                mismatches.append(f"feat_cnt_user_cur.len: expected {expected_batch}, found {len(feat_cnt_user_cur)}")
            if len(feat_cnt_user_past) != expected_batch:
                mismatches.append(f"feat_cnt_user_past.len: expected {expected_batch}, found {len(feat_cnt_user_past)}")
            if len(feat_cnt_candidate) != expected_batch:
                mismatches.append(f"feat_cnt_candidate.len: expected {expected_batch}, found {len(feat_cnt_candidate)}")
            expected_user_shape = (expected_batch, self.T)
            if tuple(feat_poihistid_user_past.shape[:2]) != expected_user_shape:
                mismatches.append(
                    f"feat_poihistid_user_past.shape[:2]: expected {expected_user_shape}, found {tuple(feat_poihistid_user_past.shape[:2])}"
                )
            if tuple(feat_poihistid_user_cur.shape[:2]) != expected_user_shape:
                mismatches.append(
                    f"feat_poihistid_user_cur.shape[:2]: expected {expected_user_shape}, found {tuple(feat_poihistid_user_cur.shape[:2])}"
                )
            if tuple(feat_poihistid_candidate_past.shape[:2]) != expected_candidate_shape:
                mismatches.append(
                    f"feat_poihistid_candidate_past.shape[:2]: expected {expected_candidate_shape}, found {tuple(feat_poihistid_candidate_past.shape[:2])}"
                )
            if tuple(feat_poihistid_candidate_cur.shape[:2]) != expected_candidate_shape:
                mismatches.append(
                    f"feat_poihistid_candidate_cur.shape[:2]: expected {expected_candidate_shape}, found {tuple(feat_poihistid_candidate_cur.shape[:2])}"
                )
        if mismatches:
            _raise_cache_mismatch("feat_poihist", cache_path, mismatches)
        return (
            obj["feat_cnt_user_cur"],
            obj["feat_cnt_user_past"],
            obj["feat_cnt_candidate"],
            obj["feat_poihistid_user_past"],
            obj["feat_poihistid_user_cur"],
            obj["feat_poihistid_candidate_past"],
            obj["feat_poihistid_candidate_cur"],
        )

    def _infer_coord_slice(self, poi_feat_opt, poi_feat_class):
        two_dim_coord_names = {"pos_enu", "pos_xy", "xy", "coord", "coords"}
        offset = 0
        for i, feat in enumerate(poi_feat_opt):
            dim = int(poi_feat_class[i])
            if feat in two_dim_coord_names and dim == 2:
                return (offset, offset + 2)
            if feat == "east" and dim == 1 and i + 1 < len(poi_feat_opt):
                next_feat = poi_feat_opt[i + 1]
                next_dim = int(poi_feat_class[i + 1])
                if next_feat == "north" and next_dim == 1:
                    return (offset, offset + 2)
            offset += dim
        return None

    def __len__(self) -> int:
        return len(self.poi_gt)

    def __getitem__(self, idx: int):
        return {
            "seq_time_oh": self.seq_time_oh[idx].float(),
            "seq_pid_local": self.seq_pid_local[idx].long(),
            "seq_mask_past": self.seq_mask_past[idx].bool(),
            "seq_mask_cur": self.seq_mask_cur[idx].bool(),
            "poi_gt": self.poi_gt[idx].long(),
            "time_slot_gt": self.time_slot_gt[idx].float(),
            "cat_gt": self.cat_gt[idx].long(),
            "user_id": self.user_id[idx].long(),
            "traj_id_org": self.traj_id_org[idx],
            "has_label_sthgcn": self.has_label_sthgcn[idx].bool(),
            "candidate_ids": self.candidate_ids[idx].long(),
            "candidate_mask": self.candidate_mask[idx].bool(),
            "target_idx": self.target_idx[idx].long(),
            "feat_poihistid_user_past": self.feat_poihistid_user_past[idx].long(),
            "feat_poihistid_user_cur": self.feat_poihistid_user_cur[idx].long(),
            "feat_poihistid_cand_past": self.feat_poihistid_candidate_past[idx].long(),
            "feat_poihistid_cand_cur": self.feat_poihistid_candidate_cur[idx].long(),
            "feat_neighbor_user_past": self.feat_cnt_user_past[idx].float(),
            "feat_neighbor_user_cur": self.feat_cnt_user_cur[idx].float(),
            "feat_neighbor_cand": self.feat_cnt_candidate[idx].float(),
        }

    def set_tensor_package(self, sample):
        for key in sample:
            for idx in range(len(sample[key]["gt_idx"])):
                gt_idx = sample[key]["gt_idx"][idx]
                hist_past_idx = sample[key]["hist_past_idx"][idx]
                hist_cur_idx = sample[key]["hist_cur_idx"][idx]

                if len(hist_past_idx) == 0:
                    hist_idx = np.arange(hist_cur_idx[0], hist_cur_idx[1] + 1)
                else:
                    hist_idx = np.arange(hist_past_idx[0], hist_past_idx[1] + 1)
                    hist_idx = np.hstack([hist_idx, np.arange(hist_cur_idx[0], hist_cur_idx[1] + 1)])

                if hist_idx.shape[0] > self.T:
                    hist_idx = copy.copy(hist_idx[-self.T:])

                seq_time_oh = np.zeros([self.T, sample[key]["seq_time_oh"][0].shape[0]])
                seq_pid_local = np.zeros([self.T])
                seq_mask_past = np.zeros([self.T])
                seq_mask_cur = np.zeros([self.T])

                seq_time_oh[-hist_idx.shape[0]:] = np.array(sample[key]["seq_time_oh"])[hist_idx]
                seq_pid_local[-hist_idx.shape[0]:] = np.array(sample[key]["seq_pid_local"])[hist_idx]
                seq_mask_past[-hist_idx.shape[0]:] = 1
                seq_mask_cur[-(hist_cur_idx[1] - hist_cur_idx[0] + 1):] = 1
                seq_mask_past[-(hist_cur_idx[1] - hist_cur_idx[0] + 1):] = 0

                self.seq_time_oh.append(torch.from_numpy(seq_time_oh))
                self.seq_pid_local.append(torch.from_numpy(seq_pid_local))
                self.seq_mask_cur.append(torch.from_numpy(seq_mask_cur))
                self.seq_mask_past.append(torch.from_numpy(seq_mask_past))
                self.poi_gt.append(torch.tensor(int(np.array(sample[key]["seq_pid_local"])[gt_idx])))
                self.time_slot_gt.append(torch.tensor(np.array(sample[key]["seq_time_oh"])[gt_idx]))
                self.cat_gt.append(torch.tensor(np.array(sample[key]["seq_cat"])[gt_idx]))
                self.user_id.append(torch.tensor(int(key)))
                self.traj_id_org.append(sample[key]["traj_id_org"][idx])
                self.has_label_sthgcn.append(torch.tensor(str(sample[key]["traj_id_org"][idx]) in self.sthgcn_label_ids))

    def load_data(self, path, target_trajidx=None):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found")

        target_trajidx = target_trajidx or []
        samples: Dict = {}
        uid_prev = -1
        with path.open("r", encoding="utf-8") as f:
            for ln, line in enumerate(f, 1):
                traj_id_org, uid, seq = _strict_parse_line(line)
                if target_trajidx and traj_id_org not in target_trajidx:
                    continue

                if uid_prev != uid:
                    traj_id = 0
                    uid_prev = uid
                else:
                    traj_id += 1

                for pid, dow, mon, slot in seq:
                    if pid in self.gid2local:
                        local = self.gid2local[pid]
                    else:
                        raise RuntimeError(f"[OOVError] city={self.city} line={ln}: pid={pid} not resolvable as local/gid/vid")

                    if uid in samples:
                        samples[uid]["seq_time_oh"].append(_one_hot_time(dow, mon, slot))
                        samples[uid]["seq_cat"].append(int(self.cat_local[local]))
                        samples[uid]["seq_pid_local"].append(int(local))
                        samples[uid]["traj_id"].append(traj_id)
                        samples[uid]["traj_id_org"].append(traj_id_org)
                    else:
                        samples[uid] = {
                            "seq_time_oh": [_one_hot_time(dow, mon, slot)],
                            "seq_cat": [int(self.cat_local[local])],
                            "seq_pid_local": [int(local)],
                            "traj_id": [traj_id],
                            "traj_id_org": [traj_id_org],
                        }
        return samples

    def get_key_idx(self, traj_ids):
        last_indices = []
        idx = 0
        for _, group in groupby(traj_ids):
            length = len(list(group))
            last_indices.append(idx + length - 1)
            idx += length
        return last_indices

    def _apply_keep_indices(self, keep_indices: List[int]) -> None:
        if len(keep_indices) == len(self.poi_gt):
            return

        def _filter_value(value):
            if value is None:
                return None
            if torch.is_tensor(value):
                return value[keep_indices]
            return [value[j] for j in keep_indices]

        attr_names = [
            "seq_time_oh",
            "seq_pid_local",
            "seq_mask_past",
            "seq_mask_cur",
            "poi_gt",
            "time_slot_gt",
            "cat_gt",
            "user_id",
            "traj_id_org",
            "has_label_sthgcn",
            "neigh_cnt",
            "neigh_pid",
            "candidate_ids",
            "candidate_mask",
            "target_idx",
            "feat_cnt_user_cur",
            "feat_cnt_user_past",
            "feat_cnt_candidate",
            "feat_poihistid_user_past",
            "feat_poihistid_user_cur",
            "feat_poihistid_candidate_past",
            "feat_poihistid_candidate_cur",
        ]
        for attr_name in attr_names:
            setattr(self, attr_name, _filter_value(getattr(self, attr_name)))

    def _filter_by_history_mode(self) -> None:
        keep_indices: List[int] = []
        for i in range(len(self.poi_gt)):
            gt = self.poi_gt[i].item()
            valid = self.seq_mask_past[i].bool() | self.seq_mask_cur[i].bool()
            hist_pids = self.seq_pid_local[i].long()[valid]
            contains = (hist_pids == gt).any().item()
            if self.filter_opt_revisit == "revisit" and contains:
                keep_indices.append(i)
            elif self.filter_opt_revisit == "new" and not contains:
                keep_indices.append(i)

        self._apply_keep_indices(keep_indices)

    def _filter_by_sthgcn_benchtype(self) -> None:
        if self.split != "test" or self.filter_opt_benchtype != "sthgcn":
            return
        keep_indices = [i for i, has_label in enumerate(self.has_label_sthgcn) if bool(has_label.item())]
        self._apply_keep_indices(keep_indices)


# Keep dataset construction consistent across training, validation, and test.
def get_dataloader(
    root: str,
    poi_dir: str,
    city: str,
    split: str,
    T: int,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    hist_split: str = "",
    filter_opt_revisit: str = "all",
    filter_opt_benchtype: str = "default",
    poi_feat_opt: Optional[List[str]] = None,
    cache_root=None,
    neigh_max_neigh=2000,
    neigh_chunk_size=256,
    neigh_force_rebuild=False,
    neigh_pad_id=-1,
    load_cache=True,
) -> DataLoader:
    ds = CitySplitDataset(
        root=root,
        poi_dir=poi_dir,
        city=city,
        split=split,
        T=T,
        hist_split=hist_split,
        filter_opt_revisit=filter_opt_revisit,
        filter_opt_benchtype=filter_opt_benchtype,
        poi_feat_opt=poi_feat_opt,
        cache_root=cache_root,
        neigh_max_neigh=neigh_max_neigh,
        neigh_chunk_size=neigh_chunk_size,
        neigh_force_rebuild=neigh_force_rebuild,
        neigh_pad_id=neigh_pad_id,
        load_cache=load_cache,
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=False)
