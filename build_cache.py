from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

import torch

from dataloader import (
    CACHED_NEIGH_CANDIDATES,
    CACHED_NRST_CANDIDATES,
    CitySplitDataset,
    get_candidate_neigh_cache_path,
    get_candidate_nrst_cache_path,
    get_feat_poihist_cache_path,
    get_neigh_cache_path,
    get_poi_connection_cache_path,
)
from utility import (
    build_candidates_from_history,
    build_candidates_from_nearest,
    build_candidates_from_neighbors,
    build_poihistid_features_init,
    gather_cnt_for_input_pid,
    get_poi_connection_city,
    merge_candidates,
)

# Precompute all cache artifacts used by training and testing so runtime remains read-only.
class CacheActionRequired(RuntimeError):
    pass


# Track file-level progress so the CLI can report the remaining work.
@dataclass
class RemainingFilesCounter:
    total: int
    completed: int = 0

    def remaining_after_current(self) -> int:
        return max(int(self.total) - int(self.completed) - 1, 0)

    def advance(self) -> None:
        self.completed += 1


# Keep file-level progress updates lightweight enough for large cache builds.
@dataclass
class FileProgress:
    label: str
    remaining_after: int
    width: int = 24
    total: int = 1
    last_bucket: int = -1
    last_len: int = 0

    def _render_line(self, done: int, status: str) -> str:
        total_value = max(self.total, 1)
        done_value = max(0, min(int(done), total_value))
        pct = 100.0 * done_value / total_value
        filled = min(self.width, int(self.width * done_value / total_value))
        bar = "#" * filled + "-" * (self.width - filled)
        return f"[{bar}] {pct:5.1f}% {status} {self.label} | remaining {self.remaining_after}"

    def _write_line(self, line: str, final: bool) -> None:
        if sys.stdout.isatty():
            padded = line.ljust(self.last_len)
            sys.stdout.write("\r" + padded)
            if final:
                sys.stdout.write("\n")
            sys.stdout.flush()
            self.last_len = len(padded)
            if final:
                self.last_len = 0
        else:
            print(line)

    def _emit(self, done: int, total: int | None = None, status: str = "build", force: bool = False, final: bool = False) -> None:
        if total is not None:
            self.total = max(int(total), 1)
        total_value = max(self.total, 1)
        done_value = max(0, min(int(done), total_value))
        pct = 100.0 * done_value / total_value
        bucket = int(pct)
        if not force and bucket == self.last_bucket:
            return
        self.last_bucket = bucket
        self._write_line(self._render_line(done_value, status), final=final)

    def start(self, total: int) -> None:
        self._emit(0, total=total, status="build", force=True, final=False)

    def callback(self, done: int, total: int) -> None:
        total_value = max(int(total), 1)
        done_value = max(0, min(int(done), total_value))
        if done_value >= total_value:
            self.total = total_value
            return
        self._emit(done_value, total=total_value, status="build", force=False, final=False)

    def finish(self, status: str) -> None:
        self._emit(self.total, total=self.total, status=status, force=True, final=True)


def print_file_status(label: str, status: str, percent: float, remaining_after: int, width: int = 24) -> None:
    pct = max(0.0, min(float(percent), 100.0))
    filled = min(width, int(width * pct / 100.0))
    bar = "#" * filled + "-" * (width - filled)
    print(f"[{bar}] {pct:5.1f}% {status} {label} | remaining {remaining_after}")


def load_config_strict(path: str) -> dict:
    import yaml

    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    for section in ["paths", "data", "model", "train"]:
        if section not in cfg:
            raise KeyError(f"[config] missing section: {section}")

    for key in ["traj_root", "poi_dir", "cache_dir"]:
        if key not in cfg["paths"]:
            raise KeyError(f"[config] missing key: paths.{key}")

    for key in ["cities", "T", "split_train", "split_val", "split_test"]:
        if key not in cfg["data"]:
            raise KeyError(f"[config] missing key: data.{key}")

    cfg["paths"]["traj_root"] = str(Path(cfg["paths"]["traj_root"]).resolve())
    cfg["paths"]["poi_dir"] = str(Path(cfg["paths"]["poi_dir"]).resolve())
    return cfg


def parse_csv_list(raw: str | Iterable[str] | None, default: Iterable[str]) -> List[str]:
    allowed = set(default)
    if raw is None:
        items = list(default)
    elif isinstance(raw, str):
        items = [raw]
    else:
        items = list(raw)
        if len(items) == 0:
            items = list(default)

    parsed: List[str] = []
    for item in items:
        for token in str(item).split(","):
            token = token.strip()
            if token:
                parsed.append(token)

    if len(parsed) == 0:
        parsed = list(default)

    invalid = [token for token in parsed if token not in allowed]
    if invalid:
        raise ValueError(f"unsupported split(s): {invalid}; allowed={sorted(allowed)}")
    return parsed


def describe_meta_mismatches(meta: dict, expected: dict) -> List[str]:
    mismatches: List[str] = []
    for key, expected_value in expected.items():
        actual_value = meta.get(key, "<missing>")
        if actual_value != expected_value:
            mismatches.append(f"{key}: expected {expected_value}, found {actual_value}")
    return mismatches


# Reuse a cache only when both its metadata and required payload keys match.
def load_compatible_cache(
    cache_path: Path,
    cache_name: str,
    expected_meta: dict,
    required_keys: Iterable[str],
) -> tuple[dict | None, str, str | None]:
    if not cache_path.exists():
        return None, "missing", None

    obj = torch.load(cache_path, map_location="cpu")
    if not isinstance(obj, dict) or "meta" not in obj or not isinstance(obj["meta"], dict):
        return None, "mismatch", (
            f"{cache_name} cache at {cache_path} has unsupported format. "
            "Please remove or rename this file and run build_cache.py again."
        )

    mismatches = describe_meta_mismatches(obj["meta"], expected_meta)
    missing_keys = [key for key in required_keys if key not in obj]
    if missing_keys:
        mismatches.append(f"payload: missing keys {missing_keys}")
    if mismatches:
        return None, "mismatch", (
            f"{cache_name} cache mismatch for {cache_path}: {'; '.join(mismatches)}. "
            "Please remove or rename this file and run build_cache.py again."
        )

    return obj, "skip", None


# Build a dataset with cache loading disabled so cache generation never triggers hidden rebuilds.
def make_dataset(
    traj_root: str,
    poi_dir: str,
    cache_root: str,
    city: str,
    split: str,
    T: int,
    poi_feat_opt: List[str],
    hist_split: str = "",
    filter_opt_revisit: str = "all",
    filter_opt_benchtype: str = "default",
    neigh_max_neigh: int = 2000,
    neigh_chunk_size: int = 256,
    neigh_pad_id: int = -1,
) -> CitySplitDataset:
    return CitySplitDataset(
        root=traj_root,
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
        neigh_pad_id=neigh_pad_id,
        load_cache=False,
    )


def process_cache_file(
    counter: RemainingFilesCounter,
    cache_path: Path,
    cache_name: str,
    expected_meta: dict,
    required_keys: Iterable[str],
    build_fn,
):
    remaining_after = counter.remaining_after_current()
    obj, status, message = load_compatible_cache(cache_path, cache_name, expected_meta, required_keys)
    if obj is not None:
        print_file_status(cache_path.name, "skip", 100.0, remaining_after)
        counter.advance()
        return obj
    if status == "mismatch":
        print_file_status(cache_path.name, "mismatch", 0.0, remaining_after)
        raise CacheActionRequired(message)
    progress = FileProgress(cache_path.name, remaining_after=remaining_after)
    try:
        obj = build_fn(progress)
    except Exception:
        if sys.stdout.isatty() and progress.last_len > 0:
            sys.stdout.write("\n")
            sys.stdout.flush()
            progress.last_len = 0
        raise
    counter.advance()
    return obj


# Always derive the shared POI transition graph from the train split.
def build_poi_connection_cache(
    traj_root: str,
    cache_root: str,
    city: str,
    T: int,
    train_dataset: CitySplitDataset,
    counter: RemainingFilesCounter,
) -> dict:
    cache_path = get_poi_connection_cache_path(cache_root, city)
    expected_meta = {
        "city": city,
        "split": "train",
        "T": int(T),
    }

    def _build(progress: FileProgress):
        train_path = Path(traj_root) / "train" / f"{city}_train.txt"
        train_data = train_dataset.load_data(train_path)
        progress.start(max(len(train_data), 1))
        poi_connection_city = get_poi_connection_city(
            train_data,
            T,
            progress_callback=progress.callback,
        )
        obj = {
            "meta": expected_meta,
            "data": poi_connection_city,
        }
        torch.save(obj, cache_path)
        progress.finish("saved")
        return obj

    obj = process_cache_file(
        counter=counter,
        cache_path=cache_path,
        cache_name="poi_connection",
        expected_meta=expected_meta,
        required_keys=["data"],
        build_fn=_build,
    )
    return obj["data"]


# Build split-specific caches from history, graph neighbors, and nearest-POI candidates.
def build_split_caches(
    dataset: CitySplitDataset,
    cache_root: str,
    poi_connection_city: dict,
    neigh_max_neigh: int,
    neigh_chunk_size: int,
    neigh_pad_id: int,
    counter: RemainingFilesCounter,
) -> None:
    expected_batch = len(dataset.poi_gt)

    neigh_path = get_neigh_cache_path(cache_root, dataset.city, dataset.split, dataset.T, neigh_max_neigh)
    neigh_meta = {
        "city": dataset.city,
        "split": dataset.split,
        "T": int(dataset.T),
        "B": int(expected_batch),
        "M": int(neigh_max_neigh),
    }

    def _build_neigh(progress: FileProgress):
        progress.start(max(expected_batch, 1))
        neigh_pid, neigh_cnt = dataset._build_neigh_cache_all(
            poi_connection_city=poi_connection_city,
            max_neigh=neigh_max_neigh,
            chunk_size=neigh_chunk_size,
            pad_id=neigh_pad_id,
            progress_callback=progress.callback,
        )
        obj = {
            "meta": neigh_meta,
            "neigh_pid": neigh_pid,
            "neigh_cnt": neigh_cnt,
        }
        torch.save(obj, neigh_path)
        progress.finish("saved")
        return obj

    neigh_obj = process_cache_file(
        counter=counter,
        cache_path=neigh_path,
        cache_name="neighbor",
        expected_meta=neigh_meta,
        required_keys=["neigh_pid", "neigh_cnt"],
        build_fn=_build_neigh,
    )
    neigh_pid = neigh_obj["neigh_pid"].long()
    neigh_cnt = neigh_obj["neigh_cnt"].long()

    candidate_neigh_path = get_candidate_neigh_cache_path(cache_root, dataset.city, dataset.split)
    candidate_neigh_meta = {
        "city": dataset.city,
        "split": dataset.split,
        "B": int(expected_batch),
        "M": int(CACHED_NEIGH_CANDIDATES),
    }

    def _build_candidate_neigh(progress: FileProgress):
        progress.start(max(expected_batch, 1))
        candidate_ids_neigh, candidate_mask_neigh = build_candidates_from_neighbors(
            neigh_pid,
            neigh_cnt,
            max_candidates=CACHED_NEIGH_CANDIDATES,
            progress_callback=progress.callback,
        )
        obj = {
            "meta": candidate_neigh_meta,
            "candidate_ids": candidate_ids_neigh,
            "candidate_mask": candidate_mask_neigh,
        }
        torch.save(obj, candidate_neigh_path)
        progress.finish("saved")
        return obj

    candidate_neigh_obj = process_cache_file(
        counter=counter,
        cache_path=candidate_neigh_path,
        cache_name="candidate_neigh",
        expected_meta=candidate_neigh_meta,
        required_keys=["candidate_ids", "candidate_mask"],
        build_fn=_build_candidate_neigh,
    )
    candidate_ids_neigh = candidate_neigh_obj["candidate_ids"].long()
    candidate_mask_neigh = candidate_neigh_obj["candidate_mask"].bool()

    candidate_nrst_path = get_candidate_nrst_cache_path(cache_root, dataset.city, dataset.split)
    candidate_nrst_meta = {
        "city": dataset.city,
        "split": dataset.split,
        "B": int(expected_batch),
        "M": int(CACHED_NRST_CANDIDATES),
    }

    def _build_candidate_nrst(progress: FileProgress):
        progress.start(max(expected_batch, 1))
        if dataset.coord_slice is not None:
            coord_start, coord_end = dataset.coord_slice
            poi_coord = dataset.poi_table_tensor[:, coord_start:coord_end]
        else:
            poi_coord = dataset.poi_table_tensor[:, 1:3]
        candidate_ids_nrst, candidate_mask_nrst = build_candidates_from_nearest(
            dataset.seq_pid_local,
            poi_coord,
            r=2000,
            max_candidates=CACHED_NRST_CANDIDATES,
            progress_callback=progress.callback,
        )
        obj = {
            "meta": candidate_nrst_meta,
            "candidate_ids": candidate_ids_nrst,
            "candidate_mask": candidate_mask_nrst,
        }
        torch.save(obj, candidate_nrst_path)
        progress.finish("saved")
        return obj

    candidate_nrst_obj = process_cache_file(
        counter=counter,
        cache_path=candidate_nrst_path,
        cache_name="candidate_nrst",
        expected_meta=candidate_nrst_meta,
        required_keys=["candidate_ids", "candidate_mask"],
        build_fn=_build_candidate_nrst,
    )
    candidate_ids_nrst = candidate_nrst_obj["candidate_ids"].long()
    candidate_mask_nrst = candidate_nrst_obj["candidate_mask"].bool()

    candidate_ids_hist, candidate_mask_hist = build_candidates_from_history(
        dataset.seq_pid_local,
        dataset.seq_mask_cur,
        dataset.seq_mask_past,
        max_candidates=dataset.T,
    )
    candidate_ids, candidate_mask, _ = merge_candidates(
        candidate_ids_hist,
        candidate_mask_hist,
        candidate_ids_neigh,
        candidate_mask_neigh,
        return_groups=False,
    )
    candidate_ids, candidate_mask, _ = merge_candidates(
        candidate_ids,
        candidate_mask,
        candidate_ids_nrst,
        candidate_mask_nrst,
    )

    feat_path = get_feat_poihist_cache_path(
        cache_root,
        dataset.city,
        dataset.split,
        expected_batch,
        int(candidate_ids.shape[1]),
    )
    feat_meta = {
        "city": dataset.city,
        "split": dataset.split,
        "B": int(expected_batch),
        "T": int(dataset.T),
        "L": int(candidate_ids.shape[1]),
    }

    def _build_feat(progress: FileProgress):
        phase_total = max(expected_batch, 1)
        progress.start(phase_total * 4)

        def _phase_callback(phase_index: int):
            def _callback(done: int, total: int) -> None:
                total_value = max(int(total), 1)
                done_value = max(0, min(int(done), total_value))
                scaled_done = phase_index * phase_total + int(phase_total * done_value / total_value)
                progress.callback(scaled_done, phase_total * 4)
            return _callback

        feat_cnt_user_cur = gather_cnt_for_input_pid(
            neigh_pid,
            neigh_cnt,
            dataset.seq_pid_local,
            dataset.seq_mask_cur,
            progress_callback=_phase_callback(0),
        )
        feat_cnt_user_past = gather_cnt_for_input_pid(
            neigh_pid,
            neigh_cnt,
            dataset.seq_pid_local,
            dataset.seq_mask_past,
            progress_callback=_phase_callback(1),
        )
        feat_cnt_candidate = gather_cnt_for_input_pid(
            neigh_pid,
            neigh_cnt,
            candidate_ids,
            candidate_mask,
            progress_callback=_phase_callback(2),
        )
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
            progress_callback=_phase_callback(3),
        )
        obj = {
            "meta": feat_meta,
            "feat_cnt_user_cur": feat_cnt_user_cur,
            "feat_cnt_user_past": feat_cnt_user_past,
            "feat_cnt_candidate": feat_cnt_candidate,
            "feat_poihistid_user_past": feat_poihistid_user_past,
            "feat_poihistid_user_cur": feat_poihistid_user_cur,
            "feat_poihistid_candidate_past": feat_poihistid_candidate_past,
            "feat_poihistid_candidate_cur": feat_poihistid_candidate_cur,
        }
        torch.save(obj, feat_path)
        progress.finish("saved")
        return obj

    process_cache_file(
        counter=counter,
        cache_path=feat_path,
        cache_name="feat_poihist",
        expected_meta=feat_meta,
        required_keys=[
            "feat_cnt_user_cur",
            "feat_cnt_user_past",
            "feat_cnt_candidate",
            "feat_poihistid_user_past",
            "feat_poihistid_user_cur",
            "feat_poihistid_candidate_past",
            "feat_poihistid_candidate_cur",
        ],
        build_fn=_build_feat,
    )


# Use the train split as history for validation and test, and always build the test cache from the full test split.
def get_split_specs(split_train: str, split_val: str, split_test: str) -> List[Tuple[str, str, str, str]]:
    return [
        (split_train, "", "all", "default"),
        (split_val, split_train, "all", "default"),
        (split_test, split_train, "all", "default"),
    ]


def count_target_files(num_cities: int, requested_split_count: int) -> int:
    return num_cities * (1 + 4 * requested_split_count)


# Build all requested caches in a deterministic order so progress and reuse stay predictable.
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config.yaml")
    ap.add_argument("--splits", nargs="*", default=["train", "val", "test"])
    ap.add_argument("--neigh-max-neigh", type=int, default=2000)
    ap.add_argument("--neigh-chunk-size", type=int, default=256)
    ap.add_argument("--neigh-pad-id", type=int, default=-1)
    args = ap.parse_args()

    cfg = load_config_strict(args.config)
    paths = cfg["paths"]
    data = cfg["data"]
    model_cfg = cfg["model"]

    traj_root = paths["traj_root"]
    poi_dir = paths["poi_dir"]
    cache_root = paths["cache_dir"]
    Path(cache_root).mkdir(parents=True, exist_ok=True)

    cities = list(data["cities"])
    requested_splits = set(parse_csv_list(args.splits, ["train", "val", "test"]))
    T = int(data["T"])
    split_train = data["split_train"]
    split_val = data["split_val"]
    split_test = data["split_test"]
    poi_feat_opt = list(
        model_cfg.get(
            "poi_feat_opt",
            ["cat_id", "east", "north", "cat_area_poi_r300", "cat_area_poi_r1000", "time_hist"],
        )
    )

    counter = RemainingFilesCounter(total=count_target_files(len(cities), len(requested_splits)))

    print("=== Build Cache ===")
    print(f"traj_root: {traj_root}")
    print(f"poi_dir  : {poi_dir}")
    print(f"cache_dir: {cache_root}")
    print(f"cities   : {cities}")
    print(f"splits   : {sorted(requested_splits)}")
    print("test_set : default")
    print(f"files    : {counter.total}")
    print("===================")

    try:
        for city in cities:
            print(f"[{city}] build train base dataset")
            train_dataset = make_dataset(
                traj_root=traj_root,
                poi_dir=poi_dir,
                cache_root=cache_root,
                city=city,
                split=split_train,
                T=T,
                poi_feat_opt=poi_feat_opt,
                hist_split="",
                filter_opt_revisit="all",
                filter_opt_benchtype="default",
                neigh_max_neigh=args.neigh_max_neigh,
                neigh_chunk_size=args.neigh_chunk_size,
                neigh_pad_id=args.neigh_pad_id,
            )
            poi_connection_city = build_poi_connection_cache(
                traj_root=traj_root,
                cache_root=cache_root,
                city=city,
                T=T,
                train_dataset=train_dataset,
                counter=counter,
            )

            for split_name, hist_split, filter_opt_revisit, filter_opt_benchtype in get_split_specs(
                split_train, split_val, split_test
            ):
                alias = "train" if split_name == split_train else "val" if split_name == split_val else "test"
                if alias not in requested_splits:
                    continue
                dataset = train_dataset if split_name == split_train else make_dataset(
                    traj_root=traj_root,
                    poi_dir=poi_dir,
                    cache_root=cache_root,
                    city=city,
                    split=split_name,
                    T=T,
                    poi_feat_opt=poi_feat_opt,
                    hist_split=hist_split,
                    filter_opt_revisit=filter_opt_revisit,
                    filter_opt_benchtype=filter_opt_benchtype,
                    neigh_max_neigh=args.neigh_max_neigh,
                    neigh_chunk_size=args.neigh_chunk_size,
                    neigh_pad_id=args.neigh_pad_id,
                )
                print(f"[{city}] build caches for {split_name}")
                build_split_caches(
                    dataset=dataset,
                    cache_root=cache_root,
                    poi_connection_city=poi_connection_city,
                    neigh_max_neigh=args.neigh_max_neigh,
                    neigh_chunk_size=args.neigh_chunk_size,
                    neigh_pad_id=args.neigh_pad_id,
                    counter=counter,
                )
    except CacheActionRequired as exc:
        print(exc)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
