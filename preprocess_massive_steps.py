#!/usr/bin/env python3

from __future__ import annotations

import csv
import hashlib
import json
import math
import pickle
from io import StringIO
from argparse import ArgumentParser
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import pytz
from scipy.spatial import cKDTree


CITIES = [
    "bandung",
    "beijing",
    "istanbul",
    "jakarta",
    "kuwait_city",
    "melbourne",
    "moscow",
    "new_york",
    "palembang",
    "petaling_jaya",
    "sao_paulo",
    "shanghai",
    "sydney",
    "tangerang",
    "tokyo",
]

CITY_TIMEZONES = {
    "bandung": "Asia/Jakarta",
    "beijing": "Asia/Shanghai",
    "istanbul": "Europe/Istanbul",
    "jakarta": "Asia/Jakarta",
    "kuwait_city": "Asia/Kuwait",
    "melbourne": "Australia/Melbourne",
    "moscow": "Europe/Moscow",
    "new_york": "America/New_York",
    "palembang": "Asia/Jakarta",
    "petaling_jaya": "Asia/Kuala_Lumpur",
    "sao_paulo": "America/Sao_Paulo",
    "shanghai": "Asia/Shanghai",
    "sydney": "Australia/Sydney",
    "tangerang": "Asia/Jakarta",
    "tokyo": "Asia/Tokyo",
}

RAW_TO_OUTPUT_SPLIT = {
    "train": "train",
    "validation": "val",
    "test": "test",
}

SLOTS_PER_DAY = 48


class _NumpyCompatUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("numpy._core"):
            module = module.replace("numpy._core", "numpy.core", 1)
        return super().find_class(module, name)


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--city", type=str, choices=CITIES, default=None, help="Single city to preprocess.")
    parser.add_argument("--cities", nargs="+", default=None, help="Explicit city list to preprocess.")
    parser.add_argument("--all", action="store_true", help="Preprocess all supported cities.")
    parser.add_argument(
        "--massive_steps_path",
        type=str,
        default="../Massive-STEPS",
        help="Massive-STEPS root that contains mapping.csv and data/<city>/*.csv.",
    )
    parser.add_argument(
        "--traj_out_root",
        type=str,
        default="./traj_dataset",
        help="Output root for trajectory text files.",
    )
    parser.add_argument(
        "--location_feature_root",
        type=str,
        default="./location_feature",
        help="Output root for cat_vocab.json and *_poi_feat_df.pkl.",
    )
    parser.add_argument(
        "--reference_location_feature_root",
        type=str,
        default="../location_feature",
        help="Reference location_feature root used to preserve existing POI and category ids when available.",
    )
    parser.add_argument(
        "--reference_traj_root",
        type=str,
        default="../traj_dataset/massive_steps",
        help="Reference traj_dataset root used only when verification is requested.",
    )
    parser.add_argument(
        "--id_mode",
        type=str,
        choices=["trail_only", "trail_first", "user_first"],
        default="trail_first",
        help="Trajectory line layout. The runtime path uses trail_first.",
    )
    parser.add_argument(
        "--verify_against_reference",
        action="store_true",
        help="Verify generated runtime outputs against the reference datasets after preprocessing.",
    )
    return parser.parse_args()


def resolve_cities(args) -> List[str]:
    if args.all:
        return CITIES[:]
    if args.cities:
        return list(args.cities)
    if args.city:
        return [args.city]
    return CITIES[:]


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_pickle_compat(path: Path):
    with path.open("rb") as f:
        return _NumpyCompatUnpickler(f).load()


def parse_name2id_vocab(path: Path) -> Dict[str, int]:
    payload = load_json(path)
    if isinstance(payload, list) and all(isinstance(item, str) for item in payload):
        return {name: idx for idx, name in enumerate(payload)}
    if isinstance(payload, dict) and all(isinstance(key, str) for key in payload) and all(isinstance(val, int) for val in payload.values()):
        return dict(payload)
    if isinstance(payload, dict) and all(isinstance(val, str) for val in payload.values()):
        items = sorted((int(key), val) for key, val in payload.items())
        return {name: idx for idx, name in items}
    raise RuntimeError(f"Unsupported vocabulary format in {path}")


def find_mapping_csv(ms_root: Path) -> Path:
    candidates = [ms_root / "mapping.csv", ms_root / "semantic-trails" / "mapping.csv"]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"mapping.csv not found under {ms_root}")


def read_category_map(mapping_csv: Path) -> Dict[str, str]:
    cat_map: Dict[str, str] = {}
    with mapping_csv.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 3:
                continue
            category_id, _, schema = row[:3]
            cat_map[str(category_id)] = str(schema).replace("schema:", "")
    return cat_map


def load_raw_split(ms_root: Path, city: str, raw_split: str) -> pd.DataFrame:
    path = ms_root / "data" / city / f"{city}_checkins_{raw_split}.csv"
    return pd.read_csv(path)


def pick_timestamp_column(df: pd.DataFrame) -> str:
    for col in ["timestamp", "datetime", "utc_time"]:
        if col in df.columns:
            return col
    raise KeyError(f"No timestamp-like column found in {list(df.columns)[:20]}")


def compute_time_fields(df: pd.DataFrame, city: str) -> pd.DataFrame:
    ts_col = pick_timestamp_column(df)
    ts_utc = pd.to_datetime(df[ts_col], errors="coerce", utc=True)
    if ts_utc.isna().all():
        raise ValueError(f"Failed to parse timestamps from column {ts_col!r}")
    local_tz = pytz.timezone(CITY_TIMEZONES[city])
    ts_local = ts_utc.dt.tz_convert(local_tz)
    valid_mask = ts_local.notna()
    if not valid_mask.all():
        dropped = int((~valid_mask).sum())
        print(f"[WARN] dropping {dropped} rows with invalid timestamps for city={city}")
    out = df.loc[valid_mask].copy()
    ts_local = ts_local.loc[valid_mask]
    out["day_of_week"] = ts_local.dt.weekday
    out["month"] = ts_local.dt.month
    out["time_slot"] = (ts_local.dt.hour * 60 + ts_local.dt.minute) // 30
    return out


def fill_latlon(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["latitude", "longitude", "venue_city_latitude", "venue_city_longitude"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    if "latitude" in out.columns and "venue_city_latitude" in out.columns:
        out["latitude"] = out["latitude"].fillna(out["venue_city_latitude"])
    if "longitude" in out.columns and "venue_city_longitude" in out.columns:
        out["longitude"] = out["longitude"].fillna(out["venue_city_longitude"])
    out["latitude"] = out["latitude"].fillna(-1.0).astype("float64")
    out["longitude"] = out["longitude"].fillna(-1.0).astype("float64")
    return out


def apply_category_mapping(df: pd.DataFrame, category_map: Dict[str, str]) -> pd.DataFrame:
    out = df.copy()
    if "venue_category_id" not in out.columns:
        out["venue_category_id"] = "unknown"
    out["venue_category_id"] = (
        out["venue_category_id"].astype(str).map(category_map).fillna("unknown").astype(str)
    )
    return out


def load_reference_gid_map(reference_location_feature_root: Path) -> Dict[str, int]:
    path = reference_location_feature_root / "global_poi_map.json"
    if not path.exists():
        return {}
    payload = load_json(path)
    if isinstance(payload, dict) and "gid_map" in payload:
        return dict(payload["gid_map"])
    if isinstance(payload, dict):
        return dict(payload)
    raise RuntimeError(f"Unsupported global_poi_map format in {path}")


def build_gid_map(ms_root: Path, cities: List[str], seed_gid_map: Dict[str, int]) -> Dict[str, int]:
    gid_map = dict(seed_gid_map)
    next_gid = max(gid_map.values(), default=-1) + 1
    for city in cities:
        seen: set[str] = set()
        for raw_split in RAW_TO_OUTPUT_SPLIT:
            df = load_raw_split(ms_root, city, raw_split)
            for venue_id in df["venue_id"].astype(str).dropna().tolist():
                key = f"{city}:{venue_id}"
                if key in seen:
                    continue
                seen.add(key)
                if key not in gid_map:
                    gid_map[key] = next_gid
                    next_gid += 1
    return gid_map


def load_reference_cat_vocab(reference_location_feature_root: Path) -> Dict[str, int]:
    path = reference_location_feature_root / "cat_vocab.json"
    if not path.exists():
        return {}
    return parse_name2id_vocab(path)


def build_cat_vocab(ms_root: Path, cities: List[str], category_map: Dict[str, str], seed_vocab: Dict[str, int]) -> Dict[str, int]:
    cat_vocab = dict(seed_vocab) if seed_vocab else {"unknown": 0}
    if "unknown" not in cat_vocab:
        cat_vocab["unknown"] = len(cat_vocab)
    for city in cities:
        for raw_split in RAW_TO_OUTPUT_SPLIT:
            df = load_raw_split(ms_root, city, raw_split)
            df = apply_category_mapping(df, category_map)
            for category_name in df["venue_category_id"].astype(str).tolist():
                if category_name not in cat_vocab:
                    cat_vocab[category_name] = len(cat_vocab)
    return cat_vocab


def save_cat_vocab(cat_vocab: Dict[str, int], location_feature_root: Path) -> None:
    location_feature_root.mkdir(parents=True, exist_ok=True)
    path = location_feature_root / "cat_vocab.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(cat_vocab, f, ensure_ascii=False, indent=2)


def apply_gid_city_scope(df: pd.DataFrame, city: str, gid_map: Dict[str, int]) -> pd.DataFrame:
    out = df.copy()
    keys = city + ":" + out["venue_id"].astype(str)
    mapped = keys.map(gid_map)
    if mapped.isna().any():
        missing = sorted(keys[mapped.isna()].astype(str).unique().tolist())[:10]
        raise RuntimeError(f"Missing poi_gid mapping for city={city}: {missing}")
    out["poi_gid"] = mapped.astype(int)
    return out


def build_traj_sequence(df_rows: pd.DataFrame, id_col: str) -> str:
    return ";".join(
        f"{int(poi)},{int(dow)},{int(mon)},{int(slot)}"
        for poi, dow, mon, slot in zip(
            df_rows[id_col],
            df_rows["day_of_week"],
            df_rows["month"],
            df_rows["time_slot"],
        )
    )


def save_traj_txt(path: Path, df_rows: pd.DataFrame, id_mode: str, id_col: str = "poi_gid") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        grouped = df_rows.groupby(["trail_id", "user_id"], sort=False)
        for (trail_id, user_id), group in grouped:
            seq = build_traj_sequence(group, id_col)
            if id_mode == "trail_only":
                f.write(f"{trail_id} {seq}\n")
            elif id_mode == "trail_first":
                f.write(f"{trail_id} {user_id} {seq}\n")
            else:
                f.write(f"{user_id} {trail_id} {seq}\n")


def normalize_poi_meta_like_reference(poi_df: pd.DataFrame) -> pd.DataFrame:
    columns = ["poi_gid", "poi_vid", "lat", "lon", "cat_name", "name"]
    buffer = StringIO()
    poi_df.to_csv(buffer, index=False, float_format="%.8f", columns=columns)
    buffer.seek(0)
    return pd.read_csv(buffer)


def geodetic_to_enu(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> Tuple[np.ndarray, np.ndarray]:
    earth_radius = 6_378_137.0
    dlat = np.radians(lat - lat0)
    dlon = np.radians(lon - lon0)
    north = dlat * earth_radius
    east = dlon * earth_radius * math.cos(math.radians(lat0))
    return east, north


def add_enu_features(df: pd.DataFrame) -> None:
    lat = df["lat"].to_numpy(dtype=np.float64)
    lon = df["lon"].to_numpy(dtype=np.float64)
    lat0 = float(np.nanmedian(lat))
    lon0 = float(np.nanmedian(lon))
    east, north = geodetic_to_enu(lat, lon, lat0, lon0)

    invalid = np.isnan(lat) | np.isnan(lon) | (lat == -1) | (lon == -1)
    east[invalid] = 0.0
    north[invalid] = 0.0

    far = (np.abs(east) > 100_000.0) | (np.abs(north) > 100_000.0)
    east[far] = 0.0
    north[far] = 0.0

    df["pos_enu"] = [row for row in np.stack([east, north], axis=1)]


def assign_grid_coordinates(df: pd.DataFrame, size_grid: int = 500, grid_count: int = 20) -> None:
    total_width = size_grid * grid_count
    offset = total_width / 2.0
    pos = np.asarray(df["pos_enu"].tolist(), dtype=np.float64)
    east = pos[:, 0]
    north = pos[:, 1]
    df["grid_x"] = np.floor((east + offset) / size_grid).astype(int)
    df["grid_y"] = np.floor((north + offset) / size_grid).astype(int)


def add_local_category_histograms(df: pd.DataFrame, cat_name2id: Dict[str, int], radii: Iterable[int]) -> None:
    df["cat_id"] = df["cat_name"].map(cat_name2id)
    if df["cat_id"].isnull().any():
        missing = sorted(df.loc[df["cat_id"].isnull(), "cat_name"].astype(str).unique().tolist())[:10]
        raise RuntimeError(f"Unknown categories found while building POI features: {missing}")
    df["cat_id"] = df["cat_id"].astype(int)

    coords = np.asarray(df["pos_enu"].tolist(), dtype=np.float64)
    cat_indices = df["cat_id"].to_numpy(dtype=np.int64)
    vocab_size = max(cat_name2id.values()) + 1 if cat_name2id else 0
    tree = cKDTree(coords)

    for radius in radii:
        hist = np.zeros((len(df), vocab_size), dtype=np.int32)
        for idx in range(len(df)):
            neighbor_indices = tree.query_ball_point(coords[idx], r=radius)
            neighbor_cat_ids = cat_indices[neighbor_indices]
            hist[idx] = np.bincount(neighbor_cat_ids, minlength=vocab_size)
        df[f"cat_area_poi_r{radius}"] = [row for row in hist]


def build_city_poi_feature_df(
    city: str,
    all_meta_df: pd.DataFrame,
    time_frames: List[pd.DataFrame],
    cat_name2id: Dict[str, int],
) -> pd.DataFrame:
    name_col = "name" if "name" in all_meta_df.columns else None
    base_cols = ["poi_gid", "venue_id", "venue_category_id", "latitude", "longitude"]
    if name_col:
        base_cols.append(name_col)
    poi_df = all_meta_df[base_cols].drop_duplicates(subset=["poi_gid"]).copy()
    if name_col is None:
        poi_df["name"] = ""
    poi_df = poi_df.rename(
        columns={
            "venue_id": "poi_vid",
            "venue_category_id": "cat_name",
            "latitude": "lat",
            "longitude": "lon",
        }
    ).reset_index(drop=True)
    poi_df = normalize_poi_meta_like_reference(poi_df)

    add_enu_features(poi_df)
    assign_grid_coordinates(poi_df)
    add_local_category_histograms(poi_df, cat_name2id, radii=[100, 300, 1000])

    gids = poi_df["poi_gid"].astype(np.int64).to_numpy()
    gid2row = {int(gid): idx for idx, gid in enumerate(gids.tolist())}
    time_hist = np.zeros((len(poi_df), SLOTS_PER_DAY), dtype=np.int32)
    for time_df in time_frames:
        gid_values = time_df["poi_gid"].astype(np.int64).to_numpy()
        slot_values = time_df["time_slot"].astype(np.int64).to_numpy()
        row_indices = np.fromiter((gid2row[int(gid)] for gid in gid_values), dtype=np.int64, count=len(gid_values))
        np.add.at(time_hist, (row_indices, slot_values), 1)
    poi_df["time_hist"] = [row for row in time_hist]
    return poi_df[
        [
            "poi_gid",
            "poi_vid",
            "lat",
            "lon",
            "cat_name",
            "name",
            "pos_enu",
            "grid_x",
            "grid_y",
            "cat_id",
            "cat_area_poi_r100",
            "cat_area_poi_r300",
            "cat_area_poi_r1000",
            "time_hist",
        ]
    ]


def process_city(
    city: str,
    ms_root: Path,
    traj_out_root: Path,
    location_feature_root: Path,
    category_map: Dict[str, str],
    gid_map: Dict[str, int],
    cat_vocab: Dict[str, int],
    id_mode: str,
) -> None:
    meta_frames: List[pd.DataFrame] = []
    time_frames: List[pd.DataFrame] = []

    for raw_split, output_split in RAW_TO_OUTPUT_SPLIT.items():
        raw_df = load_raw_split(ms_root, city, raw_split)
        meta_df = apply_gid_city_scope(raw_df, city, gid_map)
        meta_df = apply_category_mapping(meta_df, category_map)
        meta_df = fill_latlon(meta_df)

        time_df = compute_time_fields(meta_df, city)
        traj_df = time_df[["trail_id", "user_id", "poi_gid", "day_of_week", "month", "time_slot"]]
        save_traj_txt(traj_out_root / "massive_steps" / output_split / f"{city}_{output_split}.txt", traj_df, id_mode)

        meta_frames.append(meta_df)
        time_frames.append(time_df)

    all_meta_df = pd.concat(meta_frames, ignore_index=True)
    poi_feat_df = build_city_poi_feature_df(city, all_meta_df, time_frames, cat_vocab)
    location_feature_root.mkdir(parents=True, exist_ok=True)
    poi_feat_df.to_pickle(location_feature_root / f"{city}_poi_feat_df.pkl")
    print(f"[DONE] preprocessed city={city}")


def hash_normalized_traj_file(path: Path) -> Tuple[int, str]:
    line_count = 0
    digest = hashlib.sha256()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 3:
                raise RuntimeError(f"Malformed trajectory line in {path}: {line[:160]}")
            traj_id, user_id, seq = parts
            poi_only = ";".join(token.split(",")[0] for token in seq.split(";") if token)
            digest.update(f"{traj_id} {user_id} {poi_only}\n".encode("utf-8"))
            line_count += 1
    return line_count, digest.hexdigest()


def compare_poi_feature_df_non_time(left_path: Path, right_path: Path) -> Dict[str, Any]:
    left = read_pickle_compat(left_path)
    right = read_pickle_compat(right_path)
    if left.shape != right.shape or list(left.columns) != list(right.columns):
        return {
            "match": False,
            "generated_rows": len(left),
            "reference_rows": len(right),
            "reason": "shape or columns mismatch",
        }

    scalar_cols = ["poi_gid", "poi_vid", "cat_name", "name", "grid_x", "grid_y", "cat_id"]
    for col in scalar_cols:
        if not left[col].equals(right[col]):
            return {
                "match": False,
                "generated_rows": len(left),
                "reference_rows": len(right),
                "reason": f"scalar mismatch: {col}",
            }

    for col in ["lat", "lon"]:
        if not np.allclose(left[col].to_numpy(), right[col].to_numpy(), atol=1e-8, rtol=0.0, equal_nan=True):
            return {
                "match": False,
                "generated_rows": len(left),
                "reference_rows": len(right),
                "reason": f"float mismatch: {col}",
            }

    for col in ["pos_enu", "cat_area_poi_r100", "cat_area_poi_r300", "cat_area_poi_r1000"]:
        left_arr = np.stack(left[col].to_numpy())
        right_arr = np.stack(right[col].to_numpy())
        if col == "pos_enu":
            ok = np.allclose(left_arr, right_arr, atol=1e-8, rtol=0.0, equal_nan=True)
        else:
            ok = np.array_equal(left_arr, right_arr)
        if not ok:
            return {
                "match": False,
                "generated_rows": len(left),
                "reference_rows": len(right),
                "reason": f"array mismatch: {col}",
            }

    return {"match": True, "generated_rows": len(left), "reference_rows": len(right)}


def verify_against_reference(
    cities: List[str],
    traj_out_root: Path,
    location_feature_root: Path,
    reference_traj_root: Path,
    reference_location_feature_root: Path,
) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "global": {
            "cat_vocab": load_json(location_feature_root / "cat_vocab.json") == load_json(reference_location_feature_root / "cat_vocab.json"),
        },
        "cities": {},
    }

    for city in cities:
        city_report: Dict[str, Any] = {"traj": {}}
        for split in ["train", "val", "test"]:
            generated_path = traj_out_root / "massive_steps" / split / f"{city}_{split}.txt"
            reference_path = reference_traj_root / split / f"{city}_{split}.txt"
            generated_lines, generated_hash = hash_normalized_traj_file(generated_path)
            reference_lines, reference_hash = hash_normalized_traj_file(reference_path)
            city_report["traj"][split] = {
                "match": generated_lines == reference_lines and generated_hash == reference_hash,
                "generated_lines": generated_lines,
                "reference_lines": reference_lines,
            }

        city_report["poi_feat_df_non_time"] = compare_poi_feature_df_non_time(
            location_feature_root / f"{city}_poi_feat_df.pkl",
            reference_location_feature_root / f"{city}_poi_feat_df.pkl",
        )
        summary["cities"][city] = city_report

    return summary


def main() -> None:
    args = parse_args()
    cities = resolve_cities(args)
    ms_root = Path(args.massive_steps_path)
    traj_out_root = Path(args.traj_out_root)
    location_feature_root = Path(args.location_feature_root)
    reference_location_feature_root = Path(args.reference_location_feature_root)
    reference_traj_root = Path(args.reference_traj_root)

    mapping_csv = find_mapping_csv(ms_root)
    category_map = read_category_map(mapping_csv)
    seed_gid_map = load_reference_gid_map(reference_location_feature_root)
    gid_map = build_gid_map(ms_root, cities, seed_gid_map)
    seed_cat_vocab = load_reference_cat_vocab(reference_location_feature_root)
    cat_vocab = build_cat_vocab(ms_root, cities, category_map, seed_cat_vocab)
    save_cat_vocab(cat_vocab, location_feature_root)

    print("=== Preprocessing ===")
    print(f"massive_steps_root: {ms_root}")
    print(f"traj_out_root     : {traj_out_root}")
    print(f"location_feature  : {location_feature_root}")
    print(f"cities            : {cities}")
    print("====================")

    for city in cities:
        process_city(
            city=city,
            ms_root=ms_root,
            traj_out_root=traj_out_root,
            location_feature_root=location_feature_root,
            category_map=category_map,
            gid_map=gid_map,
            cat_vocab=cat_vocab,
            id_mode=args.id_mode,
        )

    if args.verify_against_reference:
        summary = verify_against_reference(
            cities=cities,
            traj_out_root=traj_out_root,
            location_feature_root=location_feature_root,
            reference_traj_root=reference_traj_root,
            reference_location_feature_root=reference_location_feature_root,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        global_ok = all(summary["global"].values())
        city_ok = all(
            all(split_info["match"] for split_info in city_info["traj"].values())
            and city_info["poi_feat_df_non_time"]["match"]
            for city_info in summary["cities"].values()
        )
        if not (global_ok and city_ok):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
