from __future__ import annotations

import csv
import glob
import math
import os
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union
from xml.sax.saxutils import escape as xml_escape

import numpy as np
import torch


# Throttle progress callbacks so cache builds do not print every item.
def _progress_step(total: int) -> int:
    return max(int(total) // 100, 1)


def _maybe_report_progress(progress_callback, done: int, total: int, step: int) -> None:
    if progress_callback is None:
        return
    if done >= total or done % step == 0:
        progress_callback(done, total)


# Build a three-layer sparse transition graph from one city's train trajectories.
def get_poi_connection_city(
    u_data,
    T,
    cache_path="",
    progress_callback: Optional[Callable[[int, int], None]] = None,
):
    """
    Returns:
      {
        "V": int,
        "layers": [
          {"row_ptr": LongTensor[V+1], "col": LongTensor[E], "val": LongTensor[E]},
          {"row_ptr": LongTensor[V+1], "col": LongTensor[E], "val": LongTensor[E]},
          {"row_ptr": LongTensor[V+1], "col": LongTensor[E], "val": LongTensor[E]},
        ],
      }
    """
    layer_counters = [defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)]
    max_pid = -1

    user_ids = list(u_data.keys())
    total_users = max(len(user_ids), 1)
    report_step = _progress_step(total_users)
    if progress_callback is not None:
        progress_callback(0, total_users)

    for user_index, uid in enumerate(user_ids, 1):
        seq = u_data[uid]["seq_pid_local"]
        tid = u_data[uid]["traj_id"]
        n = len(seq)
        if n < 2:
            _maybe_report_progress(progress_callback, user_index, total_users, report_step)
            continue

        keep = [True] * n
        for i in range(n):
            if i == n - 1 or tid[i] != tid[i + 1]:
                keep[i] = False

        kept_idx = [i for i, flag in enumerate(keep) if flag]
        if len(kept_idx) < 2:
            _maybe_report_progress(progress_callback, user_index, total_users, report_step)
            continue

        traj_to_indices = {}
        for i in kept_idx:
            traj_to_indices.setdefault(tid[i], []).append(i)

        for i in kept_idx:
            max_pid = max(max_pid, int(seq[i]))

        for i in kept_idx:
            p = int(seq[i])

            if i < n - 1 and keep[i] and keep[i + 1] and tid[i] == tid[i + 1]:
                q = int(seq[i + 1])
                layer_counters[0][p][q] += 1
                max_pid = max(max_pid, q)

            for j in traj_to_indices.get(tid[i], []):
                if j == i:
                    continue
                layer_counters[1][p][int(seq[j])] += 1

            for j in kept_idx:
                if j == i:
                    continue
                layer_counters[2][p][int(seq[j])] += 1

        _maybe_report_progress(progress_callback, user_index, total_users, report_step)

    v_size = max_pid + 1 if max_pid >= 0 else 0

    def counters_to_csr(counters_pid: Dict[int, Counter], size: int) -> Dict[str, torch.Tensor]:
        row_ptr = torch.zeros(size + 1, dtype=torch.long)
        cols: List[int] = []
        vals: List[int] = []
        nnz = 0
        for pid in range(size):
            ctr = counters_pid.get(pid)
            if ctr:
                items = list(ctr.items())
                items.sort(key=lambda x: x[0])
                for q, count in items:
                    cols.append(int(q))
                    vals.append(int(count))
                nnz += len(items)
            row_ptr[pid + 1] = nnz
        if nnz == 0:
            col = torch.empty((0,), dtype=torch.long)
            val = torch.empty((0,), dtype=torch.long)
        else:
            col = torch.tensor(cols, dtype=torch.long)
            val = torch.tensor(vals, dtype=torch.long)
        return {"row_ptr": row_ptr, "col": col, "val": val}

    poi_connection_city = {
        "V": v_size,
        "layers": [
            counters_to_csr(layer_counters[0], v_size),
            counters_to_csr(layer_counters[1], v_size),
            counters_to_csr(layer_counters[2], v_size),
        ],
    }

    if cache_path != "":
        print(f"Saving poi_connection_city cache to {cache_path}")
        torch.save(poi_connection_city, cache_path)

    return poi_connection_city


def dicts_to_padded_tensors(
    per_batch_results: List[Dict[int, torch.Tensor]],
    pad_pid: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz = len(per_batch_results)
    nmax = max((len(d) for d in per_batch_results), default=0)

    neigh_pid = torch.full((bsz, nmax), pad_pid, dtype=torch.int64)
    neigh_cnt = torch.zeros((bsz, nmax, 3), dtype=torch.int64)

    for b, data in enumerate(per_batch_results):
        if not data:
            continue
        items = list(data.items())
        items.sort(key=lambda x: x[0])
        for i, (pid, cnt) in enumerate(items):
            neigh_pid[b, i] = int(pid)
            neigh_cnt[b, i, :] = cnt.to(torch.int64)

    return neigh_pid, neigh_cnt


# Query the shared transition graph for each sample to collect per-POI neighbor counts.
def get_poi_connection_batch(
    seq_pid_local: torch.Tensor,
    seq_mask_past: torch.Tensor,
    seq_mask_cur: torch.Tensor,
    poi_connection_city: Dict,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if seq_pid_local.ndim != 2:
        raise ValueError("seq_pid_local must be 2D (B, L)")

    if seq_pid_local.is_cuda:
        seq_pid_local = seq_pid_local.cpu()
    if seq_mask_past.is_cuda:
        seq_mask_past = seq_mask_past.cpu()
    if seq_mask_cur.is_cuda:
        seq_mask_cur = seq_mask_cur.cpu()

    bsz, _ = seq_pid_local.shape
    past = seq_mask_past.bool()
    cur = seq_mask_cur.bool()
    valid = past | cur

    v_size = int(poi_connection_city.get("V", 0))
    layers = poi_connection_city["layers"]

    per_batch_results: List[Dict[int, torch.Tensor]] = []

    for b in range(bsz):
        result: Dict[int, torch.Tensor] = {}
        valid_idx = torch.nonzero(valid[b], as_tuple=False).flatten()
        if valid_idx.numel() == 0:
            per_batch_results.append(result)
            continue

        last_idx = int(valid_idx.max().item())
        for t in valid_idx.tolist():
            p = int(seq_pid_local[b, t].item())
            if p < 0 or p >= v_size:
                continue

            if t == last_idx:
                layers_to_use = (0, 1, 2)
            elif bool(cur[b, t].item()):
                layers_to_use = (1, 2)
            else:
                layers_to_use = (2,)

            for layer in layers_to_use:
                row_ptr = layers[layer]["row_ptr"]
                col = layers[layer]["col"]
                val = layers[layer]["val"]

                start = int(row_ptr[p].item())
                end = int(row_ptr[p + 1].item())
                if end <= start:
                    continue

                neighs = col[start:end]
                cnts = val[start:end]
                for k in range(neighs.numel()):
                    q = int(neighs[k].item())
                    c = int(cnts[k].item())
                    if q not in result:
                        result[q] = torch.zeros(3, dtype=torch.int64)
                    result[q][layer] += c

        per_batch_results.append(result)

    return dicts_to_padded_tensors(per_batch_results)


def delete_model_files(target_dir, model_name):
    pattern = os.path.join(target_dir, model_name)
    files = glob.glob(pattern)

    if not files:
        print(f"No matching files were found: {target_dir}")
        return

    for file_path in files:
        try:
            os.remove(file_path)
        except Exception as exc:
            print(f"Failed to delete {os.path.basename(file_path)} - reason: {exc}")


def gaussian_label_smoothing(target_slots, n_class=48, sigma=1.2):
    device = target_slots.device
    if target_slots.dim() == 2:
        mu = target_slots.argmax(dim=-1).float().view(-1, 1)
    else:
        mu = target_slots.float().view(-1, 1)

    x = torch.arange(n_class, device=device).float().view(1, -1)
    diff = x - mu
    diff = torch.where(diff > n_class / 2, diff - n_class, diff)
    diff = torch.where(diff < -n_class / 2, diff + n_class, diff)

    dist = torch.exp(-(diff ** 2) / (2 * (sigma ** 2)))
    return dist / (dist.sum(dim=1, keepdim=True) + 1e-10)


# Build history candidates by keeping recent unique POIs first and falling back to a dummy candidate when needed.
def build_candidates_from_history(
    seq_pid_local: List[torch.Tensor],
    mask_cur: List[torch.Tensor],
    mask_past: List[torch.Tensor],
    max_candidates: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if not (len(seq_pid_local) == len(mask_cur) == len(mask_past)):
        raise ValueError("seq_pid_local, mask_cur, mask_past must have same length")

    bsz = len(seq_pid_local)
    if bsz == 0:
        raise ValueError("empty batch")

    device = seq_pid_local[0].device
    pad_id = -1
    hist_ids = torch.full((bsz, max_candidates), pad_id, dtype=torch.long, device=device)
    hist_mask = torch.zeros((bsz, max_candidates), dtype=torch.bool, device=device)

    for b in range(bsz):
        pid = seq_pid_local[b]
        mask = (mask_cur[b].bool() | mask_past[b].bool()).to(device=pid.device)

        if pid.ndim != 1 or mask.ndim != 1 or pid.shape[0] != mask.shape[0]:
            raise ValueError(f"each pid/mask must be [T] and same length, got {pid.shape} and {mask.shape}")

        hist = pid[mask]
        if hist.numel() == 0:
            hist_ids[b, 0] = 0
            hist_mask[b, 0] = True
            continue

        seen = set()
        count = 0
        for x in reversed(hist):
            value = int(x.item())
            if value <= 0 or value in seen:
                continue
            seen.add(value)
            hist_ids[b, count] = value
            hist_mask[b, count] = True
            count += 1
            if count >= max_candidates:
                break

        if count == 0:
            hist_ids[b, 0] = 0
            hist_mask[b, 0] = True

    return hist_ids, hist_mask


# Build neighbor candidates by aggregating graph counts across layers and keeping the strongest POIs.
def build_candidates_from_neighbors(
    neigh_pid: List[torch.Tensor],
    neigh_cnt: List[torch.Tensor],
    max_candidates: int = 500,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz = len(neigh_pid)
    pad_id = -1

    out_ids = torch.full((bsz, max_candidates), pad_id, dtype=torch.long)
    out_mask = torch.zeros((bsz, max_candidates), dtype=torch.bool)

    total_items = max(bsz, 1)
    report_step = _progress_step(total_items)
    if progress_callback is not None:
        progress_callback(0, total_items)

    for b in range(bsz):
        pid = neigh_pid[b].detach().cpu().numpy()
        cnt = neigh_cnt[b].detach().cpu().numpy()

        mask = pid > 0
        if not mask.any():
            out_ids[b, 0] = 0
            out_mask[b, 0] = True
            _maybe_report_progress(progress_callback, b + 1, total_items, report_step)
            continue

        pid = pid[mask].astype(np.int64, copy=False)
        cnt = cnt[mask].astype(np.int64, copy=False)

        uniq, inv = np.unique(pid, return_inverse=True)
        agg = np.zeros((uniq.size, 3), dtype=np.int64)
        np.add.at(agg, inv, cnt)

        order = np.lexsort((uniq, -agg[:, 2], -agg[:, 1], -agg[:, 0]))
        uniq = uniq[order]

        limit = min(uniq.size, max_candidates)
        out_ids[b, :limit] = torch.from_numpy(uniq[:limit])
        out_mask[b, :limit] = True

        _maybe_report_progress(progress_callback, b + 1, total_items, report_step)

    return out_ids, out_mask


def build_poi_neighbor_table_grid(
    poi_pos_city: torch.Tensor,
    r: float,
    cell: float,
    max_nearest: int,
    include_self: bool = True,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    poi = poi_pos_city.detach().cpu().numpy().astype(np.float64, copy=False)
    v_size = poi.shape[0]
    pad_id = -1

    neigh_ids = torch.full((v_size, max_nearest), pad_id, dtype=torch.long)
    neigh_mask = torch.zeros((v_size, max_nearest), dtype=torch.bool)

    cx = np.floor(poi[:, 0] / cell).astype(np.int32)
    cy = np.floor(poi[:, 1] / cell).astype(np.int32)

    grid: Dict[Tuple[int, int], List[int]] = {}
    for i in range(v_size):
        key = (int(cx[i]), int(cy[i]))
        grid.setdefault(key, []).append(i)

    radius = int(math.ceil(r / cell))
    r2 = float(r) * float(r)

    total_items = max(v_size, 1)
    report_step = _progress_step(total_items)
    if progress_callback is not None:
        progress_callback(0, total_items)

    for i in range(v_size):
        cxi, cyi = int(cx[i]), int(cy[i])
        candidates: List[int] = []
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                cell_items = grid.get((cxi + dx, cyi + dy))
                if cell_items:
                    candidates.extend(cell_items)

        if not candidates:
            neigh_ids[i, 0] = 0
            neigh_mask[i, 0] = True
            _maybe_report_progress(progress_callback, i + 1, total_items, report_step)
            continue

        cand = np.asarray(candidates, dtype=np.int32)
        dx = poi[cand, 0] - poi[i, 0]
        dy = poi[cand, 1] - poi[i, 1]
        d2 = dx * dx + dy * dy

        inside = d2 <= r2
        cand = cand[inside]
        d2 = d2[inside]

        if not include_self:
            keep = cand != i
            cand = cand[keep]
            d2 = d2[keep]

        if cand.size == 0:
            neigh_ids[i, 0] = 0
            neigh_mask[i, 0] = True
            _maybe_report_progress(progress_callback, i + 1, total_items, report_step)
            continue

        order = np.argsort(d2)
        cand = cand[order]
        limit = min(cand.size, max_nearest)
        neigh_ids[i, :limit] = torch.from_numpy(cand[:limit].astype(np.int64))
        neigh_mask[i, :limit] = True

        _maybe_report_progress(progress_callback, i + 1, total_items, report_step)

    return neigh_ids, neigh_mask


# Build nearest candidates from the cached POI-to-POI table keyed by the city coordinate tensor.
def build_candidates_from_nearest(
    seq_pid_local: List[torch.Tensor],
    poi_pos_city: torch.Tensor,
    r: float = 500.0,
    max_candidates: int = 2000,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if r <= 0:
        raise ValueError(f"r must be positive, got {r}")
    if max_candidates <= 0:
        raise ValueError(f"max_nearest must be positive, got {max_candidates}")

    bsz = len(seq_pid_local)
    pad_id = -1
    nrst_ids = torch.full((bsz, max_candidates), pad_id, dtype=torch.long)
    nrst_mask = torch.zeros((bsz, max_candidates), dtype=torch.bool)

    cell = 100.0
    include_self = True

    cache = getattr(build_candidates_from_nearest, "_cache", None)
    if cache is None:
        cache = {}
        setattr(build_candidates_from_nearest, "_cache", cache)

    poi_cpu = poi_pos_city.detach().cpu()
    v_size = poi_cpu.shape[0]
    storage_id = poi_cpu.untyped_storage().data_ptr()
    key = (storage_id, tuple(poi_cpu.shape), float(r), float(cell), int(max_candidates), bool(include_self))

    total_work = max(bsz, 1)
    phase_offset = 0
    batch_report_step = _progress_step(max(bsz, 1))
    if progress_callback is not None:
        progress_callback(0, total_work)

    if key in cache:
        poi_neigh_ids, poi_neigh_mask = cache[key]
    else:
        total_work = max(v_size + bsz, 1)

        def _table_progress(done: int, total: int) -> None:
            if progress_callback is not None:
                progress_callback(done, total_work)

        poi_neigh_ids, poi_neigh_mask = build_poi_neighbor_table_grid(
            poi_cpu,
            r=r,
            cell=cell,
            max_nearest=max_candidates,
            include_self=include_self,
            progress_callback=_table_progress,
        )
        cache[key] = (poi_neigh_ids, poi_neigh_mask)
        phase_offset = v_size

    for b in range(bsz):
        last_pid = int(seq_pid_local[b][-1].detach().cpu().item())
        if last_pid < 0 or last_pid >= v_size:
            last_pid = 0
        nrst_ids[b] = poi_neigh_ids[last_pid]
        nrst_mask[b] = poi_neigh_mask[last_pid]
        if not nrst_mask[b].any():
            nrst_ids[b, 0] = 0
            nrst_mask[b, 0] = True

        if progress_callback is not None:
            done_value = phase_offset + b + 1
            if b + 1 >= bsz or (b + 1) % batch_report_step == 0:
                progress_callback(done_value, total_work)

    return nrst_ids, nrst_mask


def merge_candidates(
    ids1: torch.Tensor,
    mask1: torch.Tensor,
    ids2: torch.Tensor,
    mask2: torch.Tensor,
    return_groups: bool = True,
    pad_id: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor, List[List[int]]]:
    if ids1.ndim != 2 or ids2.ndim != 2:
        raise ValueError("ids1/ids2 must be [B,K]")
    if mask1.shape != ids1.shape or mask2.shape != ids2.shape:
        raise ValueError("mask must match ids shape")
    if ids1.shape[0] != ids2.shape[0]:
        raise ValueError("batch size mismatch")

    device = ids1.device
    bsz = ids1.shape[0]
    uniq_list: List[torch.Tensor] = []
    max_len = 0

    ids1_long = ids1.long()
    ids2_long = ids2.long()
    mask1_bool = mask1.bool()
    mask2_bool = mask2.bool()

    for b in range(bsz):
        v1 = ids1_long[b][mask1_bool[b]]
        v2 = ids2_long[b][mask2_bool[b]]
        merged = torch.cat([v1, v2], dim=0)
        merged = merged[(merged != pad_id) & (merged > 0)]

        if merged.numel() == 0:
            merged = torch.tensor([0], dtype=torch.long, device=device)

        uniq = torch.unique(merged)
        uniq_list.append(uniq)
        max_len = max(max_len, uniq.numel())

    candidate_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    candidate_mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)

    for b in range(bsz):
        uniq = uniq_list[b]
        limit = uniq.numel()
        candidate_ids[b, :limit] = uniq
        candidate_mask[b, :limit] = True

    if return_groups:
        groups = [candidate_ids[b][candidate_mask[b]].tolist() for b in range(bsz)]
    else:
        groups = []

    return candidate_ids, candidate_mask, groups


def build_targets_from_groups(
    poi_gt: List[torch.Tensor],
    groups: List[List[int]],
) -> torch.Tensor:
    bsz = len(poi_gt)
    if bsz != len(groups):
        raise ValueError("poi_gt and groups must have same length")

    device = poi_gt[0].device if bsz > 0 else torch.device("cpu")
    target_idx = torch.empty(bsz, dtype=torch.long, device=device)

    for b in range(bsz):
        gt = int(poi_gt[b].detach().cpu().item())
        try:
            target_idx[b] = groups[b].index(gt)
        except ValueError:
            target_idx[b] = -1

    return target_idx


def gather_cnt_for_input_pid(
    neigh_pid: List[torch.Tensor],
    neigh_cnt: List[torch.Tensor],
    input_pid: List[torch.Tensor],
    input_mask: List[torch.Tensor],
    input_mask2: Optional[List[torch.Tensor]] = None,
    pad_id: int = -1,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> List[torch.Tensor]:
    bsz = len(neigh_pid)
    if not (len(neigh_cnt) == len(input_pid) == len(input_mask) == bsz):
        raise ValueError("all inputs must have same length")
    if input_mask2 is not None and len(input_mask2) != bsz:
        raise ValueError("input_mask2 must have same length as others")

    out_list = []
    total_items = max(bsz, 1)
    report_step = _progress_step(total_items)
    if progress_callback is not None:
        progress_callback(0, total_items)
    for b in range(bsz):
        mask = input_mask[b].bool()
        if input_mask2 is not None:
            mask = mask | input_mask2[b].bool()

        pid_map: Dict[int, torch.Tensor] = {}
        for i in range(neigh_pid[b].shape[0]):
            pid = int(neigh_pid[b][i].item())
            if pid <= 0 or pid == pad_id:
                continue
            cnt = neigh_cnt[b][i].to(torch.float32)
            if pid in pid_map:
                pid_map[pid] += cnt
            else:
                pid_map[pid] = cnt.clone()

        length = input_pid[b].shape[0]
        out = torch.zeros((length, 3), dtype=torch.float32)
        for i in range(length):
            if not mask[i]:
                continue
            pid = int(input_pid[b][i].item())
            if pid in pid_map:
                out[i] = pid_map[pid]

        out_list.append(out)

        _maybe_report_progress(progress_callback, b + 1, total_items, report_step)

    return out_list


def normalize_neighbor_feature_list(
    feat_list: List[torch.Tensor],
    mask_list: Optional[List[torch.Tensor]] = None,
    alpha: float = 1000.0,
    eps: float = 1e-6,
) -> List[torch.Tensor]:
    out_list = []
    use_mask = mask_list is not None

    if use_mask and len(mask_list) != len(feat_list):
        raise ValueError("mask_list must have same length as feat_list")

    for i, feat in enumerate(feat_list):
        out = feat.to(torch.float32).clone()
        if out.ndim != 2 or out.shape[1] != 3:
            raise ValueError(f"each feature tensor must be [K,3], got {tuple(out.shape)}")

        if use_mask:
            valid = mask_list[i].bool().to(device=out.device)
            if valid.ndim != 1 or valid.shape[0] != out.shape[0]:
                raise ValueError("each mask must be [K] and match feature length")
        else:
            valid = torch.ones(out.shape[0], dtype=torch.bool, device=out.device)

        if valid.any():
            denom = out[valid].sum(dim=0, keepdim=True)
            out[valid] = out[valid] / (denom + eps)
            out[valid] = torch.log1p(alpha * out[valid])
        out[~valid] = 0.0
        out_list.append(out)

    return out_list


# Precompute visit-count features for user tokens and candidate tokens in one pass.
def build_poihistid_features_init(
    seq_pid_local: List[torch.Tensor],
    seq_mask_past: List[torch.Tensor],
    seq_mask_cur: List[torch.Tensor],
    candidate_ids: Union[torch.Tensor, List[torch.Tensor]],
    candidate_mask: Union[torch.Tensor, List[torch.Tensor]],
    n_city: Optional[int] = None,
    pad_id: int = -1,
    out_dtype: torch.dtype = torch.uint8,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = len(seq_pid_local)
    if not (len(seq_mask_past) == len(seq_mask_cur) == bsz) or bsz == 0:
        raise ValueError("seq_pid_local/seq_mask_past/seq_mask_cur must have same non-zero length")

    pid_bt = torch.stack([x.detach().cpu().long() for x in seq_pid_local], dim=0)
    mp_bt = torch.stack([m.detach().cpu().bool() for m in seq_mask_past], dim=0)
    mc_bt = torch.stack([m.detach().cpu().bool() for m in seq_mask_cur], dim=0)
    _, seq_len = pid_bt.shape

    if isinstance(candidate_ids, list):
        cand_bt = torch.stack([c.detach().cpu().long() for c in candidate_ids], dim=0)
    else:
        cand_bt = candidate_ids.detach().cpu().long()

    if isinstance(candidate_mask, list):
        cm_bt = torch.stack([m.detach().cpu().bool() for m in candidate_mask], dim=0)
    else:
        cm_bt = candidate_mask.detach().cpu().bool()

    if cand_bt.ndim != 2 or cm_bt.shape != cand_bt.shape:
        raise ValueError("candidate_ids/mask must be [B,L] (or list that stacks to it)")
    if cand_bt.shape[0] != bsz:
        raise ValueError("candidate batch size mismatch")

    _, cand_len = cand_bt.shape
    if n_city is None:
        max_pid = int(pid_bt.clamp_min(0).max().item()) if pid_bt.numel() else 0
        max_cand = int(cand_bt.clamp_min(0).max().item()) if cand_bt.numel() else 0
        n_city = max(max_pid, max_cand) + 1

    feat_user_past = torch.zeros((bsz, seq_len, 1), dtype=out_dtype)
    feat_user_cur = torch.zeros((bsz, seq_len, 1), dtype=out_dtype)
    feat_cand_past = torch.zeros((bsz, cand_len, 1), dtype=out_dtype)
    feat_cand_cur = torch.zeros((bsz, cand_len, 1), dtype=out_dtype)

    pid_safe = pid_bt.clamp(0, n_city - 1)
    cand_safe = cand_bt.clamp(0, n_city - 1)

    total_items = max(bsz, 1)
    report_step = _progress_step(total_items)
    if progress_callback is not None:
        progress_callback(0, total_items)

    for b in range(bsz):
        pid_b = pid_safe[b]

        past_mask = mp_bt[b]
        past_cnt = torch.bincount(pid_b[past_mask], minlength=n_city)
        feat_user_past[b, :, 0] = past_cnt[pid_b].to(out_dtype) * past_mask.to(out_dtype)
        feat_cand_past[b, :, 0] = past_cnt[cand_safe[b]].to(out_dtype) * cm_bt[b].to(out_dtype)

        cur_mask = mc_bt[b]
        cur_cnt = torch.bincount(pid_b[cur_mask], minlength=n_city)
        feat_user_cur[b, :, 0] = cur_cnt[pid_b].to(out_dtype) * cur_mask.to(out_dtype)
        feat_cand_cur[b, :, 0] = cur_cnt[cand_safe[b]].to(out_dtype) * cm_bt[b].to(out_dtype)

        _maybe_report_progress(progress_callback, b + 1, total_items, report_step)

    return feat_user_past, feat_user_cur, feat_cand_past, feat_cand_cur


# Compute the loss against the positive candidate and a capped set of hard negatives from the same list.
def hard_negative_softmax_rank_loss(
    logits: torch.Tensor,
    target_idx: torch.Tensor,
    candidate_mask: torch.Tensor,
    top_k: int = 255,
    margin: float = 0.0,
    temperature: float = 1.0,
):
    device = logits.device
    bsz, _ = logits.shape

    masked_logits = logits.masked_fill(~candidate_mask, -1e9)
    batch_idx = torch.arange(bsz, device=device)
    pos_logits = masked_logits[batch_idx, target_idx].unsqueeze(1)

    neg_logits_all = masked_logits.clone()
    neg_logits_all[batch_idx, target_idx] = -1e10
    topk_neg_logits, _ = torch.topk(neg_logits_all, top_k, dim=1)

    combined_logits = torch.cat([pos_logits - margin, topk_neg_logits], dim=1)
    probs = torch.softmax(combined_logits / temperature, dim=1)
    pos_prob = probs[batch_idx, torch.zeros(bsz, dtype=torch.long, device=device)]
    return -torch.log(pos_prob.clamp_min(1e-9)).mean()


# Keep metric CSV files append-only and deterministic across runs.
def init_csv_train(csv_path: str, cities: List[str]):
    if os.path.exists(csv_path):
        os.remove(csv_path)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["epoch", "train_loss", "val_loss", "val_top1", "val_top5"]
        for city in cities:
            header.append(f"{city}_top1")
            header.append(f"{city}_top5")
        writer.writerow(header)


def output_csv_train(
    csv_path: Path,
    epoch: int,
    train_loss: float,
    val_loss: float,
    val_top1: float,
    val_top5: float,
    city_top1: Dict[str, float],
    city_top5: Dict[str, float],
):
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        row = [epoch, train_loss, val_loss, val_top1, val_top5]
        for city in city_top1:
            row.append(city_top1[city])
            row.append(city_top5[city])
        writer.writerow(row)


def init_csv_test(csv_path: str, cities: List[str]):
    if os.path.exists(csv_path):
        os.remove(csv_path)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["All_top1", "All_top5"]
        for city in cities:
            header.append(f"{city}_top1")
            header.append(f"{city}_top5")
        writer.writerow(header)


def init_grouped_csv_test(csv_path: Path, cities: List[str]):
    if os.path.exists(csv_path):
        os.remove(csv_path)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["subset", "All_top1", "All_top5"]
        for city in cities:
            header.append(f"{city}_top1")
            header.append(f"{city}_top5")
        writer.writerow(header)


def output_csv_test(
    csv_path: Path,
    val_top1: float,
    val_top5: float,
    city_top1: Dict[str, float],
    city_top5: Dict[str, float],
):
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        row = [val_top1, val_top5]
        for city in city_top1:
            row.append(city_top1[city])
            row.append(city_top5[city])
        writer.writerow(row)


def output_grouped_csv_test(
    csv_path: Path,
    subset: str,
    val_top1: float,
    val_top5: float,
    city_top1: Dict[str, float],
    city_top5: Dict[str, float],
):
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        row = [subset, val_top1, val_top5]
        for city in city_top1:
            row.append(city_top1[city])
            row.append(city_top5[city])
        writer.writerow(row)


def init_detail_csv_test(csv_path: Path, extra_fieldnames: Optional[List[str]] = None):
    if os.path.exists(csv_path):
        os.remove(csv_path)

    fieldnames = [
        "city",
        "user_id",
        "traj_id_org",
        "poi_history",
        "pred_top1",
        "pred_top5",
        "gt_poi",
        "is_top1_correct",
        "is_top5_contains",
        "gt_revisit",
        "pred_revisit",
    ]
    if extra_fieldnames:
        fieldnames += list(extra_fieldnames)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()


def _detail_extra_value(value: Any, b: int, batch_size: int):
    if torch.is_tensor(value):
        value = value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)) and len(value) == batch_size:
        return value[b]
    return value


def output_detail_csv_test(
    csv_path: Path,
    city: str,
    B: int,
    candidate_ids: torch.Tensor,
    target_idx: torch.Tensor,
    logits: torch.Tensor,
    seq_pid_local: torch.Tensor,
    poi_gt: torch.Tensor,
    seq_mask_past: torch.Tensor,
    seq_mask_cur: torch.Tensor,
    user_id: torch.Tensor,
    traj_id_org,
    extra_columns: Optional[Dict[str, Any]] = None,
):
    ranking = torch.sort(logits, descending=True)[1]
    top5_local_idx = ranking[:, :5].detach().cpu()
    gt_pois = poi_gt.detach().cpu().tolist()

    pred_top5_ids = []
    for b in range(B):
        local_ids = candidate_ids[b, top5_local_idx[b]]
        pred_top5_ids.append(local_ids.tolist())

    histories = []
    revisit_gt = []
    revisit_pred = []
    for b in range(B):
        past_pids = seq_pid_local[b][seq_mask_past[b]].detach().cpu().tolist()
        cur_pids = seq_pid_local[b][seq_mask_cur[b]].detach().cpu().tolist()
        history = past_pids + cur_pids
        histories.append("|".join(map(str, history)))
        revisit_gt.append(int(gt_pois[b] in history))
        revisit_pred.append(int(pred_top5_ids[b][0] in history))

    if isinstance(traj_id_org, torch.Tensor):
        traj_ids = traj_id_org.detach().cpu().tolist()
    else:
        traj_ids = list(traj_id_org)

    user_ids = user_id.detach().cpu().tolist()

    fieldnames = [
        "city",
        "user_id",
        "traj_id_org",
        "poi_history",
        "pred_top1",
        "pred_top5",
        "gt_poi",
        "is_top1_correct",
        "is_top5_contains",
        "gt_revisit",
        "pred_revisit",
    ]
    if extra_columns:
        fieldnames += list(extra_columns.keys())

    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        for b in range(B):
            pred1 = pred_top5_ids[b][0]
            pred5 = pred_top5_ids[b]
            gt = gt_pois[b]
            row = {
                "city": city,
                "user_id": user_ids[b],
                "traj_id_org": traj_ids[b],
                "poi_history": histories[b],
                "pred_top1": pred1,
                "pred_top5": "|".join(map(str, pred5)),
                "gt_poi": gt,
                "is_top1_correct": int(pred1 == gt),
                "is_top5_contains": int(gt in pred5),
                "gt_revisit": revisit_gt[b],
                "pred_revisit": revisit_pred[b],
            }
            if extra_columns:
                for key, value in extra_columns.items():
                    row[key] = _detail_extra_value(value, b, B)
            writer.writerow(row)


def _xlsx_col_name(idx: int) -> str:
    name = ""
    idx += 1
    while idx:
        idx, rem = divmod(idx - 1, 26)
        name = chr(65 + rem) + name
    return name


def _xlsx_cell(value: Any, row_idx: int, col_idx: int) -> str:
    ref = f"{_xlsx_col_name(col_idx)}{row_idx}"
    if value is None:
        value = ""
    if isinstance(value, np.integer):
        value = int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(value, float) and not np.isfinite(value):
            value = ""
        else:
            return f'<c r="{ref}"><v>{value}</v></c>'
    text = xml_escape(str(value))
    return f'<c r="{ref}" t="inlineStr"><is><t>{text}</t></is></c>'


def _xlsx_sheet_xml(rows: List[Dict[str, Any]], headers: List[str]) -> str:
    xml_rows = []
    header_cells = "".join(_xlsx_cell(h, 1, c) for c, h in enumerate(headers))
    xml_rows.append(f'<row r="1">{header_cells}</row>')
    for row_idx, row in enumerate(rows, start=2):
        cells = "".join(_xlsx_cell(row.get(h, ""), row_idx, c) for c, h in enumerate(headers))
        xml_rows.append(f'<row r="{row_idx}">{cells}</row>')
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheetData>'
        + "".join(xml_rows)
        + '</sheetData></worksheet>'
    )


def _sanitize_sheet_name(name: str, used: Set[str]) -> str:
    cleaned = "".join("_" if ch in "[]:*?/\\" else ch for ch in str(name)).strip() or "sheet"
    cleaned = cleaned[:31]
    base = cleaned
    idx = 1
    while cleaned in used:
        suffix = f"_{idx}"
        cleaned = (base[: 31 - len(suffix)] + suffix) or f"sheet_{idx}"
        idx += 1
    used.add(cleaned)
    return cleaned


def write_xlsx_sheets(xlsx_path: Path, sheets: Dict[str, List[Dict[str, Any]]]):
    if os.path.exists(xlsx_path):
        os.remove(xlsx_path)

    used_names: Set[str] = set()
    sheet_items = []
    for raw_name, rows in sheets.items():
        sheet_name = _sanitize_sheet_name(raw_name, used_names)
        headers: List[str] = []
        for row in rows:
            for key in row.keys():
                if key not in headers:
                    headers.append(key)
        sheet_items.append((sheet_name, rows, headers))

    content_types = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
        '<Default Extension="xml" ContentType="application/xml"/>',
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>',
    ]
    for i in range(1, len(sheet_items) + 1):
        content_types.append(
            f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        )
    content_types.append('</Types>')

    workbook_sheets = []
    workbook_rels = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
    ]
    for i, (name, _, _) in enumerate(sheet_items, start=1):
        workbook_sheets.append(f'<sheet name="{xml_escape(name)}" sheetId="{i}" r:id="rId{i}"/>')
        workbook_rels.append(
            f'<Relationship Id="rId{i}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{i}.xml"/>'
        )
    workbook_rels.append(
        f'<Relationship Id="rId{len(sheet_items) + 1}" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
        'Target="styles.xml"/>'
    )
    workbook_rels.append('</Relationships>')

    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets>' + ''.join(workbook_sheets) + '</sheets></workbook>'
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        '</Relationships>'
    )
    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="1"><font><sz val="11"/><name val="Calibri"/></font></fonts>'
        '<fills count="1"><fill><patternFill patternType="none"/></fill></fills>'
        '<borders count="1"><border/></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/></cellXfs>'
        '</styleSheet>'
    )

    with zipfile.ZipFile(xlsx_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "".join(content_types))
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", "".join(workbook_rels))
        zf.writestr("xl/styles.xml", styles_xml)
        for i, (_, rows, headers) in enumerate(sheet_items, start=1):
            zf.writestr(f"xl/worksheets/sheet{i}.xml", _xlsx_sheet_xml(rows, headers))
