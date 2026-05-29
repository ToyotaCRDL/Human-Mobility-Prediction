from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataloader import get_dataloader
from model_predict import PredictModel
from utility import (
    gaussian_label_smoothing,
    hard_negative_softmax_rank_loss,
    init_csv_test,
    init_detail_csv_test,
    output_csv_test,
    output_detail_csv_test,
)

# Evaluate cached candidate sets with shared or city-specific checkpoints and write aggregate and detailed reports.
def load_config_strict(path: str) -> dict:
    import yaml

    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f'config not found: {path}')
    with config_path.open('r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    for section in ['paths', 'data', 'model', 'train']:
        if section not in cfg:
            raise KeyError(f'[config] missing section: {section}')

    for key in ['traj_root', 'poi_dir', 'work_dir', 'cache_dir', 'model_predict']:
        if key not in cfg['paths']:
            raise KeyError(f'[config] missing key: paths.{key}')

    for key in ['cities', 'T', 'split_train', 'split_test']:
        if key not in cfg['data']:
            raise KeyError(f'[config] missing key: data.{key}')

    for key in ['d_model', 'nhead', 'nlayers', 'dropout']:
        if key not in cfg['model']:
            raise KeyError(f'[config] missing key: model.{key}')

    for key in ['device', 'seed', 'batch_size']:
        if key not in cfg['train']:
            raise KeyError(f'[config] missing key: train.{key}')

    cfg['model']['d_time_proj'] = cfg['model'].get('d_time_proj', 64)

    paths = cfg['paths']
    paths['traj_root'] = str(Path(paths['traj_root']).resolve())
    paths['poi_dir'] = str(Path(paths['poi_dir']).resolve())
    paths['work_dir'] = str(Path(paths['work_dir']).resolve())

    return cfg


# Recover the coordinate slice so evaluation can enable the same relative-position branch as training.
def infer_coord_slice(poi_feat_opt, poi_feat_dim) -> Tuple[Optional[int], Optional[int]]:
    feat_names = list(poi_feat_opt)
    feat_dims = [int(d) for d in poi_feat_dim]

    offset = 0
    for i, (name, dim) in enumerate(zip(feat_names, feat_dims)):
        lname = str(name).lower()
        if lname in {'pos_enu', 'pos_xy', 'xy', 'coord', 'coords'} and dim >= 2:
            return offset, offset + 2
        if lname == 'east' and dim == 1:
            next_is_north = (
                i + 1 < len(feat_names)
                and str(feat_names[i + 1]).lower() == 'north'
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


def validate_supported_route(model_cfg: dict) -> None:
    for name in ['use_llm', 'use_revisit_only']:
        if int(model_cfg.get(name, 0)) != 0:
            raise ValueError(f'unsupported config route in MOXEL_organize: model.{name} must be 0')


def resolve_work_dir(base_work_dir: str, batch_dir: str, config_path: str) -> str:
    if batch_dir == '':
        return base_work_dir
    return str((Path(batch_dir) / Path(config_path).stem).resolve())


def resolve_test_benchtype(data_cfg: dict) -> str:
    use_test_sthgcn_filter = int(data_cfg.get('use_test_sthgcn_filter', 1))
    if use_test_sthgcn_filter not in (0, 1):
        raise ValueError('data.use_test_sthgcn_filter must be 0 or 1')
    return 'sthgcn' if use_test_sthgcn_filter == 1 else 'default'


def checkpoint_epoch(path: Path) -> int:
    try:
        return int(path.stem.rsplit('_', 1)[1])
    except (IndexError, ValueError):
        return -1


def find_latest_checkpoint(models_dir: Path, pattern: str) -> Optional[Path]:
    matches = list(models_dir.glob(pattern))
    if len(matches) == 0:
        return None
    return max(matches, key=lambda path: (checkpoint_epoch(path), path.name))


# Prefer the city-specific best top1 checkpoint when it exists, otherwise fall back to the shared top1 checkpoint.
def resolve_checkpoint_path_for_city(models_dir: Path, city: str, config_model_name: str) -> Path:
    city_checkpoint = find_latest_checkpoint(models_dir, f'model_predict_{city}_top1_*.pt')
    if city_checkpoint is not None:
        return city_checkpoint

    configured_checkpoint = models_dir / config_model_name
    if configured_checkpoint.exists():
        return configured_checkpoint

    shared_checkpoint = find_latest_checkpoint(models_dir, 'model_predict_top1_*.pt')
    if shared_checkpoint is not None:
        return shared_checkpoint

    raise FileNotFoundError(
        'checkpoint not found for ' + city + ': expected one of ' +
        f"{models_dir / ('model_predict_' + city + '_top1_*.pt')}, " +
        f"{configured_checkpoint}, or {models_dir / 'model_predict_top1_*.pt'}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=str, default='config.yaml')
    ap.add_argument('--batch', type=str, default='')
    args = ap.parse_args()

    cfg = load_config_strict(args.config)
    paths = cfg['paths']
    data = cfg['data']
    train = cfg['train']
    model_cfg = cfg['model']
    validate_supported_route(model_cfg)

    traj_root = paths['traj_root']
    poi_dir = paths['poi_dir']
    work_dir = resolve_work_dir(paths['work_dir'], args.batch, args.config)
    cache_dir = paths['cache_dir']

    if args.batch != '':
        print('work_dir:' + work_dir)

    cities = list(data['cities'])
    T = int(data['T'])
    split_tr = data['split_train']
    split_ts = data['split_test']
    test_benchtype = resolve_test_benchtype(data)

    device_name = str(train['device'])
    seed = int(train['seed'])
    batch_size = int(train['batch_size'])
    num_workers = int(train.get('num_workers', 0))

    flag_poihistid = int(model_cfg.get('use_poi_hist_id', 1))
    flag_neighbor = int(model_cfg.get('use_neighbor', 1))
    flag_timepred = int(model_cfg.get('use_timepred', 1))
    flag_catpred = int(model_cfg.get('use_catpred', 1))
    flag_revisit_aux = int(model_cfg.get('use_revisit_aux', 0))
    flag_relative_pos_from_last_poi = int(model_cfg.get('use_relative_pos_from_last_poi', 0))
    revisit_loss_weight = float(model_cfg.get('revisit_loss_weight', 0.1))

    torch.manual_seed(seed)

    print('=== Paths ===')
    print(f'traj_root: {traj_root}')
    print(f'poi_dir  : {poi_dir}')
    print(f'work_dir : {work_dir}')
    print(f'cities   : {cities}')
    print('============')

    Path(work_dir).mkdir(parents=True, exist_ok=True)
    models_dir = Path(work_dir) / 'models'
    models_dir.mkdir(parents=True, exist_ok=True)
    Path(cache_dir).mkdir(parents=True, exist_ok=True)

    csv_path = Path(work_dir) / 'test_metrics_predict.csv'
    init_csv_test(csv_path, cities)
    csv_path_detail = Path(work_dir) / 'test_predictions_detail.csv'
    init_detail_csv_test(csv_path_detail)
    device = torch.device(device_name if (device_name == 'cpu' or torch.cuda.is_available()) else 'cpu')

    poi_feat_opt = model_cfg.get(
        'poi_feat_opt',
        ['cat_id', 'east', 'north', 'cat_area_poi_r300', 'cat_area_poi_r1000', 'time_hist'],
    )

    # Use the train split as test history and make the benchmark filter configurable from the data section.
    loaders_test: Dict[str, DataLoader] = {
        city: get_dataloader(
            traj_root,
            poi_dir,
            city,
            split_ts,
            T,
            batch_size=1,
            shuffle=False,
            num_workers=num_workers,
            filter_opt_revisit='all',
            filter_opt_benchtype=test_benchtype,
            hist_split=split_tr,
            poi_feat_opt=poi_feat_opt,
            cache_root=cache_dir,
        )
        for city in cities
    }

    poi_feat_dim = list(loaders_test.values())[0].dataset.poi_feat_class
    coord_start, coord_end = infer_coord_slice(poi_feat_opt, poi_feat_dim)
    if flag_relative_pos_from_last_poi and (coord_start is None or coord_end is None):
        raise ValueError(
            f'use_relative_pos_from_last_poi=1 but coordinate feature was not found in '
            f'poi_feat_opt={poi_feat_opt} with poi_feat_dim={list(map(int, poi_feat_dim))}'
        )

    id_sizes = []
    for feat in poi_feat_opt:
        if feat == 'cat_id':
            id_sizes.append(160)
        if feat == 'poi_gid':
            id_sizes.append(500000)

    model = PredictModel(
        d_time=48 + 7 + 12,
        d_time_proj=int(model_cfg.get('d_time_proj', 64)),
        poi_feat_dim=poi_feat_dim,
        ID_sizes=id_sizes,
        d_user_poi=T,
        d_model=int(model_cfg['d_model']),
        nhead=int(model_cfg['nhead']),
        nlayers=int(model_cfg['nlayers']),
        dropout=float(model_cfg['dropout']),
        flag_poihistid=flag_poihistid,
        flag_neighbor=flag_neighbor,
        flag_timepred=flag_timepred,
        flag_catpred=flag_catpred,
        flag_revisit_aux=flag_revisit_aux,
        flag_relative_pos_from_last_poi=flag_relative_pos_from_last_poi,
        coord_start=coord_start,
        coord_end=coord_end,
    ).to(device)

    loaded_ckpt_path: Optional[Path] = None

    city_correct_top1 = {city: 0 for city in cities}
    city_correct_top5 = {city: 0 for city in cities}
    city_val_count = {city: 0 for city in cities}

    val_total_loss = 0.0
    n_val = 0
    correct_top1 = 0
    correct_top5 = 0

    # Keep aggregate metrics and per-sample reports in sync within a single evaluation pass.
    with torch.no_grad():
        for city in cities:
            ckpt_path = resolve_checkpoint_path_for_city(models_dir, city, paths['model_predict'])
            if loaded_ckpt_path != ckpt_path:
                print(f'loading checkpoint for {city}: {ckpt_path.name}')
                state = torch.load(str(ckpt_path), map_location=device)
                model.load_state_dict(state, strict=True)
                model.eval()
                loaded_ckpt_path = ckpt_path

            loader = loaders_test[city]
            poi_feat_city = loader.dataset.poi_table_tensor.to(device)

            for batch in loader:
                seq_time_oh = batch['seq_time_oh'].to(device)
                seq_pid_local = batch['seq_pid_local'].to(device)
                seq_mask_past = batch['seq_mask_past'].to(device)
                seq_mask_cur = batch['seq_mask_cur'].to(device)
                poi_gt = batch['poi_gt'].to(device)
                time_slot_gt = batch['time_slot_gt'][:, :48].to(device)
                cat_gt = batch['cat_gt'].to(device)
                candidate_ids = batch['candidate_ids'].to(device)
                candidate_mask = batch['candidate_mask'].to(device)
                feat_poihistid_user_past = batch['feat_poihistid_user_past'].to(device)
                feat_poihistid_user_cur = batch['feat_poihistid_user_cur'].to(device)
                feat_neighbor_user_past = batch['feat_neighbor_user_past'].to(device)
                feat_neighbor_user_cur = batch['feat_neighbor_user_cur'].to(device)
                feat_poihistid_cand_past = batch['feat_poihistid_cand_past'].to(device)
                feat_poihistid_cand_cur = batch['feat_poihistid_cand_cur'].to(device)
                feat_neighbor_cand = batch['feat_neighbor_cand'].to(device)
                target_idx = batch['target_idx'].to(device)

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
                loss = torch.zeros((), device=device)
                if valid_target.any():
                    top_k = min(20, logits.shape[1] - 1)
                    loss = hard_negative_softmax_rank_loss(
                        logits=logits[valid_target],
                        target_idx=target_idx[valid_target],
                        candidate_mask=candidate_mask[valid_target],
                        top_k=top_k,
                        margin=0.0,
                        temperature=1.0,
                    )

                if flag_revisit_aux:
                    revisit_label = build_revisit_label(
                        seq_pid_local=seq_pid_local,
                        seq_mask_past=seq_mask_past,
                        seq_mask_cur=seq_mask_cur,
                        poi_gt=poi_gt,
                    )
                    if revisit_logits is None:
                        raise RuntimeError('flag_revisit_aux=1 but model returned revisit_logits=None')
                    if valid_target.any():
                        loss_revisit = F.binary_cross_entropy_with_logits(
                            revisit_logits[valid_target].float(),
                            revisit_label[valid_target].float(),
                        )
                        loss = loss + revisit_loss_weight * loss_revisit

                if flag_timepred and valid_target.any():
                    if time_slot_pred is None:
                        raise RuntimeError('flag_timepred=1 but model returned time_slot_pred=None')
                    soft_time_labels = gaussian_label_smoothing(time_slot_gt[valid_target], sigma=1.2)
                    time_log_probs = F.log_softmax(time_slot_pred[valid_target], dim=-1)
                    loss_time = -(soft_time_labels * time_log_probs).sum(dim=1).mean()
                    loss = loss + 0.1 * loss_time

                if flag_catpred and valid_target.any():
                    if cat_slot_pred is None:
                        raise RuntimeError('flag_catpred=1 but model returned cat_slot_pred=None')
                    cat_labels = F.one_hot(cat_gt[valid_target], num_classes=160)
                    cat_log_probs = F.log_softmax(cat_slot_pred[valid_target], dim=-1)
                    loss_cat = -(cat_labels * cat_log_probs).sum(dim=1).mean()
                    loss = loss + 0.1 * loss_cat

                batch_size_cur = seq_time_oh.size(0)
                val_total_loss += loss.item() * batch_size_cur
                n_val += batch_size_cur

                top1_pred = logits.argmax(dim=1)
                correct_top1 += ((top1_pred == target_idx) & valid_target).sum().item()

                match_top5 = torch.zeros_like(valid_target, dtype=torch.bool)
                topk_limit = min(5, logits.size(1))
                if topk_limit >= 1:
                    topk_indices = logits.topk(topk_limit, dim=1).indices
                    match_top5 = valid_target & (topk_indices == target_idx.unsqueeze(1)).any(dim=1)
                    correct_top5 += match_top5.sum().item()

                city_correct_top1[city] += ((top1_pred == target_idx) & valid_target).sum().item()
                city_correct_top5[city] += match_top5.sum().item()
                city_val_count[city] += batch_size_cur

                output_detail_csv_test(
                    csv_path=csv_path_detail,
                    city=city,
                    B=seq_time_oh.size(0),
                    candidate_ids=candidate_ids,
                    target_idx=target_idx,
                    logits=logits,
                    seq_pid_local=seq_pid_local,
                    poi_gt=poi_gt,
                    seq_mask_past=seq_mask_past,
                    seq_mask_cur=seq_mask_cur,
                    user_id=batch['user_id'],
                    traj_id_org=batch['traj_id_org'],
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


if __name__ == '__main__':
    main()
