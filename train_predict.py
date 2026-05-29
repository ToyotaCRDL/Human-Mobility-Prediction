from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader

from dataloader import get_dataloader
from model_predict import PredictModel
from utility import (
    delete_model_files,
    gaussian_label_smoothing,
    hard_negative_softmax_rank_loss,
    init_csv_train,
    output_csv_train,
)

# Train one shared model and validate each city immediately after its local training pass.
torch.autograd.set_detect_anomaly(True)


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

    for key in ['traj_root', 'poi_dir', 'work_dir', 'cache_dir']:
        if key not in cfg['paths']:
            raise KeyError(f'[config] missing key: paths.{key}')

    for key in ['cities', 'T', 'split_train', 'split_val']:
        if key not in cfg['data']:
            raise KeyError(f'[config] missing key: data.{key}')

    for key in ['d_model', 'nhead', 'nlayers', 'dropout']:
        if key not in cfg['model']:
            raise KeyError(f'[config] missing key: model.{key}')

    for key in ['epochs', 'lr', 'weight_decay', 'device', 'seed', 'batch_size']:
        if key not in cfg['train']:
            raise KeyError(f'[config] missing key: train.{key}')

    cfg['train']['topk'] = cfg['train'].get('topk', [10, 100, 1000])
    cfg['model']['d_time_proj'] = cfg['model'].get('d_time_proj', 64)

    paths = cfg['paths']
    paths['traj_root'] = str(Path(paths['traj_root']).resolve())
    paths['poi_dir'] = str(Path(paths['poi_dir']).resolve())
    paths['work_dir'] = str(Path(paths['work_dir']).resolve())

    return cfg


# Recover the coordinate slice so relative-position features can reuse the POI table layout.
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


# Define the revisit target as whether the ground-truth next POI already appears in the visible history.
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
    work_dir = paths['work_dir']
    cache_dir = paths['cache_dir']

    if args.batch != '':
        file_id = Path(args.config).stem
        work_dir = args.batch + '/' + file_id
        print('work_dir:' + work_dir)

    cities = list(data['cities'])
    T = int(data['T'])
    split_tr = data['split_train']
    split_va = data['split_val']

    epochs = int(train['epochs'])
    lr = float(train['lr'])
    weight_decay = float(train['weight_decay'])
    device_name = str(train['device'])
    seed = int(train['seed'])
    batch_size = int(train['batch_size'])
    num_workers = int(train.get('num_workers', 0))
    early_stopping_patience = int(train.get('early_stopping_patience', 10))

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

    csv_path = Path(work_dir) / 'val_metrics_predict.csv'
    init_csv_train(csv_path, cities)
    device = torch.device(device_name if (device_name == 'cpu' or torch.cuda.is_available()) else 'cpu')

    poi_feat_opt = model_cfg.get(
        'poi_feat_opt',
        ['cat_id', 'east', 'north', 'cat_area_poi_r300', 'cat_area_poi_r1000', 'time_hist'],
    )

    # Use the train split as validation history, while training itself stays on the train split only.
    loaders_train: Dict[str, DataLoader] = {
        city: get_dataloader(
            traj_root,
            poi_dir,
            city,
            split_tr,
            T,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            poi_feat_opt=poi_feat_opt,
            cache_root=cache_dir,
        )
        for city in cities
    }
    loaders_val: Dict[str, DataLoader] = {
        city: get_dataloader(
            traj_root,
            poi_dir,
            city,
            split_va,
            T,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            hist_split=split_tr,
            poi_feat_opt=poi_feat_opt,
            cache_root=cache_dir,
        )
        for city in cities
    }

    poi_feat_dim = list(loaders_train.values())[0].dataset.poi_feat_class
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

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_top1 = 0.0
    best_top5 = 0.0
    city_best_top1 = {city: 0.0 for city in cities}
    city_best_top5 = {city: 0.0 for city in cities}
    city_best_last_updated_epoch = {city: 0 for city in cities}
    city_val_count_ref = {city: 0 for city in cities}

    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

    # Reuse the same validation path for single-city checks and weighted summaries.
    def run_validation(eval_cities: List[str]) -> dict:
        model.eval()
        val_total_loss = 0.0
        n_val = 0
        correct_top1 = 0
        correct_top5 = 0
        city_correct_top1 = {city: 0 for city in eval_cities}
        city_correct_top5 = {city: 0 for city in eval_cities}
        city_val_count = {city: 0 for city in eval_cities}

        with torch.no_grad():
            for city in eval_cities:
                print(city + '... validation')
                loader = loaders_val[city]
                poi_feat_city = loader.dataset.poi_table_tensor.to(device)

                for batch in loader:
                    seq_time_oh = batch['seq_time_oh']
                    seq_pid_local = batch['seq_pid_local']
                    seq_mask_past = batch['seq_mask_past']
                    seq_mask_cur = batch['seq_mask_cur']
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

                    valid_target = target_idx != -1
                    if not valid_target.any():
                        continue

                    logits, time_slot_pred, cat_slot_pred, revisit_logits = model(
                        seq_time_oh=seq_time_oh.to(device),
                        seq_pid_local=seq_pid_local.to(device),
                        seq_mask_past=seq_mask_past.to(device),
                        seq_mask_cur=seq_mask_cur.to(device),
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

                    top_k = min(100, logits.shape[1] - 1)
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
                            seq_pid_local=seq_pid_local.to(device),
                            seq_mask_past=seq_mask_past.to(device),
                            seq_mask_cur=seq_mask_cur.to(device),
                            poi_gt=poi_gt,
                        )
                        if revisit_logits is None:
                            raise RuntimeError('flag_revisit_aux=1 but model returned revisit_logits=None')
                        loss_revisit = F.binary_cross_entropy_with_logits(
                            revisit_logits[valid_target].float(),
                            revisit_label[valid_target].float(),
                        )
                        loss = loss + revisit_loss_weight * loss_revisit

                    if flag_timepred:
                        if time_slot_pred is None:
                            raise RuntimeError('flag_timepred=1 but model returned time_slot_pred=None')
                        soft_time_labels = gaussian_label_smoothing(time_slot_gt[valid_target], sigma=1.2)
                        time_log_probs = F.log_softmax(time_slot_pred[valid_target], dim=-1)
                        loss_time = -(soft_time_labels * time_log_probs).sum(dim=1).mean()
                        loss = loss + 0.1 * loss_time

                    if flag_catpred:
                        if cat_slot_pred is None:
                            raise RuntimeError('flag_catpred=1 but model returned cat_slot_pred=None')
                        cat_labels = F.one_hot(cat_gt[valid_target], num_classes=160)
                        cat_log_probs = F.log_softmax(cat_slot_pred[valid_target], dim=-1)
                        loss_cat = -(cat_labels * cat_log_probs).sum(dim=1).mean()
                        loss = loss + 0.1 * loss_cat

                    batch_size_cur = int(valid_target.sum().item())
                    val_total_loss += loss.item() * batch_size_cur
                    n_val += batch_size_cur

                    top1_pred = logits[valid_target].argmax(dim=1)
                    correct_top1 += (top1_pred == target_idx[valid_target]).sum().item()

                    match_top5 = torch.zeros(batch_size_cur, dtype=torch.bool, device=device)
                    topk_limit = min(5, logits[valid_target].size(1))
                    if topk_limit >= 1:
                        topk_indices = logits[valid_target].topk(topk_limit, dim=1).indices
                        match_top5 = (topk_indices == target_idx[valid_target].unsqueeze(1)).any(dim=1)
                        correct_top5 += match_top5.sum().item()

                    city_correct_top1[city] += (top1_pred == target_idx[valid_target]).sum().item()
                    city_correct_top5[city] += match_top5.sum().item()
                    city_val_count[city] += batch_size_cur

        val_loss = val_total_loss / max(1, n_val)
        val_top1 = correct_top1 / max(1, n_val)
        val_top5 = correct_top5 / max(1, n_val)
        city_top1 = {city: city_correct_top1[city] / max(1, city_val_count[city]) for city in eval_cities}
        city_top5 = {city: city_correct_top5[city] / max(1, city_val_count[city]) for city in eval_cities}

        return {
            'val_loss': val_loss,
            'val_top1': val_top1,
            'val_top5': val_top5,
            'city_top1': city_top1,
            'city_top5': city_top5,
            'city_val_count': city_val_count,
        }

    # For each epoch, train cities sequentially, validate them immediately, and then update checkpoints.
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_total = 0
        city_top1_immediate = {city: 0.0 for city in cities}
        city_top5_immediate = {city: 0.0 for city in cities}
        city_val_count_immediate = {city: 0 for city in cities}
        val_loss_total_immediate = 0.0
        val_count_total_immediate = 0
        val_correct_top1_immediate = 0.0
        val_correct_top5_immediate = 0.0

        for city in cities:
            model.train()
            print(city + '... train')
            loader = loaders_train[city]
            poi_feat_city = loader.dataset.poi_table_tensor.to(device)

            for batch in loader:
                seq_time_oh = batch['seq_time_oh']
                seq_pid_local = batch['seq_pid_local']
                seq_mask_past = batch['seq_mask_past']
                seq_mask_cur = batch['seq_mask_cur']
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

                valid_target = target_idx != -1
                if not valid_target.any():
                    continue

                logits, time_slot_pred, cat_slot_pred, revisit_logits = model(
                    seq_time_oh=seq_time_oh.to(device),
                    seq_pid_local=seq_pid_local.to(device),
                    seq_mask_past=seq_mask_past.to(device),
                    seq_mask_cur=seq_mask_cur.to(device),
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

                top_k = min(100, logits.shape[1] - 1)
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
                        seq_pid_local=seq_pid_local.to(device),
                        seq_mask_past=seq_mask_past.to(device),
                        seq_mask_cur=seq_mask_cur.to(device),
                        poi_gt=poi_gt,
                    )
                    if revisit_logits is None:
                        raise RuntimeError('flag_revisit_aux=1 but model returned revisit_logits=None')
                    loss_revisit = F.binary_cross_entropy_with_logits(
                        revisit_logits[valid_target].float(),
                        revisit_label[valid_target].float(),
                    )
                    loss = loss + revisit_loss_weight * loss_revisit

                if flag_timepred:
                    if time_slot_pred is None:
                        raise RuntimeError('flag_timepred=1 but model returned time_slot_pred=None')
                    soft_time_labels = gaussian_label_smoothing(time_slot_gt[valid_target], sigma=1.2)
                    time_log_probs = F.log_softmax(time_slot_pred[valid_target], dim=-1)
                    loss_time = -(soft_time_labels * time_log_probs).sum(dim=1).mean()
                    loss = loss + 0.1 * loss_time

                if flag_catpred:
                    if cat_slot_pred is None:
                        raise RuntimeError('flag_catpred=1 but model returned cat_slot_pred=None')
                    cat_labels = F.one_hot(cat_gt[valid_target], num_classes=160)
                    cat_log_probs = F.log_softmax(cat_slot_pred[valid_target], dim=-1)
                    loss_cat = -(cat_labels * cat_log_probs).sum(dim=1).mean()
                    loss = loss + 0.1 * loss_cat

                optimizer.zero_grad()
                loss.backward()

                for name, param in model.named_parameters():
                    if param.grad is not None and not torch.isfinite(param.grad).all():
                        raise RuntimeError(f'grad NaN/Inf at {name}')
                optimizer.step()

                batch_size_cur = int(valid_target.sum().item())
                total_loss += loss.item() * batch_size_cur
                n_total += batch_size_cur

            city_val_result = run_validation([city])
            city_val_top1 = city_val_result['city_top1'][city]
            city_val_top5 = city_val_result['city_top5'][city]
            city_n = city_val_result['city_val_count'][city]
            city_top1_immediate[city] = city_val_top1
            city_top5_immediate[city] = city_val_top5
            city_val_count_immediate[city] = city_n
            val_loss_total_immediate += city_val_result['val_loss'] * city_n
            val_count_total_immediate += city_n
            val_correct_top1_immediate += city_val_top1 * city_n
            val_correct_top5_immediate += city_val_top5 * city_n
            if city_n > 0:
                city_val_count_ref[city] = city_n
            print(
                f'[Epoch {epoch:03d}] {city} '
                f'val_top1={city_val_top1:.4f} '
                f'val_top5={city_val_top5:.4f}'
            )

            if city_val_top1 > city_best_top1[city]:
                city_best_top1[city] = city_val_top1
                city_best_last_updated_epoch[city] = epoch
                delete_model_files(models_dir, f'model_predict_{city}_top1_*.pt')
                save_path_city_top1 = models_dir / f'model_predict_{city}_top1_{epoch}.pt'
                torch.save(model.state_dict(), save_path_city_top1)
                print(
                    f'  -> {city} best top1 updated: {city_best_top1[city]:.4f}, '
                    f'saved to {save_path_city_top1.name}'
                )
            else:
                city_best_top1[city] = max(city_best_top1[city], city_val_top1)

            city_best_top5[city] = max(city_best_top5[city], city_val_top5)

        train_loss = total_loss / max(1, n_total)
        val_loss = val_loss_total_immediate / max(1, val_count_total_immediate)
        val_top1 = val_correct_top1_immediate / max(1, val_count_total_immediate)
        val_top5 = val_correct_top5_immediate / max(1, val_count_total_immediate)

        print(
            f'[Epoch {epoch:03d}] '
            f'train_loss={train_loss:.4f} '
            f'val_loss={val_loss:.4f} '
            f'val_top1={val_top1:.4f} '
            f'val_top5={val_top5:.4f}'
        )

        output_csv_train(
            csv_path=csv_path,
            epoch=epoch,
            train_loss=float(train_loss),
            val_loss=float(val_loss),
            val_top1=float(val_top1),
            val_top5=float(val_top5),
            city_top1=city_top1_immediate,
            city_top5=city_top5_immediate,
        )

        # Track global best checkpoints with the weighted average of each city's best metric.
        total_city_weight = sum(city_val_count_ref.values())
        weighted_city_best_top1 = sum(city_best_top1[city] * city_val_count_ref[city] for city in cities) / max(1, total_city_weight)
        weighted_city_best_top5 = sum(city_best_top5[city] * city_val_count_ref[city] for city in cities) / max(1, total_city_weight)

        if weighted_city_best_top1 > best_top1:
            best_top1 = weighted_city_best_top1
            delete_model_files(models_dir, 'model_predict_top1_*.pt')
            save_path_top1 = models_dir / f'model_predict_top1_{epoch}.pt'
            torch.save(model.state_dict(), save_path_top1)
            print(f'  -> best top1 updated: {best_top1:.4f}, saved to {save_path_top1.name}')

        if weighted_city_best_top5 > best_top5:
            best_top5 = weighted_city_best_top5
            delete_model_files(models_dir, 'model_predict_top5_*.pt')
            save_path_top5 = models_dir / f'model_predict_top5_{epoch}.pt'
            torch.save(model.state_dict(), save_path_top5)
            print(f'  -> best top5 updated: {best_top5:.4f}, saved to {save_path_top5.name}')

        # Base early stopping on the last epoch that improved each city's top1 checkpoint.
        city_epochs_since_best_update = {
            city: epoch - city_best_last_updated_epoch[city] for city in cities
        }
        if all(gap >= early_stopping_patience for gap in city_epochs_since_best_update.values()):
            print(
                'Early stopping: no city best checkpoint was updated for '
                f'{early_stopping_patience} epochs. '
                f'epochs_since_update={city_epochs_since_best_update}'
            )
            break


if __name__ == '__main__':
    main()
