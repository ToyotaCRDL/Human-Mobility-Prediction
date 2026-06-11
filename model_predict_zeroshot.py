from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch

from model_predict import PredictModel, get_poi_feat


def _count_indexed_modules(state_dict: Dict[str, torch.Tensor], prefix: str) -> int:
    indices = set()
    for key in state_dict:
        if not key.startswith(prefix):
            continue
        suffix = key[len(prefix):]
        idx = suffix.split('.', 1)[0]
        if idx.isdigit():
            indices.add(int(idx))
    return len(indices)


def _align_poi_feat_opt(poi_feat_opt: Sequence[str], expected_count: int) -> Tuple[List[str], List[str]]:
    feats = list(poi_feat_opt)
    if len(feats) == expected_count:
        return feats, []
    dropped: List[str] = []
    for optional_feat in ['time_hist']:
        while len(feats) > expected_count and optional_feat in feats:
            feats.remove(optional_feat)
            dropped.append(optional_feat)
    if len(feats) > expected_count:
        dropped.extend(feats[expected_count:])
        feats = feats[:expected_count]
    if len(feats) != expected_count:
        raise RuntimeError(
            f'checkpoint expects {expected_count} POI features but config resolved to {len(feats)}: {list(poi_feat_opt)}'
        )
    return feats, dropped


def infer_zeroshot_model_settings(
    state_dict: Dict[str, torch.Tensor],
    poi_feat_opt: Sequence[str],
    model_cfg: Dict,
) -> Dict:
    state = state_dict.get('state_dict', state_dict)
    has_timepred = int(
        any(k.startswith('time_predictor.') for k in state) or 'time_gate_proj.weight' in state
    )
    has_catpred = int(any(k.startswith('cat_predictor.') for k in state))
    has_neighbor = int(any(k.startswith('neighbor_feat_encoder_') for k in state))
    has_revisit_aux = int(any(k.startswith('revisit_predictor.') for k in state))
    has_poihistid = int(any(k.startswith('poihistid_feat_encoder_') for k in state))

    expected_poi_feat_count = (
        _count_indexed_modules(state, 'poi_feat_encoder.embed_layers.')
        + _count_indexed_modules(state, 'poi_feat_encoder.mlp_layers.')
    )
    if expected_poi_feat_count <= 0:
        raise RuntimeError('failed to infer checkpoint POI feature count from state_dict')

    resolved_poi_feat_opt, dropped_feats = _align_poi_feat_opt(poi_feat_opt, expected_poi_feat_count)

    messages: List[str] = []
    if dropped_feats:
        messages.append(
            'checkpoint compatibility: dropped POI features not present during training: '
            + ', '.join(dropped_feats)
        )

    desired_flags = {
        'use_poi_hist_id': has_poihistid,
        'use_neighbor': has_neighbor,
        'use_timepred': has_timepred,
        'use_catpred': has_catpred,
        'use_revisit_aux': has_revisit_aux,
    }
    for key, value in desired_flags.items():
        current = int(model_cfg.get(key, value))
        if current != value:
            messages.append(f'checkpoint compatibility: overriding {key} from {current} to {value}')

    return {
        'state_dict': state,
        'poi_feat_opt': resolved_poi_feat_opt,
        'use_poi_hist_id': has_poihistid,
        'use_neighbor': has_neighbor,
        'use_timepred': has_timepred,
        'use_catpred': has_catpred,
        'use_revisit_aux': has_revisit_aux,
        'messages': messages,
    }


class PredictModelZeroShot(PredictModel):
    def _encode_poi_feature_batch(self, raw_feat: torch.Tensor) -> torch.Tensor:
        orig_shape = raw_feat.shape
        enc = self.poi_feat_encoder(raw_feat.reshape(-1, orig_shape[-1]))
        return enc.reshape(*orig_shape[:-1], enc.shape[-1])

    def _get_anchor_xy(self, raw_poi_feat_city, seq_pid_local, seq_mask_all):
        if self.coord_start is None or self.coord_end is None:
            return None
        bsz, steps = seq_pid_local.shape
        device = seq_pid_local.device
        lengths = seq_mask_all.long().sum(dim=1)
        if (lengths <= 0).any():
            raise RuntimeError('each sample must have at least one valid POI to build relative coordinates')
        pos = torch.arange(steps, device=device).unsqueeze(0).expand(bsz, steps)
        last_pos = (pos * seq_mask_all.long()).argmax(dim=1)
        anchor_pid = seq_pid_local.gather(1, last_pos.unsqueeze(1)).squeeze(1).clamp_min(0)
        return raw_poi_feat_city[anchor_pid, self.coord_start:self.coord_end]

    def _apply_relative_position(self, raw_feat, anchor_xy):
        out = raw_feat.clone()
        out[..., self.coord_start:self.coord_end] = out[..., self.coord_start:self.coord_end] - anchor_xy.unsqueeze(1)
        return out

    def _encode_aux_feature(self, feature: torch.Tensor, encoder: torch.nn.Module) -> torch.Tensor:
        orig_shape = feature.shape
        feature = feature.float().reshape(-1, orig_shape[-1])
        encoded = encoder(feature)
        return encoded.reshape(*orig_shape[:-1], encoded.shape[-1])

    def forward(
        self,
        seq_time_oh: torch.Tensor,
        seq_pid_local: torch.Tensor,
        seq_mask_past: torch.Tensor,
        seq_mask_cur: torch.Tensor,
        poi_feat_city: torch.Tensor,
        candidate_ids: torch.Tensor,
        candidate_mask: torch.Tensor,
        feat_poihistid_user_past: torch.Tensor,
        feat_poihistid_user_cur: torch.Tensor,
        feat_neighbor_user_past: torch.Tensor,
        feat_neighbor_user_cur: torch.Tensor,
        feat_poihistid_cand_past: torch.Tensor,
        feat_poihistid_cand_cur: torch.Tensor,
        feat_neighbor_cand: torch.Tensor,
        target_time_oh: torch.Tensor = None,
        pred_llm: torch.Tensor = None,
        mask_llm: torch.Tensor = None,
    ) -> torch.Tensor:
        del target_time_oh
        device = seq_time_oh.device
        B, _T, _d_time = seq_time_oh.shape
        B2, L_max = candidate_ids.shape
        assert B == B2, 'batch size mismatch between seq and candidate_ids'

        raw_poi_feat_city = poi_feat_city
        cand_ids_clamped = candidate_ids.clamp_min(0)

        seq_poi_feat_enc = None
        if self.flag_relative_pos_from_last_poi and self.coord_start is not None and self.coord_end is not None:
            seq_mask_all = seq_mask_past.bool() | seq_mask_cur.bool()
            anchor_xy = self._get_anchor_xy(raw_poi_feat_city, seq_pid_local, seq_mask_all)

            seq_raw = get_poi_feat(raw_poi_feat_city, seq_pid_local, seq_mask_all)
            seq_raw = self._apply_relative_position(seq_raw, anchor_xy)
            seq_poi_feat_enc = self._encode_poi_feature_batch(seq_raw)

            cand_raw = raw_poi_feat_city[cand_ids_clamped]
            cand_raw = self._apply_relative_position(cand_raw, anchor_xy)
            cand_emb = self._encode_poi_feature_batch(cand_raw)
            poi_feat_city_enc = None
        else:
            poi_feat_city_enc = self.poi_feat_encoder(raw_poi_feat_city)
            cand_emb = poi_feat_city_enc[cand_ids_clamped]

        if self.flag_poihistid:
            feat_user_cur = feat_poihistid_user_cur
            feat_user_past = feat_poihistid_user_past
        else:
            feat_user_cur = None
            feat_user_past = None

        if self.flag_neighbor:
            if feat_user_cur is None:
                feat_user_cur = feat_neighbor_user_cur
                feat_user_past = feat_neighbor_user_past
            else:
                feat_user_cur = torch.concatenate([feat_user_cur, feat_neighbor_user_cur], dim=2)
                feat_user_past = torch.concatenate([feat_user_past, feat_neighbor_user_past], dim=2)

        if not seq_mask_cur.any():
            raise RuntimeError('seq_mask_cur all 0')

        h_traj_cur = self.encoder_traj_cur.encode(
            seq_time_oh, seq_pid_local, seq_mask_cur, poi_feat_city_enc, feat_user_cur, seq_poi_feat_enc
        )

        seq_mask_past = seq_mask_past.bool()
        has_past = seq_mask_past.any(dim=1)
        h_traj_past = torch.zeros(B, h_traj_cur.size(1), device=device)

        if has_past.any():
            idx = has_past.nonzero(as_tuple=False).squeeze(-1)
            seq_poi_feat_past = seq_poi_feat_enc[idx] if seq_poi_feat_enc is not None else None
            h_traj_past_subset = self.encoder_traj_past.encode(
                seq_time_oh[idx],
                seq_pid_local[idx],
                seq_mask_past[idx],
                poi_feat_city_enc,
                feat_user_past[idx],
                seq_poi_feat_past,
            )
            h_traj_past[idx] = h_traj_past_subset

        h_cat = torch.cat([h_traj_cur, h_traj_past], dim=-1).unsqueeze(1)
        h_traj = self.fusion_mlp(h_cat).squeeze(1)

        if self.flag_timepred:
            time_logits = self.time_predictor(h_traj)
            time_probs = torch.sigmoid(time_logits)
            t_feat = torch.relu(self.time_gate_proj(time_probs))
        else:
            time_logits = None

        if self.flag_catpred:
            cat_logits = self.cat_predictor(h_traj)
            c_feat = torch.relu(cat_logits)
        else:
            cat_logits = None

        h_user_combined = h_traj
        if self.flag_timepred:
            h_user_combined = torch.cat([h_user_combined, t_feat], dim=-1)
        if self.flag_catpred:
            h_user_combined = torch.cat([h_user_combined, c_feat], dim=-1)
        h_user_final = self.combined_user_proj(h_user_combined)

        if self.flag_poihistid:
            cand_emb = torch.concat([cand_emb, feat_poihistid_cand_past, feat_poihistid_cand_cur], dim=2)
        if self.flag_neighbor:
            cand_emb = torch.concat([cand_emb, feat_neighbor_cand], dim=2)

        cand_repr = self.cand_proj2(cand_emb)
        h_exp = h_user_final.unsqueeze(1).expand(-1, L_max, -1)
        d_common = self.d_common
        h_common = h_exp[..., :d_common]
        e_common = cand_repr[..., :d_common]
        z = torch.cat([h_exp, cand_repr, h_common * e_common], dim=-1)
        scores = self.cls(z).squeeze(-1)
        scores = scores.masked_fill(~candidate_mask, -1e9)

        if self.flag_llm and pred_llm is not None:
            masked_scores = scores.masked_fill(~candidate_mask, -1e9)
            p_nn = torch.softmax(masked_scores, dim=-1)
            entropy = -(p_nn * torch.log(p_nn.clamp_min(1e-9))).sum(dim=-1, keepdim=True)
            top2 = torch.topk(p_nn, k=min(2, p_nn.shape[1]), dim=-1).values
            if top2.shape[1] == 2:
                margin = top2[:, :1] - top2[:, 1:2]
            else:
                margin = torch.zeros_like(entropy)
            gate_input = torch.cat([entropy, margin], dim=-1)
            g = torch.sigmoid(self.gate_mlp(gate_input))
            from model_predict import llm_to_prob
            p_llm = llm_to_prob(llm_pred_ids=pred_llm, alpha=1.0, candidate_ids=candidate_ids).to(device)
            if mask_llm is not None:
                g = g * mask_llm + (1 - mask_llm)
            p_mix = (g * p_nn + (1 - g) * p_llm).clamp_min(1e-9)
            scores = torch.log(p_mix)

        revisit_logits = self.revisit_predictor(h_user_final).squeeze(-1) if self.flag_revisit_aux else None
        return scores, time_logits, cat_logits, revisit_logits
