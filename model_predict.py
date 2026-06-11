from __future__ import annotations

from typing import Optional

import torch
from torch import nn

# Score cached candidate sets with optional auxiliary branches controlled by config flags.
def get_poi_feat(
    poi_feat_city: torch.Tensor,
    seq_pid_local: torch.Tensor,
    seq_mask: torch.Tensor,
) -> torch.Tensor:
    poi_feat_bt = poi_feat_city[seq_pid_local.clamp_min(0)]
    return poi_feat_bt * seq_mask.float().unsqueeze(-1)


# Project candidate features with a lightweight MLP before final scoring.
class CandidateEncoder(nn.Module):
    def __init__(self, d_input, d_hidden, d_output, dropout=0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_input, d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_output),
        )

    def forward(self, x):
        return self.mlp(x)


# Encode each trajectory by mixing time signals with POI context before Transformer pooling.
class UserSeqEncoder(nn.Module):
    def __init__(
        self,
        d_time: int,
        d_time_proj: int,
        d_poi: int,
        d_user_poi: int,
        d_model: int,
        nhead: int,
        nlayers: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.time_proj = nn.Linear(d_time, d_time_proj)
        self.user_poi_mlp = nn.Sequential(
            nn.Linear(d_poi, d_user_poi),
            nn.ReLU(),
            nn.Linear(d_user_poi, d_user_poi),
            nn.ReLU(),
        )
        self.fuse = nn.Linear(d_time_proj + d_user_poi, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            activation='gelu',
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=nlayers)

    def encode(
        self,
        seq_time_oh: torch.Tensor,
        seq_pid_local: torch.Tensor,
        seq_mask: torch.Tensor,
        poi_feat_city: Optional[torch.Tensor],
        seq_aux_feat: Optional[torch.Tensor] = None,
        seq_poi_feat: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        seq_mask = seq_mask.bool()
        t_proj = self.time_proj(seq_time_oh)

        if seq_poi_feat is not None:
            poi_feat_bt = seq_poi_feat
        else:
            if poi_feat_city is None:
                raise ValueError('poi_feat_city is required when seq_poi_feat is not provided')
            poi_feat_bt = get_poi_feat(poi_feat_city, seq_pid_local, seq_mask)

        if seq_aux_feat is not None:
            poi_feat_bt = torch.cat([poi_feat_bt, seq_aux_feat], dim=2)
        poi_tok = self.user_poi_mlp(poi_feat_bt)

        mask = seq_mask.float().unsqueeze(-1)
        t_proj = t_proj * mask
        poi_tok = poi_tok * mask

        x = torch.cat([t_proj, poi_tok], dim=-1)
        x = self.fuse(x)

        src_key_padding_mask = ~seq_mask
        h = self.encoder(x, src_key_padding_mask=src_key_padding_mask)

        h_sum = (h * mask).sum(dim=1)
        h_cnt = mask.sum(dim=1).clamp_min(1.0)
        return h_sum / h_cnt


# Encode each POI feature group separately because the table mixes categorical IDs and dense vectors.
class FeatureProcessor(nn.Module):
    def __init__(self, input_dims, ID_sizes, d_out: int):
        super().__init__()
        self.input_dims = [int(dim) for dim in input_dims]
        self.embed_layers = nn.ModuleList()
        self.mlp_layers = nn.ModuleList()
        self.feature_map = []

        vocab_iter = iter(ID_sizes)

        def create_mlp(d_in: int):
            return nn.Sequential(
                nn.Linear(d_in, d_out),
                nn.ReLU(),
                nn.Linear(d_out, d_out),
                nn.ReLU(),
            )

        embed_idx = 0
        mlp_idx = 0
        for d_in in self.input_dims:
            if d_in == 1:
                try:
                    vocab_size = next(vocab_iter)
                except StopIteration as exc:
                    raise ValueError('Not enough vocab_sizes entries for the number of ID features.') from exc
                self.embed_layers.append(nn.Embedding(num_embeddings=vocab_size, embedding_dim=d_out))
                self.feature_map.append({'type': 'embed', 'idx': embed_idx})
                embed_idx += 1
            elif d_in >= 2:
                self.mlp_layers.append(create_mlp(d_in))
                self.feature_map.append({'type': 'mlp', 'idx': mlp_idx})
                mlp_idx += 1
            else:
                raise ValueError(f'Invalid input dimension: {d_in}')

    def forward(self, input_tensors: torch.Tensor) -> torch.Tensor:
        if input_tensors.shape[-1] != sum(self.input_dims):
            raise ValueError(
                f'Input feature dimension ({input_tensors.shape[-1]}) does not match the configured dimension ({sum(self.input_dims)}).'
            )

        flat = input_tensors.reshape(-1, input_tensors.shape[-1])
        processed_features = []
        start = 0
        for idx, dim in enumerate(self.input_dims):
            input_tensor = flat[:, start:start + dim]
            start += dim
            layer_type = self.feature_map[idx]['type']
            layer_idx = self.feature_map[idx]['idx']
            if layer_type == 'embed':
                feature = self.embed_layers[layer_idx](input_tensor.squeeze(-1).long())
            else:
                feature = self.mlp_layers[layer_idx](input_tensor.float())
            processed_features.append(feature)

        out = torch.cat(processed_features, dim=-1)
        return out.reshape(*input_tensors.shape[:-1], out.shape[-1])


# Keep one tensor contract while enabling or disabling optional branches per config.
class PredictModel(nn.Module):
    def __init__(
        self,
        d_time: int,
        d_time_proj: int,
        poi_feat_dim,
        ID_sizes,
        d_user_poi: int,
        d_model: int,
        nhead: int,
        nlayers: int,
        dropout: float = 0.1,
        flag_poihistid: int = 1,
        flag_neighbor: int = 1,
        flag_timepred: int = 1,
        flag_catpred: int = 1,
        flag_revisit_aux: int = 0,
        flag_relative_pos_from_last_poi: int = 0,
        coord_start: Optional[int] = None,
        coord_end: Optional[int] = None,
    ) -> None:
        super().__init__()

        self.flag_poihistid = int(flag_poihistid)
        self.flag_neighbor = int(flag_neighbor)
        self.flag_timepred = int(flag_timepred)
        self.flag_catpred = int(flag_catpred)
        self.flag_revisit_aux = int(flag_revisit_aux)
        self.flag_relative_pos_from_last_poi = int(flag_relative_pos_from_last_poi)
        self.coord_start = coord_start
        self.coord_end = coord_end

        poi_feat_dims = [int(dim) for dim in poi_feat_dim]
        self.d_out_poi_feat = 128
        self.d_out_poi_feat_histid = 1
        self.poi_feat_encoder = FeatureProcessor(
            input_dims=poi_feat_dims,
            ID_sizes=ID_sizes,
            d_out=self.d_out_poi_feat,
        )
        self.poihistid_feat_encoder_past = nn.Sequential(
            nn.Linear(d_user_poi, self.d_out_poi_feat),
            nn.ReLU(),
            nn.Linear(self.d_out_poi_feat, self.d_out_poi_feat_histid),
            nn.ReLU(),
        )
        self.poihistid_feat_encoder_cur = nn.Sequential(
            nn.Linear(d_user_poi, self.d_out_poi_feat),
            nn.ReLU(),
            nn.Linear(self.d_out_poi_feat, self.d_out_poi_feat_histid),
            nn.ReLU(),
        )

        d_poi_base = self.d_out_poi_feat * len(poi_feat_dims)
        d_seq_aux = 0
        if self.flag_poihistid:
            d_seq_aux += self.d_out_poi_feat_histid
        if self.flag_neighbor:
            d_seq_aux += 3
        d_seq_poi = d_poi_base + d_seq_aux

        self.encoder_traj_cur = UserSeqEncoder(
            d_time=d_time,
            d_time_proj=d_time_proj,
            d_poi=d_seq_poi,
            d_user_poi=d_user_poi,
            d_model=d_model,
            nhead=nhead,
            nlayers=nlayers,
            dropout=dropout,
        )
        self.encoder_traj_past = UserSeqEncoder(
            d_time=d_time,
            d_time_proj=d_time_proj,
            d_poi=d_seq_poi,
            d_user_poi=d_user_poi,
            d_model=d_model,
            nhead=nhead,
            nlayers=nlayers,
            dropout=dropout,
        )

        self.fusion_mlp = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.fusion_mlp_neighbor = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.user_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        if self.flag_timepred:
            self.time_predictor = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.ReLU(),
                nn.Linear(d_model, 48),
            )
            self.time_gate_proj = nn.Linear(48, 64)
        else:
            self.time_predictor = None
            self.time_gate_proj = None

        if self.flag_catpred:
            self.cat_predictor = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.ReLU(),
                nn.Linear(d_model, 160),
            )
        else:
            self.cat_predictor = None

        d_user_final = d_model * 2
        combined_in = d_model * 2
        if self.flag_timepred:
            combined_in += 64
        if self.flag_catpred:
            combined_in += 160
        self.combined_user_proj = nn.Linear(combined_in, d_user_final)

        d_candidate_in = d_poi_base
        if self.flag_poihistid:
            d_candidate_in += 2 * self.d_out_poi_feat_histid
        if self.flag_neighbor:
            d_candidate_in += 3
        self.cand_proj = nn.Linear(d_candidate_in, d_user_final)
        self.cand_proj2 = CandidateEncoder(
            d_input=d_candidate_in,
            d_hidden=d_user_final,
            d_output=d_user_final,
            dropout=dropout,
        )

        hidden = max((d_user_final * 3) // 2, 32)
        self.cls = nn.Sequential(
            nn.Linear(d_user_final * 3, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self.d_common = d_user_final

        if self.flag_revisit_aux:
            self.revisit_predictor = nn.Sequential(
                nn.Linear(d_user_final, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, 1),
            )
        else:
            self.revisit_predictor = None

    def _encode_poi_feature_batch(self, raw_feat: torch.Tensor) -> torch.Tensor:
        return self.poi_feat_encoder(raw_feat)

    def _get_anchor_xy(
        self,
        raw_poi_feat_city: torch.Tensor,
        seq_pid_local: torch.Tensor,
        seq_mask_all: torch.Tensor,
    ) -> torch.Tensor:
        if self.coord_start is None or self.coord_end is None:
            raise ValueError('coordinate slice is required for relative-position encoding')
        bsz, seq_len = seq_pid_local.shape
        device = seq_pid_local.device
        lengths = seq_mask_all.long().sum(dim=1)
        if (lengths <= 0).any():
            raise RuntimeError('each sample must have at least one valid POI to build relative coordinates')
        pos = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, seq_len)
        last_pos = (pos * seq_mask_all.long()).argmax(dim=1)
        anchor_pid = seq_pid_local.gather(1, last_pos.unsqueeze(1)).squeeze(1).clamp_min(0)
        return raw_poi_feat_city[anchor_pid, self.coord_start:self.coord_end]

    def _apply_relative_position(self, raw_feat: torch.Tensor, anchor_xy: torch.Tensor) -> torch.Tensor:
        if self.coord_start is None or self.coord_end is None:
            raise ValueError('coordinate slice is required for relative-position encoding')
        out = raw_feat.clone()
        out[..., self.coord_start:self.coord_end] = out[..., self.coord_start:self.coord_end] - anchor_xy.unsqueeze(1)
        return out

    def _encode_aux_feature(self, feature: torch.Tensor, encoder: torch.nn.Module) -> torch.Tensor:
        orig_shape = feature.shape
        if feature.shape[-1] == 1:
            first_linear = None
            for layer in encoder:
                if isinstance(layer, torch.nn.Linear):
                    first_linear = layer
                    break
            if first_linear is None:
                raise ValueError("poihistid encoder is missing its first Linear layer")
            in_features = int(first_linear.in_features)
            feature = feature.long().reshape(-1)
            feature = feature.clamp(min=0, max=in_features - 1)
            feature = torch.nn.functional.one_hot(feature, num_classes=in_features).float()
        else:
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
    ):
        device = seq_time_oh.device
        bsz, _, _ = seq_time_oh.shape
        bsz2, candidate_len = candidate_ids.shape
        if bsz != bsz2:
            raise RuntimeError('batch size mismatch between seq and candidate_ids')

        # Anchor relative coordinates at the latest observed POI when that branch is enabled.
        raw_poi_feat_city = poi_feat_city
        cand_ids_clamped = candidate_ids.clamp_min(0)
        seq_poi_feat_enc = None
        if self.flag_relative_pos_from_last_poi:
            if self.coord_start is None or self.coord_end is None:
                raise ValueError('use_relative_pos_from_last_poi=1 but coordinate slice is unavailable')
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

        # Concatenate user-side auxiliary tensors only for the enabled branches.
        feat_user_cur = None
        feat_user_past = None
        if self.flag_poihistid:
            feat_user_cur = feat_poihistid_user_cur
            feat_user_past = feat_poihistid_user_past
        if self.flag_neighbor:
            if feat_user_cur is None:
                feat_user_cur = feat_neighbor_user_cur
                feat_user_past = feat_neighbor_user_past
            else:
                feat_user_cur = torch.cat([feat_user_cur, feat_neighbor_user_cur], dim=2)
                feat_user_past = torch.cat([feat_user_past, feat_neighbor_user_past], dim=2)

        if not seq_mask_cur.any():
            raise RuntimeError('seq_mask_cur all 0')

        h_traj_cur = self.encoder_traj_cur.encode(
            seq_time_oh,
            seq_pid_local,
            seq_mask_cur,
            poi_feat_city_enc,
            feat_user_cur,
            seq_poi_feat_enc,
        )

        seq_mask_past = seq_mask_past.bool()
        has_past = seq_mask_past.any(dim=1)
        h_traj_past = torch.zeros(bsz, h_traj_cur.size(1), device=device)
        if has_past.any():
            idx = has_past.nonzero(as_tuple=False).squeeze(-1)
            seq_poi_feat_past = seq_poi_feat_enc[idx] if seq_poi_feat_enc is not None else None
            feat_user_past_subset = feat_user_past[idx] if feat_user_past is not None else None
            h_traj_past_subset = self.encoder_traj_past.encode(
                seq_time_oh[idx],
                seq_pid_local[idx],
                seq_mask_past[idx],
                poi_feat_city_enc,
                feat_user_past_subset,
                seq_poi_feat_past,
            )
            h_traj_past[idx] = h_traj_past_subset

        h_traj = self.fusion_mlp(torch.cat([h_traj_cur, h_traj_past], dim=-1).unsqueeze(1)).squeeze(1)

        time_logits = None
        cat_logits = None
        h_user_combined = h_traj
        if self.flag_timepred:
            time_logits = self.time_predictor(h_traj)
            time_feat = torch.relu(self.time_gate_proj(torch.sigmoid(time_logits)))
            h_user_combined = torch.cat([h_user_combined, time_feat], dim=-1)
        if self.flag_catpred:
            cat_logits = self.cat_predictor(h_traj)
            cat_feat = torch.relu(cat_logits)
            h_user_combined = torch.cat([h_user_combined, cat_feat], dim=-1)
        h_user_final = self.combined_user_proj(h_user_combined)

        # Mirror the enabled user-side branches on the candidate side before final scoring.
        if self.flag_poihistid:
            cand_emb = torch.cat([cand_emb, feat_poihistid_cand_past, feat_poihistid_cand_cur], dim=2)
        if self.flag_neighbor:
            cand_emb = torch.cat([cand_emb, feat_neighbor_cand], dim=2)
        cand_repr = self.cand_proj2(cand_emb)

        h_exp = h_user_final.unsqueeze(1).expand(-1, candidate_len, -1)
        h_common = h_exp[..., :self.d_common]
        e_common = cand_repr[..., :self.d_common]
        z = torch.cat([h_exp, cand_repr, h_common * e_common], dim=-1)

        scores = self.cls(z).squeeze(-1)
        scores = scores.masked_fill(~candidate_mask, -1e9)
        revisit_logits = self.revisit_predictor(h_user_final).squeeze(-1) if self.flag_revisit_aux else None
        return scores, time_logits, cat_logits, revisit_logits
