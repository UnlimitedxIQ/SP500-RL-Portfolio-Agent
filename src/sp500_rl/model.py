from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .constants import GICS_11


def resolve_device(device: str) -> torch.device:
    if device == "cpu":
        return torch.device("cpu")
    if device == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass(frozen=True)
class ModelShapes:
    n_assets: int = 450
    feat_dim: int = 17          # 8 original + 5 price + 4 alpha features
    position_feat_dim: int = 4
    context_dim: int = 7
    seq_feat_dim: int = 5       # 2 original + 3 new sequence channels
    seq_emb_dim: int = 32


class SequenceEncoder(nn.Module):
    def __init__(
        self,
        sequence_model_type: str,
        seq_feat_dim: int,
        seq_emb_dim: int,
        transformer_heads: int,
    ):
        super().__init__()
        self.sequence_model_type = sequence_model_type
        self.seq_feat_dim = seq_feat_dim
        self.seq_emb_dim = seq_emb_dim

        if sequence_model_type == "none":
            self.encoder = None
        elif sequence_model_type == "lstm":
            self.encoder = nn.LSTM(
                input_size=seq_feat_dim,
                hidden_size=seq_emb_dim,
                num_layers=1,
                batch_first=True,
            )
        elif sequence_model_type == "tcn":
            self.encoder = nn.Sequential(
                nn.Conv1d(seq_feat_dim, seq_emb_dim, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv1d(seq_emb_dim, seq_emb_dim, kernel_size=3, padding=1),
                nn.ReLU(),
            )
        elif sequence_model_type == "transformer":
            self.seq_proj = nn.Linear(seq_feat_dim, seq_emb_dim)
            layer = nn.TransformerEncoderLayer(
                d_model=seq_emb_dim,
                nhead=max(1, transformer_heads),
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        else:
            raise ValueError(f"Unsupported sequence_model_type: {sequence_model_type}")

    def forward(self, seq_x: torch.Tensor) -> torch.Tensor:
        b, n, l, s = seq_x.shape
        if s != self.seq_feat_dim:
            raise ValueError(f"expected seq feature dim {self.seq_feat_dim}, got {s}")
        if self.sequence_model_type == "none":
            return torch.zeros((b, n, self.seq_emb_dim), dtype=seq_x.dtype, device=seq_x.device)

        flat = seq_x.reshape(b * n, l, s)
        if self.sequence_model_type == "lstm":
            out, _ = self.encoder(flat)
            emb = out[:, -1, :]
        elif self.sequence_model_type == "tcn":
            x = flat.transpose(1, 2)
            x = self.encoder(x)
            emb = x.mean(dim=-1)
        else:
            x = self.seq_proj(flat)
            x = self.encoder(x)
            emb = x.mean(dim=1)
        return emb.view(b, n, self.seq_emb_dim)


class SectorGNNLayer(nn.Module):
    def __init__(self, dim: int, num_sector_buckets: int = len(GICS_11)):
        super().__init__()
        self.self_proj = nn.Linear(dim, dim)
        self.nei_proj = nn.Linear(dim, dim)
        self.num_sector_buckets = int(num_sector_buckets)

    def forward(self, h: torch.Tensor, sector_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, n, d = h.shape
        h_flat = h.reshape(b * n, d)
        mask_flat = mask.reshape(b * n)
        batch_ids = torch.arange(b, device=h.device, dtype=torch.long).unsqueeze(1).expand(b, n).reshape(b * n)
        raw_sector = sector_ids.reshape(b * n)
        valid_sector = (raw_sector >= 0) & (raw_sector < self.num_sector_buckets)
        mask_flat = mask_flat & valid_sector
        sector_flat = torch.where(valid_sector, raw_sector, torch.zeros_like(raw_sector))
        group_ids = batch_ids * self.num_sector_buckets + sector_flat

        valid_mask = mask_flat.unsqueeze(-1)
        masked_h = h_flat * valid_mask.to(dtype=h.dtype)
        num_groups = b * self.num_sector_buckets

        group_sums = torch.zeros((num_groups, d), dtype=h.dtype, device=h.device)
        group_counts = torch.zeros((num_groups,), dtype=h.dtype, device=h.device)
        group_sums.index_add_(0, group_ids, masked_h)
        group_counts.index_add_(0, group_ids, mask_flat.to(dtype=h.dtype))

        sum_per_asset = group_sums.index_select(0, group_ids)
        count_per_asset = group_counts.index_select(0, group_ids).unsqueeze(-1)
        neighbor_mean = (sum_per_asset - h_flat) / torch.clamp(count_per_asset - 1.0, min=1.0)
        neighbor_gate = (count_per_asset > 1.0).to(dtype=h.dtype)
        nei = neighbor_gate * neighbor_mean + (1.0 - neighbor_gate) * h_flat
        updated = h_flat + F.relu(self.self_proj(h_flat) + self.nei_proj(nei))
        updated = updated * valid_mask.to(dtype=updated.dtype)
        return updated.view(b, n, d)


class PortfolioActorCritic(nn.Module):
    def __init__(
        self,
        n_assets: int = 450,
        feat_dim: int = 17,       # 8 original + 5 price + 4 alpha features
        position_feat_dim: int = 4,
        context_dim: int = 7,
        *,
        pooling_type: str = "attention",
        attention_heads: int = 4,
        separate_actor_critic_trunks: bool = True,
        set_transformer_layers: int = 1,
        set_transformer_heads: int = 4,
        sequence_model_type: str = "lstm",
        sequence_feat_dim: int = 5,  # 2 original + 3 new sequence channels
        sequence_emb_dim: int = 32,
        gnn_enabled: bool = True,
        gnn_layers: int = 1,
        score_temperature: float = 1.0,
        aux_grad_scale: float = 0.0,
    ):
        super().__init__()
        self.n_assets = n_assets
        self.feat_dim = feat_dim
        self.position_feat_dim = position_feat_dim
        self.context_dim = context_dim
        self.pooling_type = pooling_type
        self.separate_actor_critic_trunks = separate_actor_critic_trunks
        self.gnn_enabled = gnn_enabled
        self.sequence_model_type = sequence_model_type
        self.sequence_emb_dim = sequence_emb_dim
        self.score_temperature = score_temperature
        self.aux_grad_scale = aux_grad_scale

        self.sequence_encoder = SequenceEncoder(
            sequence_model_type=sequence_model_type,
            seq_feat_dim=sequence_feat_dim,
            seq_emb_dim=sequence_emb_dim,
            transformer_heads=set_transformer_heads,
        )
        in_dim = feat_dim + position_feat_dim + context_dim + sequence_emb_dim

        # Priority 6: Wider stem (256→128) for better gradient flow
        self.shared_stem = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(),
        )
        self.actor_trunk = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.1))
        if separate_actor_critic_trunks:
            self.critic_trunk = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.1))
        else:
            self.critic_trunk = self.actor_trunk

        self.actor_set_encoder: nn.Module | None = None
        self.critic_set_encoder: nn.Module | None = None
        if set_transformer_layers > 0:
            a_layer = nn.TransformerEncoderLayer(
                d_model=128, nhead=max(1, set_transformer_heads), batch_first=True,
                dim_feedforward=256, dropout=0.1,
            )
            self.actor_set_encoder = nn.TransformerEncoder(
                a_layer,
                num_layers=set_transformer_layers,
                enable_nested_tensor=False,
            )
            if separate_actor_critic_trunks:
                c_layer = nn.TransformerEncoderLayer(
                    d_model=128, nhead=max(1, set_transformer_heads), batch_first=True,
                    dim_feedforward=256, dropout=0.1,
                )
                self.critic_set_encoder = nn.TransformerEncoder(
                    c_layer,
                    num_layers=set_transformer_layers,
                    enable_nested_tensor=False,
                )
            else:
                self.critic_set_encoder = self.actor_set_encoder

        self.actor_gnn_layers = nn.ModuleList([SectorGNNLayer(128) for _ in range(max(0, gnn_layers))])
        if separate_actor_critic_trunks:
            self.critic_gnn_layers = nn.ModuleList([SectorGNNLayer(128) for _ in range(max(0, gnn_layers))])
        else:
            self.critic_gnn_layers = self.actor_gnn_layers

        if pooling_type == "attention":
            self.actor_query = nn.Parameter(torch.zeros(1, 1, 128))
            nn.init.normal_(self.actor_query, mean=0.0, std=0.1)
            self.actor_pool = nn.MultiheadAttention(embed_dim=128, num_heads=max(1, attention_heads), batch_first=True)
            if separate_actor_critic_trunks:
                self.critic_query = nn.Parameter(torch.zeros(1, 1, 128))
                nn.init.normal_(self.critic_query, mean=0.0, std=0.1)
                self.critic_pool = nn.MultiheadAttention(embed_dim=128, num_heads=max(1, attention_heads), batch_first=True)
            else:
                self.critic_query = self.actor_query
                self.critic_pool = self.actor_pool

        self.actor_head = nn.Sequential(nn.Linear(128, 64), nn.ReLU())
        self.actor_score = nn.Linear(64, 1)
        nn.init.normal_(self.actor_score.weight, mean=0.0, std=0.1)
        self.aux_head = nn.Linear(128, 1)      # 1m forward return prediction
        self.aux_head_3m = nn.Linear(128, 1)   # 3m forward return prediction (Priority 5)
        self.aux_head_vol = nn.Linear(128, 1)  # forward vol prediction (Priority 5)
        self.critic = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def _masked_mean_pool(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask_f = mask.float().unsqueeze(-1)
        denom = mask_f.sum(dim=1).clamp(min=1.0)
        return (h * mask_f).sum(dim=1) / denom

    def _single_query_attention_pool(
        self,
        h: torch.Tensor,
        mask: torch.Tensor,
        pool: nn.MultiheadAttention,
        query: torch.Tensor,
    ) -> torch.Tensor:
        b, n, d = h.shape
        num_heads = pool.num_heads
        head_dim = d // num_heads
        proj_weight = pool.in_proj_weight
        proj_bias = pool.in_proj_bias
        q_weight = proj_weight[:d]
        k_weight = proj_weight[d : 2 * d]
        v_weight = proj_weight[2 * d :]
        q_bias = None if proj_bias is None else proj_bias[:d]
        k_bias = None if proj_bias is None else proj_bias[d : 2 * d]
        v_bias = None if proj_bias is None else proj_bias[2 * d :]

        q = F.linear(query.expand(b, 1, -1), q_weight, q_bias)
        k = F.linear(h, k_weight, k_bias)
        v = F.linear(h, v_weight, v_bias)

        q = q.view(b, 1, num_heads, head_dim).transpose(1, 2)
        k = k.view(b, n, num_heads, head_dim).transpose(1, 2)
        v = v.view(b, n, num_heads, head_dim).transpose(1, 2)

        has_real = mask.sum(dim=1, keepdim=True).gt(0)
        attn_valid = mask | (~has_real)
        attn_bias = torch.zeros((b, 1, 1, n), dtype=q.dtype, device=q.device)
        attn_bias.masked_fill_(~attn_valid.view(b, 1, 1, n), torch.finfo(q.dtype).min)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=pool.dropout if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, 1, d)
        pooled = F.linear(attn_out[:, 0, :], pool.out_proj.weight, pool.out_proj.bias)
        pooled = pooled * has_real.to(dtype=pooled.dtype)
        return pooled

    def _masked_attention_pool(self, h: torch.Tensor, mask: torch.Tensor, is_actor: bool) -> torch.Tensor:
        query = self.actor_query if is_actor else self.critic_query
        pool = self.actor_pool if is_actor else self.critic_pool
        return self._single_query_attention_pool(h, mask, pool, query)

    def forward(
        self,
        x: torch.Tensor,
        w_state: torch.Tensor,
        context: torch.Tensor,
        mask: torch.Tensor,
        seq_x: torch.Tensor | None = None,
        sector_ids: torch.Tensor | None = None,
        precomputed_seq_emb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError("x must be rank-3 (B, N, F)")
        if w_state.ndim != 3:
            raise ValueError("w_state must be rank-3 (B, N, P)")
        if context.ndim != 2:
            raise ValueError("context must be rank-2 (B, C)")
        if mask.ndim != 2:
            raise ValueError("mask must be rank-2 (B, N)")

        b, n, f = x.shape
        if n != self.n_assets or f != self.feat_dim:
            raise ValueError(f"expected x shape (B,{self.n_assets},{self.feat_dim}), got {tuple(x.shape)}")
        if w_state.shape[2] != self.position_feat_dim:
            raise ValueError(f"expected w_state shape (B,N,{self.position_feat_dim}), got {tuple(w_state.shape)}")
        if context.shape[1] != self.context_dim:
            raise ValueError(f"expected context dim {self.context_dim}, got {context.shape[1]}")

        if precomputed_seq_emb is not None:
            seq_emb = precomputed_seq_emb
        elif self.sequence_model_type == "none":
            seq_emb = torch.zeros((b, n, self.sequence_emb_dim), dtype=x.dtype, device=x.device)
        else:
            if seq_x is None:
                raise ValueError("seq_x is required when sequence_model_type is enabled")
            seq_emb = self.sequence_encoder(seq_x)

        c_rep = context.unsqueeze(1).expand(-1, n, -1)
        z = torch.cat([x, w_state, c_rep, seq_emb], dim=-1)
        stem_h = self.shared_stem(z)

        actor_h = self.actor_trunk(stem_h)
        critic_h = self.critic_trunk(stem_h)

        if self.actor_set_encoder is not None:
            actor_h = actor_h + self.actor_set_encoder(actor_h, src_key_padding_mask=~mask)
        if self.critic_set_encoder is not None:
            critic_h = critic_h + self.critic_set_encoder(critic_h, src_key_padding_mask=~mask)

        if self.gnn_enabled and sector_ids is not None:
            for gnn in self.actor_gnn_layers:
                actor_h = gnn(actor_h, sector_ids, mask)
            for gnn in self.critic_gnn_layers:
                critic_h = gnn(critic_h, sector_ids, mask)

        if self.pooling_type == "attention":
            critic_m = self._masked_attention_pool(critic_h, mask, is_actor=False)
        else:
            critic_m = self._masked_mean_pool(critic_h, mask)

        actor_hidden = self.actor_head(actor_h)
        scores = self.actor_score(actor_hidden).squeeze(-1)
        scores = scores / self.score_temperature
        scores = 5.0 * torch.tanh(scores / 5.0)  # soft bound to [-5, 5] to prevent collapse

        neg_inf = torch.finfo(scores.dtype).min
        scores = scores.masked_fill(~mask, neg_inf)

        # Gradient-scaled aux input: forward=identity, backward=scaled gradient
        # aux_grad_scale=0.0 → full detach (backward compat), 0.1 → 10% gradient flows to encoder
        s = self.aux_grad_scale
        aux_h = actor_h * s + actor_h.detach() * (1.0 - s)
        aux_pred = torch.sigmoid(self.aux_head(aux_h).squeeze(-1))
        aux_pred = aux_pred.masked_fill(~mask, float("nan"))
        aux_pred_3m = torch.sigmoid(self.aux_head_3m(aux_h).squeeze(-1))
        aux_pred_3m = aux_pred_3m.masked_fill(~mask, float("nan"))
        aux_pred_vol = torch.sigmoid(self.aux_head_vol(aux_h).squeeze(-1))
        aux_pred_vol = aux_pred_vol.masked_fill(~mask, float("nan"))
        value = self.critic(critic_m).squeeze(-1)
        return scores, value, aux_pred, aux_pred_3m, aux_pred_vol


class AlphaPortfolioPolicy(nn.Module):
    """Simplified PPO policy that consumes pre-computed alpha scores.

    Instead of discovering stock-return patterns from raw features (which the
    full PortfolioActorCritic tries to do), this model receives alpha scores
    from a supervised model (LightGBM/MASTER ensemble) and only learns
    portfolio construction: how to translate alpha scores into weights given
    transaction costs, turnover penalties, and risk constraints.

    State per stock: [alpha_1m, alpha_3m, position_weight, weight_delta,
                      is_held, holding_age, sector_id_embed]
    Global context:  [market context vector]

    This dramatically simplifies the policy's job and reduces the network
    from ~2M params to ~100K params.
    """

    def __init__(
        self,
        n_assets: int = 450,
        alpha_dim: int = 2,          # number of alpha score inputs (1m, 3m)
        position_feat_dim: int = 4,  # [weight, delta, is_held, age]
        context_dim: int = 7,
        n_sectors: int = len(GICS_11),
        sector_emb_dim: int = 8,
        hidden_dim: int = 128,
        score_temperature: float = 1.0,
    ):
        super().__init__()
        self.n_assets = n_assets
        self.alpha_dim = alpha_dim
        self.position_feat_dim = position_feat_dim
        self.context_dim = context_dim
        self.score_temperature = score_temperature

        # Sector embedding
        self.sector_embed = nn.Embedding(n_sectors + 1, sector_emb_dim, padding_idx=n_sectors)

        # Per-stock input: alpha scores + position state + sector embedding + context
        in_dim = alpha_dim + position_feat_dim + sector_emb_dim + context_dim

        # Simple 2-layer MLP actor (128 -> 64 -> 1)
        self.actor = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        nn.init.normal_(self.actor[-1].weight, mean=0.0, std=0.1)

        # Critic: pool across stocks then predict value
        self.critic_trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
        )
        self.critic_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

        # Aux heads (pass-through for compatibility, but not primary training signal)
        self.aux_head = nn.Linear(64, 1)
        self.aux_head_3m = nn.Linear(64, 1)
        self.aux_head_vol = nn.Linear(64, 1)

        # Attributes needed for compatibility with existing PPO code
        self.feat_dim = alpha_dim
        self.sequence_model_type = "none"
        self.sequence_emb_dim = 0
        self.gnn_enabled = False
        self.aux_grad_scale = 0.0

    def forward(
        self,
        x: torch.Tensor,          # (B, N, alpha_dim) - alpha scores
        w_state: torch.Tensor,     # (B, N, position_feat_dim)
        context: torch.Tensor,     # (B, context_dim)
        mask: torch.Tensor,        # (B, N)
        seq_x: torch.Tensor | None = None,
        sector_ids: torch.Tensor | None = None,
        precomputed_seq_emb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, n, _ = x.shape

        # Sector embeddings
        if sector_ids is not None:
            # Clamp invalid sector IDs to padding index
            safe_ids = sector_ids.clamp(min=0, max=self.sector_embed.num_embeddings - 1)
            sec_emb = self.sector_embed(safe_ids)  # (B, N, sector_emb_dim)
        else:
            sec_emb = torch.zeros(
                (b, n, self.sector_embed.embedding_dim),
                dtype=x.dtype, device=x.device,
            )

        # Broadcast context to per-stock
        c_rep = context.unsqueeze(1).expand(-1, n, -1)

        # Concatenate all per-stock features
        z = torch.cat([x, w_state, sec_emb, c_rep], dim=-1)

        # Actor scores
        actor_out = self.actor(z).squeeze(-1)  # (B, N)
        scores = actor_out / self.score_temperature
        scores = 5.0 * torch.tanh(scores / 5.0)
        neg_inf = torch.finfo(scores.dtype).min
        scores = scores.masked_fill(~mask, neg_inf)

        # Critic: masked mean pool then predict value
        critic_h = self.critic_trunk(z)  # (B, N, hidden)
        mask_f = mask.float().unsqueeze(-1)
        critic_pooled = (critic_h * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        value = self.critic_head(critic_pooled).squeeze(-1)  # (B,)

        # Aux predictions (compatibility — these are mostly unused in alpha mode)
        aux_hidden = self.actor[:-1](z)  # up to last ReLU
        aux_pred = torch.sigmoid(self.aux_head(aux_hidden[..., :64]).squeeze(-1))
        aux_pred = aux_pred.masked_fill(~mask, float("nan"))
        aux_pred_3m = torch.sigmoid(self.aux_head_3m(aux_hidden[..., :64]).squeeze(-1))
        aux_pred_3m = aux_pred_3m.masked_fill(~mask, float("nan"))
        aux_pred_vol = torch.sigmoid(self.aux_head_vol(aux_hidden[..., :64]).squeeze(-1))
        aux_pred_vol = aux_pred_vol.masked_fill(~mask, float("nan"))

        return scores, value, aux_pred, aux_pred_3m, aux_pred_vol
