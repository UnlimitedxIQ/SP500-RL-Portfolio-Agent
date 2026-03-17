"""Transformer-based portfolio actor-critic and Q-network for SAC.

Drop-in replacement for PortfolioActorCritic with the same forward() signature,
plus PortfolioQNetwork for SAC's twin Q-function critics.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .constants import GICS_11
from .model import SequenceEncoder, SectorGNNLayer


class CrossStockAttention(nn.Module):
    """FTRL-inspired explicit cross-stock attention block.

    Applied after TransformerPortfolioEncoder to model pairwise stock
    interactions: momentum spillover, sector rotation, pair-trading signals.
    Uses separate weights from the encoder (not weight-tied), so it can
    specialise on inter-asset relationships rather than per-asset feature
    extraction. Clean ablation: set cross_stock_attn_enabled=False to skip.

    Architecture: Pre-LN TransformerEncoderLayer(s) with residual connections.
    Input / output shape: (B, N, d_model).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        num_layers: int = 1,
        dropout: float = 0.1,
        ff_dim: int | None = None,
    ):
        super().__init__()
        if ff_dim is None:
            ff_dim = d_model * 2
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,  # Pre-LN for training stability
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """h: (B, N, d_model), mask: (B, N) bool → (B, N, d_model)."""
        return self.encoder(h, src_key_padding_mask=~mask)


class TransformerPortfolioEncoder(nn.Module):
    """Encodes per-asset features via a shared Transformer encoder.

    Input per asset: features(F) + position_state(4) + context(C) + seq_emb(S) = in_dim
    Linear projection: in_dim → d_model
    LayerNorm
    TransformerEncoder: num_layers layers, Pre-LN
    Output: (B, N, d_model)
    """

    def __init__(
        self,
        in_dim: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        ff_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.input_proj = nn.Linear(in_dim, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,  # Pre-LN for training stability
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

    def forward(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """z: (B, N, in_dim), mask: (B, N) bool → (B, N, d_model)."""
        h = self.input_proj(z)
        h = self.layer_norm(h)
        # TransformerEncoder expects src_key_padding_mask where True = ignore
        h = self.encoder(h, src_key_padding_mask=~mask)
        return h


class TransformerActorCritic(nn.Module):
    """Transformer-based actor-critic with same forward() signature as PortfolioActorCritic.

    Uses TransformerPortfolioEncoder as the backbone, with separate actor and critic
    heads. Reuses SequenceEncoder and SectorGNNLayer from model.py.
    """

    def __init__(
        self,
        n_assets: int = 450,
        feat_dim: int = 72,
        position_feat_dim: int = 4,
        context_dim: int = 7,
        *,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        ff_dim: int = 256,
        dropout: float = 0.1,
        sequence_model_type: str = "lstm",
        sequence_feat_dim: int = 5,
        sequence_emb_dim: int = 32,
        gnn_enabled: bool = True,
        gnn_layers: int = 1,
        score_temperature: float = 1.0,
        aux_grad_scale: float = 0.0,
        # These are accepted for compatibility but not used by this model
        pooling_type: str = "attention",
        attention_heads: int = 4,
        separate_actor_critic_trunks: bool = True,
        set_transformer_layers: int = 0,
        set_transformer_heads: int = 4,
        # FTRL-inspired cross-stock attention (applied after encoder, before heads)
        cross_stock_attn_enabled: bool = False,
        cross_stock_attn_heads: int = 4,
        cross_stock_attn_layers: int = 1,
    ):
        super().__init__()
        self.n_assets = n_assets
        self.feat_dim = feat_dim
        self.position_feat_dim = position_feat_dim
        self.context_dim = context_dim
        self.d_model = d_model
        self.sequence_model_type = sequence_model_type
        self.sequence_emb_dim = sequence_emb_dim
        self.gnn_enabled = gnn_enabled
        self.score_temperature = score_temperature
        self.aux_grad_scale = aux_grad_scale
        self.cross_stock_attn_enabled = cross_stock_attn_enabled

        # Sequence encoder (reuse from model.py)
        self.sequence_encoder = SequenceEncoder(
            sequence_model_type=sequence_model_type,
            seq_feat_dim=sequence_feat_dim,
            seq_emb_dim=sequence_emb_dim,
            transformer_heads=4,
        )

        in_dim = feat_dim + position_feat_dim + context_dim + sequence_emb_dim
        self.transformer_encoder = TransformerPortfolioEncoder(
            in_dim=in_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            ff_dim=ff_dim,
            dropout=dropout,
        )

        # Optional GNN layers (reuse from model.py)
        if gnn_enabled and gnn_layers > 0:
            self.actor_gnn_layers = nn.ModuleList(
                [SectorGNNLayer(d_model) for _ in range(gnn_layers)]
            )
        else:
            self.actor_gnn_layers = nn.ModuleList()

        # FTRL-inspired cross-stock attention (after encoder + GNN, before heads)
        if cross_stock_attn_enabled and cross_stock_attn_layers > 0:
            self.cross_stock_attn: CrossStockAttention | None = CrossStockAttention(
                d_model=d_model,
                num_heads=cross_stock_attn_heads,
                num_layers=cross_stock_attn_layers,
                dropout=dropout,
                ff_dim=ff_dim,
            )
        else:
            self.cross_stock_attn = None

        # Actor head: d_model → 64 → 1 score per asset
        self.actor_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
        )
        self.actor_score = nn.Linear(64, 1)
        nn.init.normal_(self.actor_score.weight, mean=0.0, std=0.1)

        # Critic: attention-pool → MLP → scalar value
        self.critic_query = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.critic_query, mean=0.0, std=0.1)
        self.critic_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, batch_first=True,
        )
        self.critic = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

        # Aux heads
        self.aux_head = nn.Linear(d_model, 1)
        self.aux_head_3m = nn.Linear(d_model, 1)
        self.aux_head_vol = nn.Linear(d_model, 1)

    def _attention_pool(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Pool via single-query attention. h: (B,N,D), mask: (B,N) → (B,D)."""
        b, n, d = h.shape
        q = self.critic_query.expand(b, 1, -1)
        # key_padding_mask: True = ignore
        pooled, _ = self.critic_attn(q, h, h, key_padding_mask=~mask)
        return pooled[:, 0, :]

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
        b, n, f = x.shape

        # Sequence embedding
        if precomputed_seq_emb is not None:
            seq_emb = precomputed_seq_emb
        elif self.sequence_model_type == "none":
            seq_emb = torch.zeros((b, n, self.sequence_emb_dim), dtype=x.dtype, device=x.device)
        else:
            if seq_x is None:
                raise ValueError("seq_x is required when sequence_model_type is enabled")
            seq_emb = self.sequence_encoder(seq_x)

        # Concatenate per-asset input
        c_rep = context.unsqueeze(1).expand(-1, n, -1)
        z = torch.cat([x, w_state, c_rep, seq_emb], dim=-1)

        # Transformer encoder
        h = self.transformer_encoder(z, mask)

        # GNN layers
        if self.gnn_enabled and sector_ids is not None:
            for gnn in self.actor_gnn_layers:
                h = gnn(h, sector_ids, mask)

        # Cross-stock attention (FTRL-inspired inter-asset interaction)
        if self.cross_stock_attn is not None:
            h = self.cross_stock_attn(h, mask)

        # Actor scores
        actor_hidden = self.actor_head(h)
        scores = self.actor_score(actor_hidden).squeeze(-1)
        scores = scores / self.score_temperature
        scores = 5.0 * torch.tanh(scores / 5.0)
        neg_inf = torch.finfo(scores.dtype).min
        scores = scores.masked_fill(~mask, neg_inf)

        # Critic value
        critic_pooled = self._attention_pool(h, mask)
        value = self.critic(critic_pooled).squeeze(-1)

        # Aux heads (gradient-scaled)
        s = self.aux_grad_scale
        aux_h = h * s + h.detach() * (1.0 - s)
        aux_pred = torch.sigmoid(self.aux_head(aux_h).squeeze(-1))
        aux_pred = aux_pred.masked_fill(~mask, float("nan"))
        aux_pred_3m = torch.sigmoid(self.aux_head_3m(aux_h).squeeze(-1))
        aux_pred_3m = aux_pred_3m.masked_fill(~mask, float("nan"))
        aux_pred_vol = torch.sigmoid(self.aux_head_vol(aux_h).squeeze(-1))
        aux_pred_vol = aux_pred_vol.masked_fill(~mask, float("nan"))

        return scores, value, aux_pred, aux_pred_3m, aux_pred_vol


class PortfolioQNetwork(nn.Module):
    """Q-network for SAC: Q(state, action_weights) → scalar.

    Takes the same per-asset features as the actor plus portfolio weights
    as an extra input channel. Uses a lighter Transformer (2 layers) and
    action-weighted pooling to produce a scalar Q-value.
    """

    def __init__(
        self,
        n_assets: int = 450,
        feat_dim: int = 72,
        position_feat_dim: int = 4,
        context_dim: int = 7,
        *,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        ff_dim: int = 256,
        dropout: float = 0.1,
        sequence_emb_dim: int = 32,
        # FTRL-inspired cross-stock attention
        cross_stock_attn_enabled: bool = False,
        cross_stock_attn_heads: int = 4,
        cross_stock_attn_layers: int = 1,
    ):
        super().__init__()
        self.n_assets = n_assets
        self.d_model = d_model
        self.cross_stock_attn_enabled = cross_stock_attn_enabled
        # +1 for action weight channel
        in_dim = feat_dim + position_feat_dim + context_dim + sequence_emb_dim + 1

        self.input_proj = nn.utils.spectral_norm(nn.Linear(in_dim, d_model))
        self.layer_norm = nn.LayerNorm(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.q_head = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(d_model, 128)),
            nn.ReLU(),
            nn.utils.spectral_norm(nn.Linear(128, 64)),
            nn.ReLU(),
            nn.Linear(64, 1),  # final layer: no spectral norm (output needs free scale)
        )

        # FTRL-inspired cross-stock attention (after encoder, before pooling)
        if cross_stock_attn_enabled and cross_stock_attn_layers > 0:
            self.cross_stock_attn: CrossStockAttention | None = CrossStockAttention(
                d_model=d_model,
                num_heads=cross_stock_attn_heads,
                num_layers=cross_stock_attn_layers,
                dropout=dropout,
                ff_dim=ff_dim,
            )
        else:
            self.cross_stock_attn = None

    def forward(
        self,
        x: torch.Tensor,           # (B, N, feat_dim)
        w_state: torch.Tensor,     # (B, N, 4)
        context: torch.Tensor,     # (B, C)
        mask: torch.Tensor,        # (B, N)
        seq_emb: torch.Tensor,     # (B, N, seq_emb_dim)
        action_weights: torch.Tensor,  # (B, N) portfolio weights
    ) -> torch.Tensor:
        """Returns: Q-value (B,)."""
        b, n, _ = x.shape
        c_rep = context.unsqueeze(1).expand(-1, n, -1)
        aw = action_weights.unsqueeze(-1)  # (B, N, 1)
        z = torch.cat([x, w_state, c_rep, seq_emb, aw], dim=-1)

        h = self.input_proj(z)
        h = self.layer_norm(h)
        h = self.encoder(h, src_key_padding_mask=~mask)

        # Cross-stock attention (FTRL-inspired inter-asset interaction)
        if self.cross_stock_attn is not None:
            h = self.cross_stock_attn(h, mask)

        # Action-weighted pooling: weight each asset's representation by its
        # portfolio weight, then sum. This lets the Q-network focus on the
        # assets that matter most in the portfolio.
        aw_safe = action_weights.unsqueeze(-1).clamp(min=0.0)
        aw_sum = aw_safe.sum(dim=1, keepdim=True).clamp(min=1e-8)
        pooled = (h * aw_safe / aw_sum).sum(dim=1)  # (B, d_model)

        return self.q_head(pooled).squeeze(-1)  # (B,)
