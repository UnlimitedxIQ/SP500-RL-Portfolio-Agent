from __future__ import annotations

import torch

from sp500_rl.model import PortfolioActorCritic
from sp500_rl.model_transformer import CrossStockAttention, TransformerActorCritic, PortfolioQNetwork


def test_upgraded_model_forward_shapes() -> None:
    model = PortfolioActorCritic(
        n_assets=8,
        feat_dim=8,
        position_feat_dim=4,
        context_dim=7,
        pooling_type="attention",
        attention_heads=4,
        separate_actor_critic_trunks=True,
        set_transformer_layers=1,
        set_transformer_heads=4,
        sequence_model_type="lstm",
        sequence_feat_dim=2,
        sequence_emb_dim=16,
        gnn_enabled=True,
        gnn_layers=1,
    )
    x = torch.randn(2, 8, 8)
    w_state = torch.randn(2, 8, 4)
    context = torch.randn(2, 7)
    mask = torch.tensor(
        [[True, True, True, True, False, False, False, False], [True, True, True, True, True, True, True, True]],
        dtype=torch.bool,
    )
    seq_x = torch.randn(2, 8, 63, 2)
    sector_ids = torch.tensor(
        [[0, 0, 1, 1, -1, -1, -1, -1], [0, 1, 2, 3, 4, 5, 6, 7]], dtype=torch.long
    )

    scores, value, aux, aux_3m, aux_vol = model(x, w_state, context, mask, seq_x=seq_x, sector_ids=sector_ids)
    assert scores.shape == (2, 8)
    assert value.shape == (2,)
    assert aux.shape == (2, 8)
    assert aux_3m.shape == (2, 8)
    assert aux_vol.shape == (2, 8)
    assert torch.isfinite(scores[0, :4]).all()


def test_attention_pool_matches_multihead_attention() -> None:
    torch.manual_seed(7)
    model = PortfolioActorCritic(
        n_assets=8,
        feat_dim=8,
        position_feat_dim=4,
        context_dim=7,
        pooling_type="attention",
        attention_heads=4,
        separate_actor_critic_trunks=True,
        set_transformer_layers=0,
        sequence_model_type="none",
        gnn_enabled=False,
    ).eval()
    h = torch.randn(3, 8, 128)
    mask = torch.tensor(
        [
            [True, True, True, False, False, False, False, False],
            [True, True, True, True, True, True, True, True],
            [False, False, False, False, False, False, False, False],
        ],
        dtype=torch.bool,
    )

    direct = model._masked_attention_pool(h, mask, is_actor=True)

    query = model.actor_query.expand(h.size(0), 1, -1)
    pooled, _ = model.actor_pool(
        query=query,
        key=h,
        value=h,
        key_padding_mask=~mask,
        need_weights=False,
    )
    pooled = pooled[:, 0, :]
    pooled[~mask.any(dim=1)] = 0.0

    assert torch.allclose(direct, pooled, atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# FTRL-inspired cross-stock attention tests
# ---------------------------------------------------------------------------

def test_cross_stock_attention_forward_shapes() -> None:
    """CrossStockAttention preserves (B, N, d_model) shape."""
    torch.manual_seed(42)
    B, N, D = 2, 8, 64
    csa = CrossStockAttention(d_model=D, num_heads=4, num_layers=1)
    h = torch.randn(B, N, D)
    mask = torch.ones(B, N, dtype=torch.bool)
    mask[0, 5:] = False  # first batch: 5 active assets

    out = csa(h, mask)
    assert out.shape == (B, N, D), f"Expected ({B},{N},{D}), got {out.shape}"
    assert torch.isfinite(out[0, :5]).all(), "Active asset outputs should be finite"


def test_transformer_actor_critic_cross_attn_enabled() -> None:
    """TransformerActorCritic with cross_stock_attn_enabled=True runs forward without error."""
    torch.manual_seed(0)
    N = 8
    model = TransformerActorCritic(
        n_assets=N,
        feat_dim=8,
        position_feat_dim=4,
        context_dim=7,
        d_model=64,
        nhead=4,
        num_layers=2,
        ff_dim=128,
        dropout=0.0,
        sequence_model_type="none",
        sequence_emb_dim=16,
        gnn_enabled=False,
        cross_stock_attn_enabled=True,
        cross_stock_attn_heads=4,
        cross_stock_attn_layers=1,
    ).eval()

    assert model.cross_stock_attn is not None, "cross_stock_attn should be instantiated"

    x = torch.randn(2, N, 8)
    w_state = torch.randn(2, N, 4)
    context = torch.randn(2, 7)
    mask = torch.ones(2, N, dtype=torch.bool)
    mask[0, 6:] = False

    scores, value, aux, aux_3m, aux_vol = model(x, w_state, context, mask)
    assert scores.shape == (2, N)
    assert value.shape == (2,)
    assert torch.isfinite(scores[0, :6]).all()


def test_transformer_actor_critic_cross_attn_disabled() -> None:
    """cross_stock_attn_enabled=False means cross_stock_attn is None."""
    model = TransformerActorCritic(
        n_assets=4,
        feat_dim=4,
        position_feat_dim=4,
        context_dim=7,
        d_model=32,
        nhead=4,
        num_layers=1,
        sequence_model_type="none",
        sequence_emb_dim=16,
        gnn_enabled=False,
        cross_stock_attn_enabled=False,
    )
    assert model.cross_stock_attn is None


def test_portfolio_q_network_cross_attn_enabled() -> None:
    """PortfolioQNetwork with cross_stock_attn_enabled=True produces scalar Q-values."""
    torch.manual_seed(1)
    N = 6
    qnet = PortfolioQNetwork(
        n_assets=N,
        feat_dim=8,
        position_feat_dim=4,
        context_dim=7,
        d_model=64,
        nhead=4,
        num_layers=2,
        ff_dim=128,
        dropout=0.0,
        sequence_emb_dim=16,
        cross_stock_attn_enabled=True,
        cross_stock_attn_heads=4,
        cross_stock_attn_layers=1,
    ).eval()

    assert qnet.cross_stock_attn is not None

    B = 3
    x = torch.randn(B, N, 8)
    w_state = torch.randn(B, N, 4)
    context = torch.randn(B, 7)
    mask = torch.ones(B, N, dtype=torch.bool)
    seq_emb = torch.randn(B, N, 16)
    action_weights = torch.softmax(torch.randn(B, N), dim=-1)

    q = qnet(x, w_state, context, mask, seq_emb, action_weights)
    assert q.shape == (B,), f"Expected ({B},), got {q.shape}"
    assert torch.isfinite(q).all()
