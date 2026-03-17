"""
Benchmark the four optimization changes vs. their baselines.

Usage (from repo root):
    .venv/Scripts/python scripts/benchmark_optimizations.py
"""
from __future__ import annotations

import sys, time
sys.path.insert(0, "src")

import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}\n")

def _timer(fn, n_warmup=3, n_iter=20):
    for _ in range(n_warmup):
        fn()
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        fn()
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n_iter * 1000  # ms


# ── shared dims ──────────────────────────────────────────────────────────────
B, N, K = 16, 450, 50   # 16 envs, 450 assets, 50 picks

scores = torch.randn(B, N, device=DEVICE)
mask   = torch.ones(B, N, dtype=torch.bool, device=DEVICE)

# ─────────────────────────────────────────────────────────────────────────────
# 1. sample_topk_plackett  (old sequential vs. new Gumbel-Top-K)
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("1. sample_topk_plackett  B=16  N=450  K=50")
print("=" * 60)

# --- OLD: sequential multinomial (inline, not calling the new function) ------
def _old_sample(scores, mask, k):
    b, n = scores.shape
    min_val = torch.finfo(scores.dtype).min
    logits = torch.nan_to_num(scores, nan=min_val, posinf=1e6, neginf=min_val).clone()
    selected = torch.full((b, k), -1, dtype=torch.long, device=scores.device)
    logp     = torch.zeros(b, dtype=scores.dtype, device=scores.device)
    available = mask.clone()
    for j in range(k):
        active = available.any(dim=-1)
        if not torch.any(active):
            break
        ai = active.nonzero(as_tuple=False).squeeze(-1)
        al = logits[ai].masked_fill(~available[ai], min_val)
        probs = torch.softmax(al, dim=-1)
        probs = torch.where(torch.isfinite(probs), probs, torch.zeros_like(probs))
        probs = probs * available[ai].float()
        rs = probs.sum(-1, keepdim=True)
        good = rs.squeeze(-1) > 0
        chosen = available[ai].int().argmax(-1)
        cp = torch.ones(ai.numel(), dtype=scores.dtype, device=scores.device)
        if good.any():
            pg = probs[good] / rs[good].clamp(1e-12)
            s  = torch.multinomial(pg, 1).squeeze(-1)
            chosen = chosen.clone(); chosen[good] = s
            cp = cp.clone(); cp[good] = pg.gather(1, s.unsqueeze(1)).squeeze(1)
        selected[ai, j] = chosen
        logp[ai] += torch.log(cp.clamp(1e-12))
        # *** the crashing lines ***
        available[ai, chosen] = False
        logits[ai, chosen] = min_val
    return selected, logp

from sp500_rl.training.actions import sample_topk_plackett

t_old = _timer(lambda: _old_sample(scores, mask, K), n_warmup=2, n_iter=10)
t_new = _timer(lambda: sample_topk_plackett(scores, mask, K), n_iter=50)

print(f"  OLD (sequential multinomial): {t_old:7.2f} ms")
print(f"  NEW (Gumbel-Top-K):           {t_new:7.2f} ms")
print(f"  Speedup: {t_old/t_new:.1f}x\n")


# ─────────────────────────────────────────────────────────────────────────────
# 2. log_prob_of_selected  (old logsumexp loop vs. new vectorized cumsum)
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("2. log_prob_of_selected  B=16  N=450  K=50")
print("=" * 60)

# get a valid action set from the new sampler
actions, _ = sample_topk_plackett(scores, mask, K)

# --- OLD: sequential logsumexp -----------------------------------------------
def _old_logp(scores, mask, selected_idx):
    b, n = scores.shape
    min_val = torch.finfo(scores.dtype).min
    logits = torch.nan_to_num(scores, nan=min_val, posinf=1e6, neginf=min_val).clone()
    available = mask.clone()
    out = torch.zeros(b, dtype=scores.dtype, device=scores.device)
    for j in range(selected_idx.shape[1]):
        idx  = selected_idx[:, j]
        valid = (idx >= 0) & (idx < n)
        if not valid.any():
            break
        vr  = valid.nonzero(as_tuple=False).squeeze(-1)
        vi  = idx[vr]
        ia  = available[vr].gather(1, vi.unsqueeze(1)).squeeze(1)
        vr  = vr[ia]; vi = vi[ia]
        if vr.numel() == 0:
            continue
        rl = logits[vr].masked_fill(~available[vr], min_val)
        ld = torch.logsumexp(rl, -1)
        cl = rl.gather(1, vi.unsqueeze(1)).squeeze(1)
        lc = cl - ld
        bad = ~torch.isfinite(lc)
        if bad.any():
            fb = available[vr][bad].int().argmax(-1)
            lc = lc.clone()
            lc[bad] = torch.where(fb == vi[bad],
                                   torch.zeros_like(fb, dtype=scores.dtype),
                                   torch.full_like(fb, -1e9, dtype=scores.dtype))
        out[vr] += lc
        available[vr, vi] = False
        logits[vr, vi] = min_val
    return out

from sp500_rl.training.actions import log_prob_of_selected

t_old2 = _timer(lambda: _old_logp(scores, mask, actions), n_warmup=2, n_iter=10)
t_new2 = _timer(lambda: log_prob_of_selected(scores, mask, actions), n_iter=100)

print(f"  OLD (sequential logsumexp): {t_old2:7.2f} ms")
print(f"  NEW (vectorized cumsum):    {t_new2:7.2f} ms")
print(f"  Speedup: {t_old2/t_new2:.1f}x\n")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Seq embedding: per-step LSTM vs. precomputed cache lookup
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("3. Sequence embedding  num_snaps=240  N=450  emb=32  (per rollout-step)")
print("=" * 60)

from sp500_rl.model import PortfolioActorCritic

NUM_SNAPS = 240
SEQ_L, SEQ_F, SEQ_EMB = 63, 2, 32

model = PortfolioActorCritic(
    n_assets=N, sequence_model_type="lstm",
    sequence_feat_dim=SEQ_F, sequence_emb_dim=SEQ_EMB,
).to(DEVICE).eval()

# Simulate one rollout step: B=16 envs, each at a different snapshot
env_positions = list(range(B))
seq_x_batch = torch.randn(B, N, SEQ_L, SEQ_F, device=DEVICE)

# Cache: precompute all 240 snapshot embeddings
all_seq_x = torch.randn(NUM_SNAPS, N, SEQ_L, SEQ_F, device=DEVICE)

def _precompute_cache():
    chunks = []
    with torch.no_grad():
        for s in range(0, NUM_SNAPS, 64):
            chunks.append(model.sequence_encoder(all_seq_x[s:s+64]).float())
    return torch.cat(chunks, dim=0)

def _lookup_step(cache):
    idx_t = torch.as_tensor(env_positions, dtype=torch.long, device=DEVICE)
    return cache.index_select(0, idx_t)

cache = _precompute_cache()

# OLD: run LSTM every rollout step (120 steps per update = 120 calls)
def _old_seq():
    with torch.no_grad():
        for _ in range(120):
            model.sequence_encoder(seq_x_batch)

# NEW: precompute once + 120 index_select lookups
def _new_seq():
    c = _precompute_cache()
    with torch.no_grad():
        for _ in range(120):
            _lookup_step(c)

t_old3 = _timer(_old_seq, n_warmup=1, n_iter=5)
t_new3 = _timer(_new_seq, n_warmup=1, n_iter=5)

print(f"  OLD (LSTM × 120 steps):         {t_old3:7.1f} ms / update")
print(f"  NEW (precompute once + lookups): {t_new3:7.1f} ms / update")
print(f"  Speedup: {t_old3/t_new3:.1f}x\n")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Simulator loop: sequential vs. ThreadPoolExecutor (mock sim)
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("4. Simulator loop  num_envs=16  (mock 5 ms numpy work each)")
print("=" * 60)

import numpy as np
from concurrent.futures import ThreadPoolExecutor

def _mock_sim_step(env_idx):
    # simulate ~5 ms of numpy work (water-filling projection + return lookup)
    a = np.random.randn(N, N)
    _ = np.linalg.solve(a, np.random.randn(N))
    return env_idx

NUM_ENVS = 16

def _sequential():
    for i in range(NUM_ENVS):
        _mock_sim_step(i)

pool = ThreadPoolExecutor(max_workers=8)
def _parallel():
    futs = [pool.submit(_mock_sim_step, i) for i in range(NUM_ENVS)]
    for f in futs:
        f.result()

t_seq = _timer(_sequential, n_warmup=3, n_iter=20)
t_par = _timer(_parallel,   n_warmup=3, n_iter=20)

print(f"  OLD (sequential, 16 envs): {t_seq:7.1f} ms")
print(f"  NEW (ThreadPoolExecutor):  {t_par:7.1f} ms")
print(f"  Speedup: {t_seq/t_par:.1f}x\n")

pool.shutdown(wait=False)

# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"  Sampling (sample_topk_plackett):  {t_old/t_new:.1f}x faster")
print(f"  LogProb  (log_prob_of_selected):  {t_old2/t_new2:.1f}x faster")
print(f"  Seq emb cache (per rollout):      {t_old3/t_new3:.1f}x faster")
print(f"  Sim loop (ThreadPoolExecutor):    {t_seq/t_par:.1f}x faster")
