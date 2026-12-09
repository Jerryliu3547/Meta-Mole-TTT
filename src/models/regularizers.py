"""
Loss functions and regularizers for Meta-MoLE-TTT.
Includes:
  - Load-balancing loss (Switch / GShard style)
  - Router Z-loss (prevents logit saturation)
  - Pairwise Subspace Orthogonality for collaborative static experts (Stage 1)
  - Dynamic Orthogonality constraint for scratchpad vs. static experts (Stage 2)
  - KL Trust Region divergence for router stability during TTT
  - Expert utilization entropy for collapse monitoring
"""

import math
from typing import Optional

import torch
import torch.nn.functional as F


def compute_load_balancing_loss(
    gates: torch.Tensor,
    num_experts: Optional[int] = None,
) -> torch.Tensor:
    """
    Computes Switch/GShard load-balancing auxiliary loss:
      L_bal = N * sum_{i=1}^N (f_i * P_i)
    where:
      f_i is the fraction of tokens routed to expert i as top-1 (detached),
      P_i is the average routing probability for expert i.

    Args:
        gates: Router softmax probabilities [..., N] or [..., N+1]
        num_experts: Number of experts to consider (defaults to gates.shape[-1])
    """
    if num_experts is None:
        num_experts = gates.shape[-1]

    # Focus on the specified experts
    curr_gates = gates[..., :num_experts].reshape(-1, num_experts)
    num_tokens = curr_gates.shape[0]

    if num_tokens == 0:
        return torch.tensor(0.0, device=gates.device)

    # Top-1 expert per token
    top1 = torch.argmax(curr_gates, dim=-1)  # [num_tokens]

    # Fraction of tokens assigned to each expert
    counts = torch.bincount(top1, minlength=num_experts).float()
    f = (counts / num_tokens).detach()

    # Mean probability per expert
    P = curr_gates.mean(dim=0)

    # Loss is N * sum(f_i * P_i)
    return float(num_experts) * torch.sum(f * P)


def compute_router_z_loss(logits: torch.Tensor) -> torch.Tensor:
    """
    Router Z-Loss penalizes large log-sum-exp logits to prevent softmax saturation:
      L_z = (1 / (B * S)) * sum_{b, s} (log sum_i exp(z_{b, s, i}))^2

    Args:
        logits: Unnormalized or temperature-scaled router logits [...]
    """
    log_z = torch.logsumexp(logits, dim=-1)
    return torch.mean(log_z**2)


def compute_static_orthogonality_loss(
    A_static: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Pairwise Subspace Orthogonality Loss for Stage 1 static collaborative experts:
      L_ortho_static = sum_{1 <= i < j <= N} || A_hat_i @ A_hat_j^T ||_F^2
    where:
      A_hat_i = A_i / (||A_i||_F + eps)

    Args:
        A_static: Static expert down-projections of shape [N, r, d_in]
    """
    N, r, d_in = A_static.shape
    if N <= 1:
        return torch.tensor(0.0, device=A_static.device)

    # Compute Frobenius norms per expert: [N, 1, 1]
    norms = torch.norm(A_static, p="fro", dim=(1, 2), keepdim=True) + eps
    A_hat = A_static / norms  # [N, r, d_in]

    # Pairwise cross-expert product: [N, N, r, r]
    # cross[i, j] = A_hat[i] @ A_hat[j].T
    cross = torch.einsum("ird,jsd->ijsr", A_hat, A_hat)

    # Squared Frobenius norm for each pair (i, j): [N, N]
    frob_sq = torch.sum(cross**2, dim=(-2, -1))

    # Mask upper triangular (i < j)
    mask = torch.triu(torch.ones(N, N, device=A_static.device, dtype=torch.bool), diagonal=1)
    return frob_sq[mask].sum()


def compute_dynamic_orthogonality_loss(
    A_dyn: torch.Tensor,
    A_static: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Dynamic Orthogonality Constraint for Stage 2 inner loop:
      L_ortho_dyn = sum_{i=1}^N || A_dyn @ A_hat_i^T ||_F^2
    Forces the dynamic scratchpad down-projection to be orthogonal to the span of
    all static collaborative experts.

    Args:
        A_dyn: Dynamic scratchpad down-projection of shape [r, d_in]
        A_static: Static expert down-projections of shape [N, r, d_in]
    """
    norms = torch.norm(A_static, p="fro", dim=(1, 2), keepdim=True) + eps
    A_hat = A_static / norms  # [N, r, d_in]

    # cross[i] = A_dyn @ A_hat[i].T -> shape [N, r_static, r_dyn]
    cross = torch.einsum("qd,nid->niq", A_dyn, A_hat)
    return torch.sum(cross**2)


def compute_kl_trust_region_loss(
    gates_curr: torch.Tensor,
    gates_ref: torch.Tensor,
    eps: float = 1e-12,
    num_static_experts: Optional[int] = None,
) -> torch.Tensor:
    """
    KL Trust Region Loss between current router probabilities and reference router:
      D_KL(gates_curr || gates_ref) = sum_i gates_curr_i * log(gates_curr_i / gates_ref_i)
    When num_static_experts is provided, computes conditional KL over the first N static
    anchor experts so the (N+1)-th dynamic scratchpad gate can open freely without penalty.

    Args:
        gates_curr: Current router probabilities [..., N] or [..., N+1]
        gates_ref: Reference router probabilities at episode start [..., N] or [..., N+1]
        num_static_experts: Optional number of static experts N to anchor
    """
    if num_static_experts is not None and gates_curr.shape[-1] > num_static_experts:
        p_raw = gates_curr[..., :num_static_experts].clamp(min=eps)
        q_raw = gates_ref[..., :num_static_experts].clamp(min=eps)
        p = p_raw / p_raw.sum(dim=-1, keepdim=True).clamp(min=eps)
        q = q_raw / q_raw.sum(dim=-1, keepdim=True).clamp(min=eps)
    else:
        p = gates_curr.clamp(min=eps)
        q = gates_ref.clamp(min=eps)
    kl = (p * (torch.log(p) - torch.log(q))).sum(dim=-1).mean()
    return kl


def compute_expert_entropy(gates: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    Computes the entropy of the mean routing distribution across tokens:
      H = -sum_i P_i * log(P_i)
    Useful for detecting and monitoring expert collapse.
    """
    P = gates.reshape(-1, gates.shape[-1]).mean(dim=0).clamp(min=eps)
    return -torch.sum(P * torch.log(P))


def compute_surprise_weighted_clm_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    min_weight: float = 0.5,
    max_weight: float = 3.0,
) -> torch.Tensor:
    """
    Domain-agnostic surprise-weighted Causal Language Modeling (CLM) loss.
    Up-weights high-NLL tokens (novel entities, numbers, rare facts) up to `max_weight`
    relative to predictable filler tokens (`min_weight`), using detached weights so the
    mean weight equals 1.0 and gradient scale stays well-behaved.
    """
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    flat_labels = shift_labels.view(-1)
    valid_mask = flat_labels != -100
    if not valid_mask.any():
        return logits.sum() * 0.0

    per_tok_nll = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        flat_labels,
        ignore_index=-100,
        reduction="none",
    )
    valid_nll = per_tok_nll[valid_mask]
    with torch.no_grad():
        # Floor mean_nll at 0.5 so nearly-memorized short passages smoothly revert toward uniform 1.0 weights
        mean_nll = valid_nll.mean().clamp(min=0.5)
        raw_w = torch.clamp(valid_nll / mean_nll, min=min_weight, max=max_weight)
        weights = raw_w / raw_w.mean().clamp(min=1e-6)
    return (valid_nll * weights).mean()


def compute_adaptive_inner_steps(
    num_chunks: int,
    scale: float = 3.5,
    min_steps: int = 3,
    max_steps: int = 14,
) -> int:
    """
    Chunk-adaptive write depth K(M) = clamp(round(scale * sqrt(M)), min_steps, max_steps).
    Under unit-Frobenius step normalization across M accumulated chunks, scaling steps by sqrt(M)
    equalizes per-chunk write energy from 1-chunk passages (K=4) to long chapters (K=14).
    """
    m = max(1, int(num_chunks))
    raw_k = int(float(scale) * math.sqrt(m) + 0.5)
    return max(int(min_steps), min(int(max_steps), raw_k))


@torch.no_grad()
def compute_contextual_tail_nll(
    logits: torch.Tensor,
    labels: torch.Tensor,
    tail_frac: float = 0.10,
    skip_prefix: int = 4,
    min_tail_tokens: int = 8,
) -> float:
    """
    Computes the mean NLL of the top `tail_frac` (default 10%) most surprising contextualized tokens
    in a chunk mini-batch, skipping the first `skip_prefix` cold-start boundary positions of each
    chunk (when valid chunk length > 16) so irreducible 1-3 word prefix entropy never masks saturation.
    """
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    bsz, seq_len, vocab_sz = shift_logits.shape
    per_tok_nll = F.cross_entropy(
        shift_logits.view(-1, vocab_sz),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view(bsz, seq_len)

    pooled = []
    for b in range(bsz):
        row_valid = shift_labels[b] != -100
        row_nll = per_tok_nll[b][row_valid]
        if row_nll.numel() > 16 and skip_prefix > 0:
            row_nll = row_nll[skip_prefix:]
        if row_nll.numel() > 0:
            pooled.append(row_nll)

    if not pooled:
        return 0.0
    all_nll = torch.cat(pooled, dim=0)
    k = min(all_nll.numel(), max(int(min_tail_tokens), int(math.ceil(tail_frac * all_nll.numel()))))
    top_vals, _ = torch.topk(all_nll, k=k)
    return float(top_vals.mean().item())


@torch.no_grad()
def newton_schulz_orthogonalize(
    mat: torch.Tensor,
    ns_steps: int = 5,
    col_rms_floor: float = 0.15,
) -> torch.Tensor:
    """
    Muon-style quintic Newton-Schulz spectral orthogonalization for fast-weight updates M [d_out, r_dyn].
    1. Smoothly damps near-empty sparse ReLU2 columns below `col_rms_floor * mean_col_norm` so dead-slot
       noise is not amplified to singular value 1.
    2. Runs `ns_steps=5` quintic iterations (a=3.4445, b=-4.7750, c=2.0315) in float32 using the compact
       <= 64x64 Gram matrix, equalizing rare single-mention facts with repeated dominant entities.
    3. Post-normalizes to unit Frobenius norm 1.0 so per-layer `softplus(raw_eta_B_dyn)` remains scale-exact.
    """
    orig_dtype = mat.dtype
    m_fp32 = mat.detach().float()
    if col_rms_floor > 0.0 and m_fp32.ndim == 2:
        col_norms = torch.norm(m_fp32, p=2, dim=0, keepdim=True)  # [1, r_dyn]
        mean_col_norm = col_norms.mean()
        if mean_col_norm > 1e-12:
            col_gate = torch.clamp(col_norms / (col_rms_floor * mean_col_norm), min=0.0, max=1.0)
            m_fp32 = m_fp32 * col_gate

    frob = torch.norm(m_fp32, p="fro")
    if frob < 1e-12:
        return torch.zeros_like(mat)

    x = m_fp32 / (frob + 1e-6)
    transposed = x.shape[0] < x.shape[1]
    if transposed:
        x = x.t()

    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(int(ns_steps)):
        gram = x.t() @ x
        x = a * x + x @ (b * gram + c * (gram @ gram))

    if transposed:
        x = x.t()

    out_norm = torch.norm(x, p="fro")
    if out_norm < 1e-12:
        return torch.zeros_like(mat)
    return (x / (out_norm + 1e-6)).to(orig_dtype)
