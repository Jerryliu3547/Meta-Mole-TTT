"""
Stage 2 Bi-Level FOMAML + Meta-SGD Trainer for Meta-MoLE-TTT.
Implements the First-Order MAML inner loop with detached gradients and
Meta-SGD step size learning without second-order Hessian overhead.
"""

from contextlib import nullcontext
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW

from ..data.episodic_collator import EpisodicTaskBatch
from ..models.model_wrapper import MetaMoLEModel
from ..models.regularizers import (
    compute_adaptive_inner_steps,
    compute_contextual_tail_nll,
    compute_dynamic_orthogonality_loss,
    compute_kl_trust_region_loss,
    compute_surprise_weighted_clm_loss,
    newton_schulz_orthogonalize,
)


def _math_sdpa_context():
    """
    Solution 2: Forces PyTorch's MATH SDPA backend so second-order backward (`create_graph=True`)
    through the final inner-loop write step succeeds without triggering FlashAttention's
    unimplemented double-backward kernel.
    """
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        return sdpa_kernel(SDPBackend.MATH)
    except Exception:
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "sdp_kernel"):
            return torch.backends.cuda.sdp_kernel(
                enable_flash=False, enable_math=True, enable_mem_efficient=False
            )
        return nullcontext()


class Stage2FOMAMLTrainer:
    """
    Bi-Level FOMAML + Meta-SGD Trainer for Stage 2.
    Adapts the router gate and dynamic scratchpad on the support set,
    and meta-updates the gate initialization, scratchpad basis, and inner step sizes on the query set.
    """

    def __init__(
        self,
        model: MetaMoLEModel,
        episodes: List[EpisodicTaskBatch],
        inner_steps: int = 3,
        meta_lr_gate: float = 2e-4,
        meta_lr_scratchpad: float = 2e-4,
        meta_lr_eta: float = 1e-3,
        meta_lr_reader: float = 5e-4,
        gamma_kl: float = 0.1,
        gamma_ortho: float = 0.05,
        lambda_kl: float = 0.1,
        lambda_cd: float = 0.0,
        cd_temp: float = 1.5,
        cd_top_k: int = 32,
        meta_batch_size: int = 2,
        total_episodes: int = 1000,
        inner_chunk_batch_size: int = 2,
        maml_mode: str = "fomaml",
        inner_opt: str = "adam",
        accum_chunks: bool = True,
        surprise_weighting: bool = True,
        adapt_only_b_dyn: bool = True,
        write_bridge_mode: str = "step0_st",
        inner_weight_decay: float = 0.02,
        target_inner_ce: float = 0.40,
        target_tail_nll: float = 1.80,
        adaptive_inner_steps: bool = False,
        adaptive_step_scale: float = 3.5,
        inner_grad_clip: float = 1.0,
        outer_grad_clip: float = 1.0,
        logging_episodes: int = 10,
        save_episodes: int = 200,
        output_dir: str = "checkpoints/stage2",
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.episodes = episodes
        self.inner_steps = inner_steps
        self.gamma_kl = gamma_kl
        self.gamma_ortho = gamma_ortho
        self.lambda_kl = lambda_kl
        self.lambda_cd = float(lambda_cd)
        self.cd_temp = float(cd_temp)
        self.cd_top_k = max(1, int(cd_top_k))
        self.meta_batch_size = meta_batch_size
        self.total_episodes = total_episodes
        self.inner_chunk_batch_size = max(1, int(inner_chunk_batch_size))
        self.maml_mode = (maml_mode or "fomaml").strip().lower()
        if self.maml_mode not in ("fomaml", "full"):
            raise ValueError(f"Unsupported maml_mode='{maml_mode}'. Choose 'fomaml' or 'full'.")
        self.inner_opt = (inner_opt or "adam").strip().lower()
        if self.inner_opt not in ("muon", "adam", "sgd"):
            raise ValueError(f"Unsupported inner_opt='{inner_opt}'. Choose 'muon', 'adam', or 'sgd'.")
        self.accum_chunks = bool(accum_chunks)
        self.surprise_weighting = bool(surprise_weighting)
        self.adapt_only_b_dyn = bool(adapt_only_b_dyn)
        self.write_bridge_mode = (write_bridge_mode or "step0_st").strip().lower()
        if self.write_bridge_mode not in ("step0_st", "last_step"):
            raise ValueError(f"Unsupported write_bridge_mode='{write_bridge_mode}'. Choose 'step0_st' or 'last_step'.")
        self.inner_weight_decay = float(inner_weight_decay)
        self.target_inner_ce = float(target_inner_ce)
        self.target_tail_nll = float(target_tail_nll)
        self.adaptive_inner_steps = bool(adaptive_inner_steps)
        self.adaptive_step_scale = float(adaptive_step_scale)
        self.inner_grad_clip = inner_grad_clip
        self._last_inner_stats: Dict[str, float] = {}
        self.outer_grad_clip = outer_grad_clip
        self.logging_episodes = logging_episodes
        self.save_episodes = save_episodes
        self.output_dir = output_dir

        if device is None:
            self.device = next(self.model.parameters()).device
        else:
            self.device = device
            self.model.to(self.device)

        # Build meta-optimizer for outer loop
        # Parameters to meta-learn: router_weight, router_bias, A_dyn, raw_eta_*, and optional Meta-Reader (A_reader, B_reader)
        gate_meta_params = []
        scratchpad_meta_params = []
        eta_meta_params = []
        reader_meta_params = []

        def _zero_last_row_hook(grad: torch.Tensor) -> torch.Tensor:
            g = grad.clone()
            g[-1] = 0.0
            return g

        for layer in self.model.mole_layers:
            if layer.router_weight.requires_grad:
                gate_meta_params.extend([layer.router_weight, layer.router_bias])
                if not layer.is_ttt_layer:
                    # Keep dead N+1 scratchpad gate shut (-20.0) on non-TTT lower layers
                    layer.router_weight.register_hook(_zero_last_row_hook)
                    layer.router_bias.register_hook(_zero_last_row_hook)
            if layer.use_meta_reader and layer.A_reader.requires_grad:
                reader_meta_params.extend([layer.A_reader, layer.B_reader])
            if layer.is_ttt_layer:
                scratchpad_meta_params.append(layer.A_dyn)
                if self.adapt_only_b_dyn:
                    layer.raw_eta_gate.requires_grad = False
                    layer.raw_eta_A_dyn.requires_grad = False
                    eta_meta_params.append(layer.raw_eta_B_dyn)
                else:
                    eta_meta_params.extend([layer.raw_eta_gate, layer.raw_eta_A_dyn, layer.raw_eta_B_dyn])

        param_groups = [
            {"params": gate_meta_params, "lr": meta_lr_gate, "weight_decay": 0.0},
            {"params": scratchpad_meta_params, "lr": meta_lr_scratchpad, "weight_decay": 0.01},
            {"params": eta_meta_params, "lr": meta_lr_eta, "weight_decay": 0.0},
        ]
        if reader_meta_params:
            param_groups.append({"params": reader_meta_params, "lr": meta_lr_reader, "weight_decay": 0.05})

        self.outer_optimizer = AdamW(param_groups)
        total_opt_steps = max(1, self.total_episodes // max(1, self.meta_batch_size))
        self.outer_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.outer_optimizer,
            T_max=total_opt_steps,
            eta_min=meta_lr_gate * 0.1,
        )

    def _execute_inner_loop(
        self,
        support_batch: Dict[str, torch.Tensor],
    ) -> List[Dict[str, torch.Tensor]]:
        """
        Executes k inner-loop adaptation steps on the support context S_m.
        Returns the adapted parameter dictionary per TTT layer.
        Uses detached gradients with softplus(eta) to enable first-order Meta-SGD gradient flow.
        """
        s_input_ids = support_batch["input_ids"].to(self.device)
        s_mask = support_batch["attention_mask"].to(self.device)
        s_labels = support_batch["labels"].to(self.device)

        num_chunks = s_input_ids.shape[0]
        chunk_bs = min(self.inner_chunk_batch_size, num_chunks)
        chunk_slices = [
            (start, min(start + chunk_bs, num_chunks))
            for start in range(0, num_chunks, chunk_bs)
        ]
        num_mini_batches = len(chunk_slices)
        if self.adaptive_inner_steps and self.accum_chunks and self.inner_steps > 0:
            total_inner_steps = compute_adaptive_inner_steps(num_chunks, scale=self.adaptive_step_scale)
        else:
            total_inner_steps = self.inner_steps if self.accum_chunks else max(self.inner_steps, num_mini_batches)

        # Phase separation: disable query-only Meta-Reader during inner-loop raw prose CLM so
        # short-answer/<|im_end|> reader specialization never corrupts plain-text CLM perplexity!
        prev_reader_flags = [l.reader_enabled for l in self.model.mole_layers]
        self.model.set_reader_enabled(False)
        try:
            return self._execute_inner_loop_core(s_input_ids, s_mask, s_labels, chunk_slices, total_inner_steps)
        finally:
            for l, flag in zip(self.model.mole_layers, prev_reader_flags):
                l.reader_enabled = flag

    def _execute_inner_loop_core(
        self,
        s_input_ids: torch.Tensor,
        s_mask: torch.Tensor,
        s_labels: torch.Tensor,
        chunk_slices: List[Any],
        total_inner_steps: int,
    ) -> List[Dict[str, torch.Tensor]]:
        num_mini_batches = len(chunk_slices)
        beta1 = 0.6 if self.inner_opt == "adam" else 0.5
        beta2 = 0.98
        is_full_maml = (self.maml_mode == "full")
        inner_ce_start: Optional[float] = None
        inner_ce_end: float = 0.0
        gate_dyn_vals: List[float] = []

        # Fast-path v4 mode: Adapt ONLY B_dyn in the inner loop (A_dyn, router, Meta-Reader are pure outer slow weights)
        if self.adapt_only_b_dyn:
            self.model.reset_adapted_params()
            ttt_layers = [layer for layer in self.model.mole_layers if layer.is_ttt_layer]
            num_ttt = max(1, len(ttt_layers))
            b_fast = [torch.zeros_like(l.B_dyn).requires_grad_(True) for l in ttt_layers]
            b_bridge = [torch.zeros_like(l.B_dyn) for l in ttt_layers]
            m_b = [torch.zeros_like(l.B_dyn) for l in ttt_layers]
            v_b = [torch.zeros_like(l.B_dyn) for l in ttt_layers]

            for step_t in range(total_inner_steps):
                is_first_step = (step_t == 0)
                is_last_step = (step_t == total_inner_steps - 1)
                if is_full_maml:
                    retain_step_graph = True
                elif self.write_bridge_mode == "step0_st":
                    retain_step_graph = is_first_step
                else:
                    retain_step_graph = is_last_step

                if total_inner_steps > 1:
                    cos_decay = 0.50 + 0.50 * 0.5 * (1.0 + math.cos(math.pi * step_t / (total_inner_steps - 1)))
                else:
                    cos_decay = 1.0

                step_phi: List[Dict[str, torch.Tensor]] = []
                active_b_tensors: List[torch.Tensor] = []
                for t_i, layer in enumerate(ttt_layers):
                    if is_full_maml and step_t > 0:
                        b_in = b_bridge[t_i]
                    elif retain_step_graph:
                        b_in = b_fast[t_i].detach().requires_grad_(True)
                    else:
                        b_in = b_fast[t_i]

                    active_b_tensors.append(b_in)
                    if retain_step_graph:
                        # Live router_weight, router_bias, and A_dyn so Step-0 (or Full MAML) differentiates into them
                        step_phi.append({"B_dyn": b_in})
                    else:
                        # Detach slow weights on non-bridged steps so zero second-order graph is constructed
                        step_phi.append({
                            "router_weight": layer.router_weight.detach(),
                            "router_bias": layer.router_bias.detach(),
                            "A_dyn": layer.A_dyn.detach(),
                            "B_dyn": b_in,
                        })

                self.model.set_adapted_params(step_phi)

                mb_indices = list(range(num_mini_batches)) if self.accum_chunks else [step_t % num_mini_batches]
                denom_mb = float(len(mb_indices))
                accum_grads: List[Optional[torch.Tensor]] = [None] * len(active_b_tensors)
                step_ce_sum = 0.0
                max_mb_ce = 0.0
                max_mb_tail_nll = 0.0

                sdpa_ctx = _math_sdpa_context() if retain_step_graph else nullcontext()
                self.model.set_detach_reader(not retain_step_graph)
                try:
                    with sdpa_ctx:
                        for mb_idx in mb_indices:
                            c_start, c_end = chunk_slices[mb_idx]
                            mb_input_ids = s_input_ids[c_start:c_end]
                            mb_mask = s_mask[c_start:c_end]
                            mb_labels = s_labels[c_start:c_end]

                            if self.surprise_weighting:
                                s_out = self.model(input_ids=mb_input_ids, attention_mask=mb_mask)
                                s_ce_loss = compute_surprise_weighted_clm_loss(s_out.logits, mb_labels)
                            else:
                                s_out = self.model(input_ids=mb_input_ids, attention_mask=mb_mask, labels=mb_labels)
                                s_ce_loss = s_out.loss

                            mb_ce_val = float(s_ce_loss.detach().item())
                            step_ce_sum += mb_ce_val
                            if mb_ce_val > max_mb_ce:
                                max_mb_ce = mb_ce_val
                            if self.target_tail_nll > 0.0:
                                mb_tail = compute_contextual_tail_nll(s_out.logits, mb_labels)
                                if mb_tail > max_mb_tail_nll:
                                    max_mb_tail_nll = mb_tail

                            for l_idx, layer in enumerate(self.model.mole_layers):
                                if layer.is_ttt_layer and l_idx < len(s_out.router_gates_list):
                                    g_layer = s_out.router_gates_list[l_idx]
                                    if g_layer.shape[-1] > layer.num_experts:
                                        gate_dyn_vals.append(float(g_layer[..., layer.num_experts].detach().mean().item()))

                            mb_loss = s_ce_loss / denom_mb
                            mb_grads = torch.autograd.grad(
                                mb_loss,
                                active_b_tensors,
                                create_graph=retain_step_graph,
                                allow_unused=True,
                            )
                            for g_i, g_val in enumerate(mb_grads):
                                if g_val is not None:
                                    g_to_add = g_val if retain_step_graph else g_val.detach()
                                    accum_grads[g_i] = g_to_add if accum_grads[g_i] is None else (accum_grads[g_i] + g_to_add)
                finally:
                    self.model.set_detach_reader(False)

                mean_step_ce = step_ce_sum / denom_mb
                if inner_ce_start is None:
                    inner_ce_start = mean_step_ce
                inner_ce_end = mean_step_ce

                # Smooth saturation brake keyed on contextualized top-10% entity tail NLL (threshold ~1.8)
                if step_t > 0 and self.target_tail_nll > 0.0:
                    step_scale = min(1.0, max(0.10, max_mb_tail_nll / self.target_tail_nll))
                elif step_t > 0 and self.target_inner_ce > 0.0:
                    step_scale = min(1.0, max(0.10, max_mb_ce / self.target_inner_ce))
                else:
                    step_scale = 1.0
                b_decay = 1.0 - self.inner_weight_decay

                for t_i, layer in enumerate(ttt_layers):
                    eta_curr = F.softplus(layer.raw_eta_B_dyn) * (cos_decay * step_scale)
                    g_curr = accum_grads[t_i]
                    if g_curr is None:
                        g_curr = torch.zeros_like(layer.B_dyn)

                    m_prev = m_b[t_i]
                    v_prev = v_b[t_i]

                    if self.inner_opt == "muon":
                        g_det = g_curr.detach()
                        g_in = g_curr if retain_step_graph else g_det
                        m_next = beta1 * m_prev + (1.0 - beta1) * g_in
                        m_hat = m_next / (1.0 - (beta1 ** (step_t + 1)))
                        muon_dir = newton_schulz_orthogonalize(m_hat.detach(), ns_steps=5, col_rms_floor=0.15)
                        if retain_step_graph:
                            # Straight-Through Muon: exact orthogonalized forward write, clean positive-definite backward
                            steep_dir = m_hat / (torch.norm(m_hat.detach(), p="fro") + 1e-6)
                            step_dir = steep_dir + (muon_dir - steep_dir).detach()
                        else:
                            step_dir = muon_dir
                        m_b[t_i] = m_next if is_full_maml else m_next.detach()
                    elif self.inner_opt == "adam":
                        g_det = g_curr.detach()
                        g_in = g_curr if retain_step_graph else g_det
                        m_next = beta1 * m_prev + (1.0 - beta1) * g_in
                        v_next = beta2 * v_prev + (1.0 - beta2) * (g_det ** 2)

                        if step_t == 0:
                            # Pure Frobenius steepest descent on Step 0 preserves surprise-weighted & ReLU2 ratios
                            # and eliminates 1/|g| meta-gradient inversion in step0_st backward!
                            g_norm = torch.norm(g_det, p="fro") + 1e-6
                            step_dir = g_in / g_norm
                        else:
                            m_hat = m_next / (1.0 - (beta1 ** (step_t + 1)))
                            v_hat = v_next / (1.0 - (beta2 ** (step_t + 1)))
                            rms_g = torch.sqrt(torch.mean(g_det ** 2))
                            denom = torch.maximum(torch.sqrt(v_hat), 0.25 * rms_g) + 1e-6
                            raw_adam = m_hat / denom
                            adam_norm = torch.norm(raw_adam.detach(), p="fro") + 1e-6
                            step_dir = raw_adam / adam_norm

                        m_b[t_i] = m_next if is_full_maml else m_next.detach()
                        v_b[t_i] = v_next.detach()
                    else:
                        g_norm = torch.norm(g_curr.detach(), p="fro") + 1e-6
                        g_in = (g_curr / g_norm) if retain_step_graph else (g_curr.detach() / g_norm)
                        v_live = beta1 * m_prev + (1.0 - beta1) * g_in
                        v_live_norm = torch.norm(v_live.detach(), p="fro") + 1e-6
                        step_dir = torch.clamp(v_live / v_live_norm, -self.inner_grad_clip, self.inner_grad_clip)
                        m_b[t_i] = v_live if is_full_maml else v_live.detach()

                    if is_full_maml:
                        b_bridge[t_i] = b_decay * b_bridge[t_i] - eta_curr * step_dir
                        b_fast[t_i] = b_bridge[t_i]
                    elif retain_step_graph:
                        b_bridge[t_i] = b_decay * b_bridge[t_i] - eta_curr * step_dir
                        b_fast[t_i] = (b_decay * b_fast[t_i].detach() - eta_curr.detach() * step_dir.detach()).requires_grad_(True)
                    else:
                        # Keep scalar eta_curr attached for exact K-step step-size gradient with O(1) memory
                        b_bridge[t_i] = b_decay * b_bridge[t_i] - eta_curr * step_dir.detach()
                        b_fast[t_i] = (b_decay * b_fast[t_i].detach() - eta_curr.detach() * step_dir.detach()).requires_grad_(True)

            self._last_inner_stats = {
                "inner_ce_start": inner_ce_start if inner_ce_start is not None else 0.0,
                "inner_ce_end": inner_ce_end,
                "mean_gate_dyn": sum(gate_dyn_vals) / max(1, len(gate_dyn_vals)),
                "total_inner_steps": float(total_inner_steps),
            }
            return [{"B_dyn": b_bridge[t_i]} for t_i in range(len(ttt_layers))]

        # Legacy all-param inner adaptation path (adapt_only_b_dyn=False)
        # Step 0: Record reference routing distribution per chunk mini-batch (constant VRAM)
        ref_gates_cache: Dict[int, List[torch.Tensor]] = {}
        with torch.no_grad():
            self.model.reset_adapted_params()
            for mb_idx, (c_start, c_end) in enumerate(chunk_slices):
                ref_output = self.model(
                    input_ids=s_input_ids[c_start:c_end],
                    attention_mask=s_mask[c_start:c_end],
                )
                ref_gates_cache[mb_idx] = [g.detach() for g in ref_output.router_gates_list]

        # Initialize current state phi^(0) and inner optimizer moment buffers
        current_phi: List[Dict[str, torch.Tensor]] = []
        m_phi: List[Dict[str, torch.Tensor]] = []
        v_phi: List[Dict[str, torch.Tensor]] = []
        for layer in self.model.mole_layers:
            if not layer.is_ttt_layer:
                continue
            current_phi.append({
                "router_weight": layer.router_weight,
                "router_bias": layer.router_bias,
                "A_dyn": layer.A_dyn,
                "B_dyn": torch.zeros_like(layer.B_dyn).requires_grad_(True),  # B_dyn^(0) = 0
            })
            m_phi.append({
                "router_weight": torch.zeros_like(layer.router_weight),
                "router_bias": torch.zeros_like(layer.router_bias),
                "A_dyn": torch.zeros_like(layer.A_dyn),
                "B_dyn": torch.zeros_like(layer.B_dyn),
            })
            v_phi.append({
                "router_weight": torch.zeros_like(layer.router_weight),
                "router_bias": torch.zeros_like(layer.router_bias),
                "A_dyn": torch.zeros_like(layer.A_dyn),
                "B_dyn": torch.zeros_like(layer.B_dyn),
            })

        for step_t in range(total_inner_steps):
            is_last_step = (step_t == total_inner_steps - 1)
            retain_step_graph = is_full_maml or is_last_step
            if total_inner_steps > 1:
                cos_decay = 0.35 + 0.65 * 0.5 * (1.0 + math.cos(math.pi * step_t / (total_inner_steps - 1)))
            else:
                cos_decay = 1.0

            # In FOMAML only, re-attach meta-parameters via straight-through bridge on the final step.
            if (not is_full_maml) and is_last_step and step_t > 0:
                bridged_phi: List[Dict[str, torch.Tensor]] = []
                ttt_i = 0
                for layer in self.model.mole_layers:
                    if not layer.is_ttt_layer:
                        continue
                    c_phi = current_phi[ttt_i]
                    bridged_phi.append({
                        "router_weight": layer.router_weight + (c_phi["router_weight"] - layer.router_weight).detach(),
                        "router_bias": layer.router_bias + (c_phi["router_bias"] - layer.router_bias).detach(),
                        "A_dyn": layer.A_dyn + (c_phi["A_dyn"] - layer.A_dyn).detach(),
                        "B_dyn": c_phi["B_dyn"].detach().requires_grad_(True),
                    })
                    ttt_i += 1
                current_phi = bridged_phi

            self.model.set_adapted_params(current_phi)

            active_tensors: List[torch.Tensor] = []
            active_etas: List[torch.Tensor] = []
            ttt_idx = 0
            for layer in self.model.mole_layers:
                if not layer.is_ttt_layer:
                    continue
                curr_layer_phi = current_phi[ttt_idx]
                active_tensors.extend([
                    curr_layer_phi["router_weight"],
                    curr_layer_phi["router_bias"],
                    curr_layer_phi["A_dyn"],
                    curr_layer_phi["B_dyn"],
                ])
                active_etas.extend([
                    F.softplus(layer.raw_eta_gate) * cos_decay,
                    F.softplus(layer.raw_eta_gate) * cos_decay,
                    F.softplus(layer.raw_eta_A_dyn) * cos_decay,
                    F.softplus(layer.raw_eta_B_dyn) * cos_decay,
                ])
                ttt_idx += 1

            num_ttt = max(1, ttt_idx)
            mb_indices = list(range(num_mini_batches)) if self.accum_chunks else [step_t % num_mini_batches]
            denom_mb = float(len(mb_indices))
            accum_grads: List[Optional[torch.Tensor]] = [None] * len(active_tensors)
            step_ce_sum = 0.0

            sdpa_ctx = _math_sdpa_context() if retain_step_graph else nullcontext()
            self.model.set_detach_reader(not retain_step_graph)
            try:
                with sdpa_ctx:
                    for mb_idx in mb_indices:
                        c_start, c_end = chunk_slices[mb_idx]
                        mb_input_ids = s_input_ids[c_start:c_end]
                        mb_mask = s_mask[c_start:c_end]
                        mb_labels = s_labels[c_start:c_end]
                        ref_gates_list = ref_gates_cache[mb_idx]

                        if self.surprise_weighting:
                            s_out = self.model(input_ids=mb_input_ids, attention_mask=mb_mask)
                            s_ce_loss = compute_surprise_weighted_clm_loss(s_out.logits, mb_labels)
                        else:
                            s_out = self.model(input_ids=mb_input_ids, attention_mask=mb_mask, labels=mb_labels)
                            s_ce_loss = s_out.loss

                        step_ce_sum += float(s_ce_loss.detach().item())

                        total_inner_kl = torch.tensor(0.0, device=self.device)
                        total_inner_ortho = torch.tensor(0.0, device=self.device)
                        t_i = 0
                        for l_idx, layer in enumerate(self.model.mole_layers):
                            if not layer.is_ttt_layer:
                                continue
                            a_d = current_phi[t_i]["A_dyn"]
                            if l_idx < len(s_out.router_gates_list) and l_idx < len(ref_gates_list):
                                g_layer = s_out.router_gates_list[l_idx]
                                if g_layer.shape[-1] > layer.num_experts:
                                    gate_dyn_vals.append(float(g_layer[..., layer.num_experts].detach().mean().item()))
                                total_inner_kl = total_inner_kl + compute_kl_trust_region_loss(
                                    g_layer,
                                    ref_gates_list[l_idx],
                                    num_static_experts=layer.num_experts,
                                )
                            total_inner_ortho = total_inner_ortho + compute_dynamic_orthogonality_loss(
                                a_d, layer.A_static
                            )
                            t_i += 1

                        mb_loss = (
                            s_ce_loss
                            + (self.gamma_kl * total_inner_kl / num_ttt)
                            + (self.gamma_ortho * total_inner_ortho / num_ttt)
                        ) / denom_mb

                        mb_grads = torch.autograd.grad(
                            mb_loss,
                            active_tensors,
                            create_graph=retain_step_graph,
                            allow_unused=True,
                        )
                        for g_i, g_val in enumerate(mb_grads):
                            if g_val is not None:
                                g_to_add = g_val if retain_step_graph else g_val.detach()
                                accum_grads[g_i] = g_to_add if accum_grads[g_i] is None else (accum_grads[g_i] + g_to_add)
            finally:
                self.model.set_detach_reader(False)

            mean_step_ce = step_ce_sum / denom_mb
            if inner_ce_start is None:
                inner_ce_start = mean_step_ce
            inner_ce_end = mean_step_ce

            next_phi: List[Dict[str, torch.Tensor]] = []
            tensor_ptr = 0
            ttt_idx = 0
            for layer in self.model.mole_layers:
                if not layer.is_ttt_layer:
                    continue

                layer_phi_next = {}
                for key in ["router_weight", "router_bias", "A_dyn", "B_dyn"]:
                    p_curr = active_tensors[tensor_ptr]
                    eta_curr = active_etas[tensor_ptr]
                    g_curr = accum_grads[tensor_ptr]
                    tensor_ptr += 1

                    if g_curr is None:
                        g_curr = torch.zeros_like(p_curr)

                    m_prev = m_phi[ttt_idx][key]
                    v_prev = v_phi[ttt_idx][key]

                    if self.inner_opt == "adam":
                        g_in = g_curr if retain_step_graph else g_curr.detach()
                        m_next = beta1 * m_prev + (1.0 - beta1) * g_in
                        v_next = beta2 * v_prev + (1.0 - beta2) * (g_curr.detach() ** 2)
                        m_hat = m_next / (1.0 - (beta1 ** (step_t + 1)))
                        v_hat = v_next / (1.0 - (beta2 ** (step_t + 1)))
                        rms_g = torch.sqrt(torch.mean(g_curr.detach() ** 2))
                        denom = torch.maximum(torch.sqrt(v_hat), 0.25 * rms_g) + 1e-6
                        raw_adam = m_hat / denom
                        # Frobenius-match to unit norm 1.0 so softplus(raw_eta) is 100% scale-safe
                        adam_norm = torch.norm(raw_adam.detach(), p="fro") + 1e-6
                        step_dir = raw_adam / adam_norm

                        m_phi[ttt_idx][key] = m_next if is_full_maml else m_next.detach()
                        v_phi[ttt_idx][key] = v_next.detach()

                        if is_full_maml:
                            layer_phi_next[key] = p_curr - eta_curr * step_dir
                        elif is_last_step:
                            base_p = p_curr.detach() if key == "B_dyn" else p_curr
                            layer_phi_next[key] = base_p - eta_curr * step_dir
                        else:
                            layer_phi_next[key] = (p_curr - eta_curr * step_dir.detach())
                    else:
                        g_norm = torch.norm(g_curr.detach(), p="fro") + 1e-6
                        if is_full_maml:
                            v_live = beta1 * m_prev + (1.0 - beta1) * (g_curr / g_norm)
                            v_live_norm = torch.norm(v_live.detach(), p="fro") + 1e-6
                            v_step = torch.clamp(v_live / v_live_norm, -self.inner_grad_clip, self.inner_grad_clip)
                            layer_phi_next[key] = p_curr - eta_curr * v_step
                            m_phi[ttt_idx][key] = v_live
                        elif is_last_step and key == "B_dyn":
                            v_live = beta1 * m_prev + (1.0 - beta1) * (g_curr / g_norm)
                            v_live_norm = torch.norm(v_live.detach(), p="fro") + 1e-6
                            layer_phi_next[key] = p_curr.detach() - eta_curr * (v_live / v_live_norm)
                            m_phi[ttt_idx][key] = v_live.detach()
                        else:
                            g_unit = g_curr.detach() / g_norm
                            v_next = beta1 * m_prev + (1.0 - beta1) * g_unit
                            v_next_norm = torch.norm(v_next, p="fro") + 1e-6
                            v_normalized = torch.clamp(v_next / v_next_norm, -self.inner_grad_clip, self.inner_grad_clip)
                            m_phi[ttt_idx][key] = v_next.detach()
                            layer_phi_next[key] = p_curr - eta_curr * v_normalized

                next_phi.append(layer_phi_next)
                ttt_idx += 1

            current_phi = next_phi

        self._last_inner_stats = {
            "inner_ce_start": inner_ce_start if inner_ce_start is not None else 0.0,
            "inner_ce_end": inner_ce_end,
            "mean_gate_dyn": sum(gate_dyn_vals) / max(1, len(gate_dyn_vals)),
            "total_inner_steps": float(total_inner_steps),
        }
        return current_phi

    @staticmethod
    def _compute_per_query_ce(
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Computes equal-weighted per-query mean cross-entropy across `[Q, L_q]` queries with
        zero-valid-token NaN protection so long answers cannot drown out 1-token sibling entities.
        """
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        q_bsz, seq_len, vocab_sz = shift_logits.shape
        per_tok_nll = F.cross_entropy(
            shift_logits.view(-1, vocab_sz),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="none",
        ).view(q_bsz, seq_len)
        valid = shift_labels != -100
        row_valid = valid.sum(dim=-1)  # [Q]
        row_ce = (per_tok_nll * valid).sum(dim=-1) / row_valid.clamp(min=1)
        active_rows = row_valid > 0
        if active_rows.any():
            mean_ce = row_ce[active_rows].mean()
        else:
            mean_ce = logits.sum() * 0.0
        return row_ce, active_rows, mean_ce

    @torch.no_grad()
    def _extract_teacher_top_k(
        self,
        teacher_batch: Dict[str, torch.Tensor],
    ) -> List[Optional[Tuple[float, torch.Tensor, torch.Tensor]]]:
        """
        Pre-computes pure frozen Full-Context Base-Model teacher Top-K answer logits & gold CE
        under FlashAttention `torch.no_grad()` BEFORE `_execute_inner_loop` allocates its Step-0 graph.
        Returns one `(teacher_gold_ce, topk_logits [L_ans, K], topk_indices [L_ans, K])` tuple per query,
        leaving 0 bytes of full-vocab teacher activation/logit memory alive during inner/outer backward.
        """
        orig_state = [(l.scaling, l.dyn_scaling, l.reader_enabled) for l in self.model.mole_layers]
        self.model.reset_adapted_params()
        for l in self.model.mole_layers:
            l.scaling = 0.0
            l.dyn_scaling = 0.0
            l.reader_enabled = False

        t_input_ids = teacher_batch["input_ids"]
        t_mask = teacher_batch["attention_mask"]
        t_labels = teacher_batch["labels"]
        q_count = t_input_ids.shape[0]
        extracted: List[Optional[Tuple[float, torch.Tensor, torch.Tensor]]] = []

        try:
            for q in range(q_count):
                row_len = max(2, int(t_mask[q].sum().item()))
                ids_q = t_input_ids[q : q + 1, :row_len].to(self.device)
                shift_lbl_q = t_labels[q, 1:row_len].to(self.device)
                valid_pos = shift_lbl_q != -100
                if not valid_pos.any():
                    extracted.append(None)
                    continue

                t_out = self.model(input_ids=ids_q)
                ans_logits = t_out.logits[0, :-1, :][valid_pos].float()
                gold_ids = shift_lbl_q[valid_pos]
                t_ce = float(F.cross_entropy(ans_logits, gold_ids, reduction="mean").item())
                k_eff = min(self.cd_top_k, ans_logits.shape[-1])
                top_vals, top_idx = torch.topk(ans_logits, k=k_eff, dim=-1)
                extracted.append((t_ce, top_vals.detach(), top_idx.detach()))
                del t_out, ans_logits
        finally:
            for l, (sc, dsc, r_en) in zip(self.model.mole_layers, orig_state):
                l.scaling = sc
                l.dyn_scaling = dsc
                l.reader_enabled = r_en

        return extracted

    def train_episode(self, episode: EpisodicTaskBatch) -> Dict[str, float]:
        """Runs optional zero-VRAM teacher extraction, inner adaptation, and multi-query outer loss."""
        # 0. Pre-extract Full-Context Base Teacher Top-K targets before inner-loop graph allocation (0 extra PeakVRAM)
        teacher_targets: Optional[List[Optional[Tuple[float, torch.Tensor, torch.Tensor]]]] = None
        t_batch = getattr(episode, "teacher_batch", None)
        if self.lambda_cd > 0.0 and t_batch is not None:
            teacher_targets = self._extract_teacher_top_k(t_batch)

        # 1. Inner loop adaptation
        phi_k = self._execute_inner_loop(episode.support_batch)

        # 2. Outer loop evaluation on Query set [Q, L_q] (pass labels=None to avoid duplicate vocab CE buffer)
        self.model.set_adapted_params(phi_k)

        q_input_ids = episode.query_batch["input_ids"].to(self.device)
        q_mask = episode.query_batch["attention_mask"].to(self.device)
        q_labels = episode.query_batch["labels"].to(self.device)

        with _math_sdpa_context():
            q_out = self.model(
                input_ids=q_input_ids,
                attention_mask=q_mask,
            )
            row_ce, active_rows, outer_ce = self._compute_per_query_ce(q_out.logits, q_labels)

            # Collect Stage-1 static router trust-region KL from q_out BEFORE reset_adapted_params clears it
            outer_kl = torch.tensor(0.0, device=self.device)
            kl_layers = 0
            if self.adapt_only_b_dyn:
                for layer in self.model.mole_layers:
                    if layer._last_anchor_kl is not None:
                        outer_kl = outer_kl + layer._last_anchor_kl
                        kl_layers += 1
                outer_kl_mean = outer_kl / max(1, kl_layers)

            # Reference unadapted query loss (B_dyn = 0, Meta-Reader active) for pure per-query memory gain
            with torch.no_grad():
                self.model.reset_adapted_params()
                q_ref_out = self.model(input_ids=q_input_ids, attention_mask=q_mask)
                ref_row_ce, _, ref_ce_t = self._compute_per_query_ce(q_ref_out.logits, q_labels)
                ref_ce = ref_ce_t.detach()

            if not self.adapt_only_b_dyn:
                num_static = self.model.mole_layers[0].num_experts if self.model.mole_layers else None
                for g_k, g_ref in zip(q_out.router_gates_list, q_ref_out.router_gates_list):
                    outer_kl = outer_kl + compute_kl_trust_region_loss(
                        g_k, g_ref, num_static_experts=num_static
                    )
                outer_kl_mean = outer_kl / max(1, len(q_out.router_gates_list))

            # Top-32 Confidence-Gated Context Distillation against Full-Context Teacher
            outer_cd = torch.tensor(0.0, device=self.device)
            cd_weights_used: List[float] = []
            if teacher_targets is not None:
                q_shift_logits = q_out.logits[:, :-1, :]
                q_shift_labels = q_labels[:, 1:]
                T = self.cd_temp
                cd_query_terms: List[torch.Tensor] = []
                num_valid_cd_q = 0
                for q_i, t_entry in enumerate(teacher_targets):
                    if t_entry is None or q_i >= q_shift_logits.shape[0]:
                        continue
                    t_ce_val, top_vals_t, top_idx_t = t_entry
                    s_valid = q_shift_labels[q_i] != -100
                    if not s_valid.any():
                        continue
                    s_ans_logits = q_shift_logits[q_i][s_valid]
                    n_tok = min(s_ans_logits.shape[0], top_vals_t.shape[0])
                    if n_tok <= 0:
                        continue
                    num_valid_cd_q += 1
                    # Gold-answer CE gate: w=1 when teacher p_gold >= 61% (CE<=0.5), w=0 when CE>=2.0 or worse than ref
                    w_acc = max(0.0, min(1.0, (2.0 - t_ce_val) / 1.5))
                    ref_q_val = float(ref_row_ce[q_i].detach().item())
                    w_q = w_acc if (t_ce_val <= ref_q_val + 0.25) else 0.0
                    cd_weights_used.append(w_q)
                    if w_q > 0.0:
                        p_t = torch.softmax(top_vals_t[:n_tok] / T, dim=-1)
                        # Full-vocabulary log_softmax on answer tokens before gathering Top-K teacher indices
                        log_p_s_full = F.log_softmax(s_ans_logits[:n_tok].float() / T, dim=-1)
                        log_p_s = log_p_s_full.gather(-1, top_idx_t[:n_tok])
                        tok_kl = (p_t * (torch.log(p_t.clamp(min=1e-8)) - log_p_s)).sum(dim=-1)
                        cd_query_terms.append(w_q * (T * T) * tok_kl.mean())
                if cd_query_terms and num_valid_cd_q > 0:
                    outer_cd = torch.stack(cd_query_terms).sum() / float(num_valid_cd_q)

            # Outer dynamic-static subspace orthogonality (active when A_dyn is frozen in inner loop)
            outer_ortho = torch.tensor(0.0, device=self.device)
            if self.adapt_only_b_dyn and self.gamma_ortho > 0.0:
                ttt_cnt = 0
                for layer in self.model.mole_layers:
                    if layer.is_ttt_layer:
                        outer_ortho = outer_ortho + compute_dynamic_orthogonality_loss(layer.A_dyn, layer.A_static)
                        ttt_cnt += 1
                if ttt_cnt > 0:
                    outer_ortho = outer_ortho / ttt_cnt

            # Per-query contrastive memory margin: every queried sibling entity must beat its own unadapted ref!
            if active_rows.any():
                margin_loss = F.relu(row_ce[active_rows] - ref_row_ce.detach()[active_rows] + 0.15).mean()
            else:
                margin_loss = outer_ce * 0.0

            outer_loss = (
                outer_ce
                + (self.lambda_cd * outer_cd)
                + 0.25 * margin_loss
                + self.lambda_kl * outer_kl_mean
                + self.gamma_ortho * outer_ortho
            )

            # Backward on outer loss (accumulate)
            (outer_loss / self.meta_batch_size).backward()

        # Reset model parameter temporary state
        self.model.reset_adapted_params()

        return {
            "outer_ce": outer_ce.item(),
            "ref_ce": ref_ce.item(),
            "outer_cd": float(outer_cd.detach().item()),
            "mean_cd_weight": sum(cd_weights_used) / max(1, len(cd_weights_used)),
            "outer_kl": outer_kl_mean.item(),
            "outer_ortho": outer_ortho.item(),
            "outer_loss": outer_loss.item(),
            "num_queries": float(int(active_rows.sum().item())),
            "total_inner_steps": self._last_inner_stats.get("total_inner_steps", float(self.inner_steps)),
            "inner_ce_start": self._last_inner_stats.get("inner_ce_start", 0.0),
            "inner_ce_end": self._last_inner_stats.get("inner_ce_end", 0.0),
            "mean_gate_dyn": self._last_inner_stats.get("mean_gate_dyn", 0.0),
        }

    def train(self) -> Dict[str, Any]:
        """Runs Stage 2 meta-training loop over episodes."""
        os.makedirs(self.output_dir, exist_ok=True)
        self.model.train()

        start_time = time.time()
        running_ce = 0.0
        running_ref_ce = 0.0
        running_cd = 0.0
        running_kl = 0.0
        running_loss = 0.0
        running_in_start = 0.0
        running_in_end = 0.0
        running_gate_dyn = 0.0

        self.outer_optimizer.zero_grad()
        num_episodes = min(self.total_episodes, len(self.episodes))

        print(
            f"[Stage 2 Trainer] Starting {self.maml_mode.upper()} meta-training "
            f"(inner_opt={self.inner_opt}, bridge={self.write_bridge_mode}, "
            f"only_B_dyn={self.adapt_only_b_dyn}, lambda_cd={self.lambda_cd}) "
            f"for {num_episodes} episodes (inner_chunk_bs={self.inner_chunk_batch_size})..."
        )

        for ep_idx in range(1, num_episodes + 1):
            episode = self.episodes[ep_idx - 1]
            metrics = self.train_episode(episode)

            running_ce += metrics["outer_ce"]
            running_ref_ce += metrics.get("ref_ce", metrics["outer_ce"])
            running_cd += metrics.get("outer_cd", 0.0)
            running_kl += metrics["outer_kl"]
            running_loss += metrics["outer_loss"]
            running_in_start += metrics.get("inner_ce_start", 0.0)
            running_in_end += metrics.get("inner_ce_end", 0.0)
            running_gate_dyn += metrics.get("mean_gate_dyn", 0.0)

            # Meta-batch optimization step
            if ep_idx % self.meta_batch_size == 0 or ep_idx == num_episodes:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.outer_grad_clip)
                self.outer_optimizer.step()
                self.outer_scheduler.step()
                self.outer_optimizer.zero_grad()

            if ep_idx % self.logging_episodes == 0 or ep_idx == num_episodes:
                denom = self.logging_episodes if (ep_idx % self.logging_episodes == 0) else (ep_idx % self.logging_episodes)
                avg_ce = running_ce / denom
                avg_ref_ce = running_ref_ce / denom
                avg_cd = running_cd / denom
                avg_kl = running_kl / denom
                avg_loss = running_loss / denom
                avg_in_start = running_in_start / denom
                avg_in_end = running_in_end / denom
                avg_gate_dyn = running_gate_dyn / denom
                mem_gain = avg_ref_ce - avg_ce
                elapsed = time.time() - start_time
                vram_str = ""
                if torch.cuda.is_available() and self.device.type == "cuda":
                    vram_gb = torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)
                    vram_str = f" | PeakVRAM: {vram_gb:.2f}GB"

                rdr_norms = [
                    float(torch.norm(l.B_reader.detach(), p="fro").item())
                    for l in self.model.mole_layers
                    if l.use_meta_reader
                ]
                rdr_str = f" | RdrNorm: {sum(rdr_norms)/len(rdr_norms):.3f}" if rdr_norms else ""
                cd_str = f" | CD: {avg_cd:.3f}" if self.lambda_cd > 0.0 else ""

                print(
                    f"Episode [{ep_idx:4d}/{num_episodes:4d}] ({self.maml_mode}) | "
                    f"Outer CE: {avg_ce:.4f} (Ref: {avg_ref_ce:.4f}, Gain: {mem_gain:+.4f}){cd_str} | "
                    f"InCLM: {avg_in_start:.2f}->{avg_in_end:.2f} | "
                    f"g_dyn: {avg_gate_dyn:.3f}{rdr_str} | "
                    f"KL: {avg_kl:.4f}{vram_str} | "
                    f"Elapsed: {elapsed:.1f}s"
                )

                running_ce = 0.0
                running_ref_ce = 0.0
                running_cd = 0.0
                running_kl = 0.0
                running_loss = 0.0
                running_in_start = 0.0
                running_in_end = 0.0
                running_gate_dyn = 0.0

            if ep_idx % self.save_episodes == 0 or ep_idx == num_episodes:
                ckpt_path = os.path.join(self.output_dir, f"episode_{ep_idx}")
                print(f"[Stage 2 Trainer] Saving meta-checkpoint to {ckpt_path}...")
                self.model.save_mole_weights(ckpt_path)
                self.model.save_mole_weights(self.output_dir)

        print("[Stage 2 Trainer] Stage 2 FOMAML Meta-Training Complete.")
        return {
            "status": "success",
            "episodes": num_episodes,
            "output_dir": self.output_dir,
        }
