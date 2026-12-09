"""
Stateless Test-Time Training (TTT) Inference Engine.
Performs k inner-loop gradient adaptation steps on support demonstrations or prompt prefix,
invalidates and refreshes the KV cache, generates responses autoregressively,
and strictly resets the model to guarantee test-time statelessness.
"""

import math
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
from transformers import PreTrainedTokenizer

from ..data.benchmarks import BenchmarkItem
from ..data.paradigm_a_datamodule import (
    MEMORY_RECALL_SYSTEM_PROMPT,
    format_paradigm_a_support_batch,
)
from ..models.model_wrapper import MetaMoLEModel
from ..models.regularizers import (
    compute_adaptive_inner_steps,
    compute_contextual_tail_nll,
    compute_dynamic_orthogonality_loss,
    compute_kl_trust_region_loss,
    compute_surprise_weighted_clm_loss,
    newton_schulz_orthogonalize,
)


class TTTInferenceEngine:
    """
    Inference Engine with Test-Time Adaptation.
    """

    def __init__(
        self,
        model: MetaMoLEModel,
        tokenizer: PreTrainedTokenizer,
        inner_steps: int = 3,
        gamma_kl: float = 0.1,
        gamma_ortho: float = 0.05,
        grad_clip: float = 1.0,
        support_mode: str = "chunked_clm",
        chunk_size: int = 256,
        chunk_stride: int = 192,
        max_chunks: int = 32,
        inner_chunk_batch_size: int = 2,
        inner_opt: str = "adam",
        accum_chunks: bool = True,
        surprise_weighting: bool = True,
        adapt_only_b_dyn: bool = True,
        inner_weight_decay: float = 0.02,
        target_inner_ce: float = 0.40,
        target_tail_nll: float = 1.80,
        adaptive_inner_steps: bool = False,
        adaptive_step_scale: float = 3.5,
        use_memory_eta_floor: bool = False,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.inner_steps = inner_steps
        self.gamma_kl = gamma_kl
        self.gamma_ortho = gamma_ortho
        self.grad_clip = grad_clip
        self.support_mode = support_mode
        self.chunk_size = chunk_size
        self.chunk_stride = chunk_stride
        self.max_chunks = max_chunks
        self.inner_chunk_batch_size = max(1, int(inner_chunk_batch_size))
        self.inner_opt = (inner_opt or "adam").strip().lower()
        self.accum_chunks = bool(accum_chunks)
        self.surprise_weighting = bool(surprise_weighting)
        self.adapt_only_b_dyn = bool(adapt_only_b_dyn)
        self.inner_weight_decay = float(inner_weight_decay)
        self.target_inner_ce = float(target_inner_ce)
        self.target_tail_nll = float(target_tail_nll)
        self.adaptive_inner_steps = bool(adaptive_inner_steps)
        self.adaptive_step_scale = float(adaptive_step_scale)
        self.use_memory_eta_floor = use_memory_eta_floor
        self.ad_hoc_eta: Optional[float] = None
        self.last_adaptation_stats: Dict[str, float] = {}

        if device is None:
            self.device = next(self.model.parameters()).device
        else:
            self.device = device
            self.model.to(self.device)

    def _prepare_support_tensors(
        self,
        few_shot_demos: Optional[List[Dict[str, str]]] = None,
        query_prompt: str = "",
        context_premise: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        """Formats and tokenizes support examples, context premise, or zero-shot prompt prefix."""
        if context_premise:
            # PARADIGM A: Self-supervised memory compilation of raw document/book into scratchpad weights
            compiled = format_paradigm_a_support_batch(
                premise=context_premise,
                tokenizer=self.tokenizer,
                support_mode=self.support_mode,
                max_length=512,
                chunk_size=self.chunk_size,
                chunk_stride=self.chunk_stride,
                max_chunks=self.max_chunks,
                device=self.device,
            )
            compiled["is_memory"] = torch.tensor(1.0, device=self.device)
            return compiled
        elif few_shot_demos and len(few_shot_demos) > 0:
            is_memory = False
            # PARADIGM B: Few-shot demonstration adaptation
            input_ids_list = []
            labels_list = []
            for demo in few_shot_demos:
                p_text = f"<|im_start|>user\n{demo['input']}<|im_end|>\n<|im_start|>assistant\n"
                r_text = f"{demo['output']}<|im_end|>\n"
                p_ids = self.tokenizer.encode(p_text, add_special_tokens=False)
                r_ids = self.tokenizer.encode(r_text, add_special_tokens=False)
                input_ids_list.extend(p_ids + r_ids)
                labels_list.extend([-100] * len(p_ids) + r_ids)

            input_ids = torch.tensor([input_ids_list], dtype=torch.long, device=self.device)
            labels = torch.tensor([labels_list], dtype=torch.long, device=self.device)
        else:
            is_memory = False
            # Zero-shot self-supervised mode: Use prompt prefix
            text = f"<|im_start|>user\n{query_prompt}<|im_end|>\n<|im_start|>assistant\n"
            token_ids = self.tokenizer.encode(text, add_special_tokens=False)
            input_ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
            labels = input_ids.clone()

        attention_mask = torch.ones_like(input_ids)
        res = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        if is_memory:
            res["is_memory"] = torch.tensor(1.0, device=self.device)
        return res

    def _adapt_parameters(
        self,
        support_tensors: Dict[str, torch.Tensor],
    ) -> List[Dict[str, torch.Tensor]]:
        """
        Executes k inner-loop adaptation steps on the test instance support data.
        Returns the adapted parameter dictionary.
        """
        input_ids = support_tensors["input_ids"]
        attention_mask = support_tensors["attention_mask"]
        labels = support_tensors["labels"]

        if self.inner_steps <= 0:
            return []

        prev_reader_flags = [l.reader_enabled for l in self.model.mole_layers]
        self.model.set_reader_enabled(False)
        try:
            return self._adapt_parameters_core(support_tensors, input_ids, attention_mask, labels)
        finally:
            for l, flag in zip(self.model.mole_layers, prev_reader_flags):
                l.reader_enabled = flag

    def _adapt_parameters_core(
        self,
        support_tensors: Dict[str, torch.Tensor],
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> List[Dict[str, torch.Tensor]]:
        num_chunks = input_ids.shape[0]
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

        beta1 = 0.6 if self.inner_opt == "adam" else 0.5
        beta2 = 0.98
        inner_ce_start: Optional[float] = None
        inner_ce_end: float = 0.0
        gate_dyn_vals: List[float] = []

        # Fast-path v4 mode: Adapt ONLY B_dyn at test time (router, A_dyn, and Meta-Reader remain bitwise fixed)
        if self.adapt_only_b_dyn:
            self.model.reset_adapted_params()
            ttt_layers = [layer for layer in self.model.mole_layers if layer.is_ttt_layer]
            b_phi = [torch.zeros_like(l.B_dyn).requires_grad_(True) for l in ttt_layers]
            m_b = [torch.zeros_like(l.B_dyn) for l in ttt_layers]
            v_b = [torch.zeros_like(l.B_dyn) for l in ttt_layers]

            for step_t in range(total_inner_steps):
                if total_inner_steps > 1:
                    cos_decay = 0.50 + 0.50 * 0.5 * (1.0 + math.cos(math.pi * step_t / (total_inner_steps - 1)))
                else:
                    cos_decay = 1.0

                step_phi = [
                    {
                        "router_weight": layer.router_weight.detach(),
                        "router_bias": layer.router_bias.detach(),
                        "A_dyn": layer.A_dyn.detach(),
                        "B_dyn": b_phi[t_i],
                    }
                    for t_i, layer in enumerate(ttt_layers)
                ]
                self.model.set_adapted_params(step_phi)

                active_etas: List[torch.Tensor] = []
                for layer in ttt_layers:
                    if self.ad_hoc_eta is not None:
                        active_etas.append(torch.tensor(self.ad_hoc_eta * cos_decay, device=self.device))
                    elif self.use_memory_eta_floor and "is_memory" in support_tensors:
                        active_etas.append(torch.clamp(F.softplus(layer.raw_eta_B_dyn).detach(), min=0.18) * cos_decay)
                    else:
                        active_etas.append(F.softplus(layer.raw_eta_B_dyn).detach() * cos_decay)

                mb_indices = list(range(num_mini_batches)) if self.accum_chunks else [step_t % num_mini_batches]
                denom_mb = float(len(mb_indices))
                accum_grads: List[Optional[torch.Tensor]] = [None] * len(b_phi)
                step_ce_sum = 0.0
                max_mb_ce = 0.0
                max_mb_tail_nll = 0.0

                for mb_idx in mb_indices:
                    c_start, c_end = chunk_slices[mb_idx]
                    mb_input_ids = input_ids[c_start:c_end]
                    mb_mask = attention_mask[c_start:c_end]
                    mb_labels = labels[c_start:c_end]

                    if self.surprise_weighting and "is_memory" in support_tensors:
                        output = self.model(input_ids=mb_input_ids, attention_mask=mb_mask)
                        loss_ce = compute_surprise_weighted_clm_loss(output.logits, mb_labels)
                    else:
                        output = self.model(input_ids=mb_input_ids, attention_mask=mb_mask, labels=mb_labels)
                        loss_ce = output.loss

                    mb_ce_val = float(loss_ce.detach().item())
                    step_ce_sum += mb_ce_val
                    if mb_ce_val > max_mb_ce:
                        max_mb_ce = mb_ce_val
                    if self.target_tail_nll > 0.0:
                        mb_tail = compute_contextual_tail_nll(output.logits, mb_labels)
                        if mb_tail > max_mb_tail_nll:
                            max_mb_tail_nll = mb_tail

                    for l_idx, layer in enumerate(self.model.mole_layers):
                        if layer.is_ttt_layer and l_idx < len(output.router_gates_list):
                            g_layer = output.router_gates_list[l_idx]
                            if g_layer.shape[-1] > layer.num_experts:
                                gate_dyn_vals.append(float(g_layer[..., layer.num_experts].detach().mean().item()))

                    mb_loss = loss_ce / denom_mb
                    grads = torch.autograd.grad(mb_loss, b_phi, allow_unused=True)
                    for g_i, g_val in enumerate(grads):
                        if g_val is not None:
                            g_det = g_val.detach()
                            accum_grads[g_i] = g_det if accum_grads[g_i] is None else (accum_grads[g_i] + g_det)

                mean_step_ce = step_ce_sum / denom_mb
                if inner_ce_start is None:
                    inner_ce_start = mean_step_ce
                inner_ce_end = mean_step_ce

                if step_t > 0 and self.target_tail_nll > 0.0:
                    step_scale = min(1.0, max(0.10, max_mb_tail_nll / self.target_tail_nll))
                elif step_t > 0 and self.target_inner_ce > 0.0:
                    step_scale = min(1.0, max(0.10, max_mb_ce / self.target_inner_ce))
                else:
                    step_scale = 1.0
                b_decay = 1.0 - self.inner_weight_decay

                for t_i in range(len(ttt_layers)):
                    p_curr = b_phi[t_i]
                    eta = active_etas[t_i] * step_scale
                    g = accum_grads[t_i]
                    if g is None:
                        g = torch.zeros_like(p_curr)

                    m_prev = m_b[t_i]
                    v_prev = v_b[t_i]

                    if self.inner_opt == "muon":
                        m_next = beta1 * m_prev + (1.0 - beta1) * g
                        m_hat = m_next / (1.0 - (beta1 ** (step_t + 1)))
                        step_dir = newton_schulz_orthogonalize(m_hat, ns_steps=5, col_rms_floor=0.15)
                        m_b[t_i] = m_next
                        b_phi[t_i] = (b_decay * p_curr.detach() - eta * step_dir).detach().requires_grad_(True)
                    elif self.inner_opt == "adam":
                        m_next = beta1 * m_prev + (1.0 - beta1) * g
                        v_next = beta2 * v_prev + (1.0 - beta2) * (g ** 2)
                        if step_t == 0:
                            g_norm = torch.norm(g, p="fro") + 1e-6
                            step_dir = g / g_norm
                        else:
                            m_hat = m_next / (1.0 - (beta1 ** (step_t + 1)))
                            v_hat = v_next / (1.0 - (beta2 ** (step_t + 1)))
                            rms_g = torch.sqrt(torch.mean(g ** 2))
                            denom = torch.maximum(torch.sqrt(v_hat), 0.25 * rms_g) + 1e-6
                            raw_adam = m_hat / denom
                            adam_norm = torch.norm(raw_adam, p="fro") + 1e-6
                            step_dir = raw_adam / adam_norm
                        m_b[t_i] = m_next
                        v_b[t_i] = v_next
                        b_phi[t_i] = (b_decay * p_curr.detach() - eta * step_dir).detach().requires_grad_(True)
                    else:
                        g_norm = torch.norm(g, p="fro") + 1e-6
                        g_unit = g / g_norm
                        v_next = beta1 * m_prev + (1.0 - beta1) * g_unit
                        v_next_norm = torch.norm(v_next, p="fro") + 1e-6
                        v_clipped = torch.clamp(v_next / v_next_norm, -self.grad_clip, self.grad_clip)
                        m_b[t_i] = v_next
                        b_phi[t_i] = (b_decay * p_curr.detach() - eta * v_clipped).detach().requires_grad_(True)

            self.last_adaptation_stats = {
                "inner_ce_start": inner_ce_start if inner_ce_start is not None else 0.0,
                "inner_ce_end": inner_ce_end,
                "num_chunks": float(num_chunks),
                "total_steps": float(total_inner_steps),
                "mean_gate_dyn": sum(gate_dyn_vals) / max(1, len(gate_dyn_vals)),
            }
            return [{"B_dyn": b.detach()} for b in b_phi]

        # Legacy all-param inner adaptation path (adapt_only_b_dyn=False)
        # Step 0: Record reference routing distribution per chunk mini-batch (constant VRAM)
        ref_gates_cache: Dict[int, List[torch.Tensor]] = {}
        with torch.no_grad():
            self.model.reset_adapted_params()
            for mb_idx, (c_start, c_end) in enumerate(chunk_slices):
                ref_out = self.model(
                    input_ids=input_ids[c_start:c_end],
                    attention_mask=attention_mask[c_start:c_end],
                )
                ref_gates_cache[mb_idx] = [g.detach() for g in ref_out.router_gates_list]

        # Initialize adaptable parameters and inner optimizer moment buffers
        current_phi: List[Dict[str, torch.Tensor]] = []
        m_phi: List[Dict[str, torch.Tensor]] = []
        v_phi: List[Dict[str, torch.Tensor]] = []
        for layer in self.model.mole_layers:
            if not layer.is_ttt_layer:
                continue
            current_phi.append({
                "router_weight": layer.router_weight.clone().detach().requires_grad_(True),
                "router_bias": layer.router_bias.clone().detach().requires_grad_(True),
                "A_dyn": layer.A_dyn.clone().detach().requires_grad_(True),
                "B_dyn": torch.zeros_like(layer.B_dyn).requires_grad_(True),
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
            self.model.set_adapted_params(current_phi)

            if total_inner_steps > 1:
                cos_decay = 0.35 + 0.65 * 0.5 * (1.0 + math.cos(math.pi * step_t / (total_inner_steps - 1)))
            else:
                cos_decay = 1.0

            active_tensors: List[torch.Tensor] = []
            active_etas: List[torch.Tensor] = []
            ttt_idx = 0
            for layer in self.model.mole_layers:
                if not layer.is_ttt_layer:
                    continue
                layer_phi = current_phi[ttt_idx]
                active_tensors.extend([
                    layer_phi["router_weight"],
                    layer_phi["router_bias"],
                    layer_phi["A_dyn"],
                    layer_phi["B_dyn"],
                ])
                if self.ad_hoc_eta is not None:
                    eta_val = torch.tensor(self.ad_hoc_eta * cos_decay, device=self.device)
                    active_etas.extend([eta_val, eta_val, eta_val, eta_val])
                elif self.use_memory_eta_floor and "is_memory" in support_tensors:
                    active_etas.extend([
                        torch.clamp(F.softplus(layer.raw_eta_gate).detach(), min=0.05) * cos_decay,
                        torch.clamp(F.softplus(layer.raw_eta_gate).detach(), min=0.05) * cos_decay,
                        torch.clamp(F.softplus(layer.raw_eta_A_dyn).detach(), min=0.05) * cos_decay,
                        torch.clamp(F.softplus(layer.raw_eta_B_dyn).detach(), min=0.18) * cos_decay,
                    ])
                else:
                    active_etas.extend([
                        F.softplus(layer.raw_eta_gate).detach() * cos_decay,
                        F.softplus(layer.raw_eta_gate).detach() * cos_decay,
                        F.softplus(layer.raw_eta_A_dyn).detach() * cos_decay,
                        F.softplus(layer.raw_eta_B_dyn).detach() * cos_decay,
                    ])
                ttt_idx += 1

            num_ttt = max(1, ttt_idx)
            mb_indices = list(range(num_mini_batches)) if self.accum_chunks else [step_t % num_mini_batches]
            denom_mb = float(len(mb_indices))
            accum_grads: List[Optional[torch.Tensor]] = [None] * len(active_tensors)
            step_ce_sum = 0.0

            for mb_idx in mb_indices:
                c_start, c_end = chunk_slices[mb_idx]
                mb_input_ids = input_ids[c_start:c_end]
                mb_mask = attention_mask[c_start:c_end]
                mb_labels = labels[c_start:c_end]
                ref_gates = ref_gates_cache[mb_idx]

                if self.surprise_weighting and "is_memory" in support_tensors:
                    output = self.model(input_ids=mb_input_ids, attention_mask=mb_mask)
                    loss_ce = compute_surprise_weighted_clm_loss(output.logits, mb_labels)
                else:
                    output = self.model(input_ids=mb_input_ids, attention_mask=mb_mask, labels=mb_labels)
                    loss_ce = output.loss

                step_ce_sum += float(loss_ce.detach().item())

                total_kl = torch.tensor(0.0, device=self.device)
                total_ortho = torch.tensor(0.0, device=self.device)
                t_i = 0
                for l_idx, layer in enumerate(self.model.mole_layers):
                    if not layer.is_ttt_layer:
                        continue
                    a_d = current_phi[t_i]["A_dyn"]
                    if l_idx < len(output.router_gates_list) and l_idx < len(ref_gates):
                        g_layer = output.router_gates_list[l_idx]
                        if g_layer.shape[-1] > layer.num_experts:
                            gate_dyn_vals.append(float(g_layer[..., layer.num_experts].detach().mean().item()))
                        total_kl = total_kl + compute_kl_trust_region_loss(
                            g_layer,
                            ref_gates[l_idx],
                            num_static_experts=layer.num_experts,
                        )
                    total_ortho = total_ortho + compute_dynamic_orthogonality_loss(a_d, layer.A_static)
                    t_i += 1

                mb_loss = (
                    loss_ce
                    + (self.gamma_kl * total_kl / num_ttt)
                    + (self.gamma_ortho * total_ortho / num_ttt)
                ) / denom_mb

                grads = torch.autograd.grad(mb_loss, active_tensors, allow_unused=True)
                for g_i, g_val in enumerate(grads):
                    if g_val is not None:
                        g_det = g_val.detach()
                        accum_grads[g_i] = g_det if accum_grads[g_i] is None else (accum_grads[g_i] + g_det)

            mean_step_ce = step_ce_sum / denom_mb
            if inner_ce_start is None:
                inner_ce_start = mean_step_ce
            inner_ce_end = mean_step_ce

            # Soft brake when full-document CE loss is already saturated (< 0.08)
            step_scale = 0.25 if mean_step_ce < 0.08 else 1.0

            next_phi: List[Dict[str, torch.Tensor]] = []
            ptr = 0
            ttt_i = 0
            for layer in self.model.mole_layers:
                if not layer.is_ttt_layer:
                    continue
                next_layer_phi = {}
                for key in ["router_weight", "router_bias", "A_dyn", "B_dyn"]:
                    p_curr = active_tensors[ptr]
                    eta = active_etas[ptr] * step_scale
                    g = accum_grads[ptr]
                    ptr += 1

                    if g is None:
                        g = torch.zeros_like(p_curr)

                    m_prev = m_phi[ttt_i][key]
                    v_prev = v_phi[ttt_i][key]

                    if self.inner_opt == "adam":
                        m_next = beta1 * m_prev + (1.0 - beta1) * g
                        v_next = beta2 * v_prev + (1.0 - beta2) * (g ** 2)
                        m_hat = m_next / (1.0 - (beta1 ** (step_t + 1)))
                        v_hat = v_next / (1.0 - (beta2 ** (step_t + 1)))
                        rms_g = torch.sqrt(torch.mean(g ** 2))
                        denom = torch.maximum(torch.sqrt(v_hat), 0.25 * rms_g) + 1e-6
                        raw_adam = m_hat / denom
                        adam_norm = torch.norm(raw_adam, p="fro") + 1e-6
                        step_dir = raw_adam / adam_norm
                        m_phi[ttt_i][key] = m_next
                        v_phi[ttt_i][key] = v_next
                        p_next = (p_curr.detach() - eta * step_dir).detach().requires_grad_(True)
                    else:
                        g_norm = torch.norm(g, p="fro") + 1e-6
                        g_unit = g / g_norm
                        v_next = beta1 * m_prev + (1.0 - beta1) * g_unit
                        v_next_norm = torch.norm(v_next, p="fro") + 1e-6
                        v_clipped = torch.clamp(v_next / v_next_norm, -self.grad_clip, self.grad_clip)
                        m_phi[ttt_i][key] = v_next
                        p_next = (p_curr.detach() - eta * v_clipped).detach().requires_grad_(True)

                    next_layer_phi[key] = p_next

                next_phi.append(next_layer_phi)
                ttt_i += 1

            current_phi = next_phi

        self.last_adaptation_stats = {
            "inner_ce_start": inner_ce_start if inner_ce_start is not None else 0.0,
            "inner_ce_end": inner_ce_end,
            "num_chunks": float(num_chunks),
            "total_steps": float(total_inner_steps),
            "mean_gate_dyn": sum(gate_dyn_vals) / max(1, len(gate_dyn_vals)),
        }
        return current_phi

    def adapt_and_generate(
        self,
        query_prompt: str,
        few_shot_demos: Optional[List[Dict[str, str]]] = None,
        context_premise: Optional[str] = None,
        max_new_tokens: int = 128,
        do_sample: bool = False,
        temperature: float = 0.7,
        top_p: float = 0.9,
        use_memory_system_prompt: Optional[bool] = None,
    ) -> str:
        """
        Adapts parameters on the support context (demos or premise), invalidates KV cache,
        generates continuation with adapted weights, and strictly resets model state.
        """
        try:
            # 1. Adapt on support context (skipped when inner_steps <= 0)
            if self.inner_steps > 0:
                support_tensors = self._prepare_support_tensors(
                    few_shot_demos=few_shot_demos,
                    query_prompt=query_prompt,
                    context_premise=context_premise,
                )
                prev_reader_flags = [l.reader_enabled for l in self.model.mole_layers]
                self.model.set_reader_enabled(False)
                self.model.set_detach_reader(True)
                try:
                    adapted_phi = self._adapt_parameters(support_tensors)
                finally:
                    self.model.set_detach_reader(False)
                    for l, flag in zip(self.model.mole_layers, prev_reader_flags):
                        l.reader_enabled = flag

                # 2. Apply adapted parameters
                if adapted_phi:
                    self.model.set_adapted_params(adapted_phi)

            # 3. Format target prompt for generation
            # Include anti-refusal memory system header for Paradigm A (matches Stage 2 query training)
            add_sys = (context_premise is not None) if use_memory_system_prompt is None else bool(use_memory_system_prompt)
            full_prompt = ""
            if add_sys:
                full_prompt += f"<|im_start|>system\n{MEMORY_RECALL_SYSTEM_PROMPT}<|im_end|>\n"
            if few_shot_demos:
                for demo in few_shot_demos:
                    full_prompt += f"<|im_start|>user\n{demo['input']}<|im_end|>\n<|im_start|>assistant\n{demo['output']}<|im_end|>\n"
            full_prompt += f"<|im_start|>user\n{query_prompt}<|im_end|>\n<|im_start|>assistant\n"

            input_ids = self.tokenizer.encode(full_prompt, return_tensors="pt").to(self.device)
            attention_mask = torch.ones_like(input_ids)

            # 4. Generate with clean KV cache (past_key_values=None)
            generate_kwargs: Dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "max_new_tokens": max_new_tokens,
                "pad_token_id": self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
                "use_cache": True,
            }
            if do_sample:
                generate_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": top_p})
            else:
                generate_kwargs.update({"do_sample": False})

            with torch.no_grad():
                output_ids = self.model.generate(**generate_kwargs)

            # Decode only the generated completion tokens
            gen_tokens = output_ids[0][input_ids.shape[1] :]
            response_text = self.tokenizer.decode(gen_tokens, skip_special_tokens=True)
            return response_text

        finally:
            # 5. Guaranteed stateless reset
            self.model.reset_adapted_params()

    def evaluate_benchmark_item(self, item: Any) -> str:
        """Adapts on item.few_shot_demos or item.context_premise and answers item.query_input."""
        return self.adapt_and_generate(
            query_prompt=item.query_input,
            few_shot_demos=getattr(item, "few_shot_demos", None),
            context_premise=getattr(item, "context_premise", None),
            max_new_tokens=128,
            do_sample=False,
        )
