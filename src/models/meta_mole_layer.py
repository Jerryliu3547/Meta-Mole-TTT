"""
Meta-Gated Mixture of LoRA Experts (Meta-MoLE) Layer Implementation.
Supports Stage 1 (collaborative MoLE stabilization) and Stage 2 (bi-level FOMAML with orthogonal scratchpad).
"""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ParameterFreeRMSNorm(nn.Module):
    """
    Parameter-free Root Mean Square Normalization.
    Normalizes expert outputs before gating to prevent experts with larger weight
    Frobenius norms from dominating router gradients.
    """

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps)


class MetaMoLELinear(nn.Module):
    """
    MetaMoLELinear replaces a standard nn.Linear layer in a Transformer model.
    It wraps the frozen base linear layer with:
      - N collaborative static LoRA experts (A_static, B_static)
      - An N-way router (Stage 1) or (N+1)-way router (Stage 2)
      - An optional (N+1)-th Dynamic Scratchpad LoRA (A_dyn, B_dyn)
      - Per-layer Meta-SGD step sizes (raw_eta_gate, raw_eta_A_dyn, raw_eta_B_dyn)
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        num_experts: int = 8,
        rank: int = 8,
        alpha: float = 16.0,
        router_temp: float = 1.0,
        is_ttt_layer: bool = True,
        dyn_rank: Optional[int] = None,
        dyn_activation: str = "identity",
        reader_rank: int = 16,
        reader_scaling: float = 2.0,
    ):
        super().__init__()
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.num_experts = num_experts
        self.rank = rank
        self.dyn_rank = int(dyn_rank) if dyn_rank is not None else rank
        self.dyn_activation = (dyn_activation or "identity").strip().lower()
        if self.dyn_activation not in ("identity", "relu2"):
            raise ValueError(f"Unsupported dyn_activation='{dyn_activation}'. Choose 'identity' or 'relu2'.")
        self.reader_rank = int(reader_rank)
        self.scaling = alpha / rank
        self.dyn_scaling = math.sqrt(self.out_features / 896.0) * 1.2
        self.reader_scaling = float(reader_scaling)
        self.router_temp = router_temp
        self.is_ttt_layer = is_ttt_layer
        self.stage = 1  # 1 = Pure Collaborative MoLE, 2 = Frozen Anchors + Meta-TTT Scratchpad
        self.use_meta_reader: bool = False
        self.reader_enabled: bool = True
        self._detach_reader_in_inner: bool = False
        self._last_anchor_kl: Optional[torch.Tensor] = None

        # Freeze base projection layer
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad = False

        device = base_layer.weight.device
        dtype = base_layer.weight.dtype

        # N Collaborative Static Experts: A_static [N, r, d_in], B_static [N, d_out, r]
        self.A_static = nn.Parameter(torch.empty(num_experts, rank, self.in_features, device=device, dtype=dtype))
        self.B_static = nn.Parameter(torch.empty(num_experts, self.out_features, rank, device=device, dtype=dtype))
        self.expert_norm = ParameterFreeRMSNorm()

        # Stage 1 Router: [N, d_in] and bias [N], plus frozen Stage-1 anchor copies for Stage 2 trust-region KL
        self.router_weight = nn.Parameter(torch.empty(num_experts, self.in_features, device=device, dtype=dtype))
        self.router_bias = nn.Parameter(torch.zeros(num_experts, device=device, dtype=dtype))
        self.router_weight_anchor = nn.Parameter(
            torch.empty(num_experts, self.in_features, device=device, dtype=dtype), requires_grad=False
        )
        self.router_bias_anchor = nn.Parameter(
            torch.zeros(num_experts, device=device, dtype=dtype), requires_grad=False
        )

        # Stage 2 Dynamic Scratchpad & Meta-SGD Learning Rates (activated during surgery)
        self.A_dyn = nn.Parameter(torch.empty(self.dyn_rank, self.in_features, device=device, dtype=dtype), requires_grad=False)
        self.B_dyn = nn.Parameter(torch.zeros(self.out_features, self.dyn_rank, device=device, dtype=dtype), requires_grad=False)

        # Stage 2 Outer "Meta-Reader" LoRA Residual on Expert #N (fixed at test time, outer-trained across all layers)
        self.A_reader = nn.Parameter(torch.empty(self.reader_rank, self.in_features, device=device, dtype=dtype), requires_grad=False)
        self.B_reader = nn.Parameter(torch.zeros(self.out_features, self.reader_rank, device=device, dtype=dtype), requires_grad=False)

        # Meta-SGD inverse-softplus parameters (softplus(-4.6) ~= 0.01)
        self.raw_eta_gate = nn.Parameter(torch.tensor(-4.6, device=device, dtype=dtype), requires_grad=False)
        self.raw_eta_A_dyn = nn.Parameter(torch.tensor(-5.3, device=device, dtype=dtype), requires_grad=False)
        self.raw_eta_B_dyn = nn.Parameter(torch.tensor(-4.6, device=device, dtype=dtype), requires_grad=False)

        # Holder for adapted parameters during inner-loop TTT steps
        self._adapted_params: Optional[Dict[str, torch.Tensor]] = None

        self._init_stage1_weights()

    def _init_stage1_weights(self):
        """Initializes static experts and router with symmetry-breaking orthogonal init."""
        device = self.A_static.device
        dtype = self.A_static.dtype
        flat_A = torch.empty(self.num_experts * self.rank, self.in_features, dtype=torch.float32)
        nn.init.orthogonal_(flat_A)
        with torch.no_grad():
            self.A_static.copy_(flat_A.view(self.num_experts, self.rank, self.in_features).to(device=device, dtype=dtype))
            # Small non-zero Gaussian initialization for B_static so router gets gradient at step 0
            b_init = torch.empty_like(self.B_static, dtype=torch.float32)
            nn.init.normal_(b_init, mean=0.0, std=1e-4)
            self.B_static.copy_(b_init.to(device=device, dtype=dtype))

            rw_init = torch.empty_like(self.router_weight, dtype=torch.float32)
            nn.init.kaiming_uniform_(rw_init, a=math.sqrt(5))
            self.router_weight.copy_(rw_init.to(device=device, dtype=dtype))
            self.router_bias.zero_()
            self.router_weight_anchor.copy_(self.router_weight.data)
            self.router_bias_anchor.copy_(self.router_bias.data)

            # Initialize A_dyn and A_reader orthogonally
            flat_A_dyn = torch.empty(self.dyn_rank, self.in_features, dtype=torch.float32)
            nn.init.orthogonal_(flat_A_dyn)
            self.A_dyn.copy_(flat_A_dyn.to(device=device, dtype=dtype))

            flat_A_reader = torch.empty(self.reader_rank, self.in_features, dtype=torch.float32)
            nn.init.orthogonal_(flat_A_reader)
            self.A_reader.copy_(flat_A_reader.to(device=device, dtype=dtype))
            self.B_reader.zero_()

    @torch.no_grad()
    def expand_for_stage2_surgery(
        self,
        freeze_static_experts: bool = True,
        scratchpad_bias_init: float = -2.0,
        enable_meta_reader: bool = False,
    ):
        """
        Transitions layer from Stage 1 (N experts) to Stage 2 (N frozen anchors + optional Meta-Reader + 1 dynamic scratchpad).
        Guarantees lossless forward-pass transition on non-TTT layers (b_{N+1} = -20) and zero scratchpad/reader
        output at t=0 because B_dyn = 0 and B_reader = 0.
        """
        if self.stage == 2:
            return  # Already expanded

        self.stage = 2
        device, dtype = self.router_weight.device, self.router_weight.dtype

        if freeze_static_experts:
            self.A_static.requires_grad = False
            self.B_static.requires_grad = False

        # Snapshot Stage 1 router anchor before expanding N -> N+1
        self.router_weight_anchor.copy_(self.router_weight.data[: self.num_experts])
        self.router_bias_anchor.copy_(self.router_bias.data[: self.num_experts])
        self.router_weight_anchor.requires_grad = False
        self.router_bias_anchor.requires_grad = False

        # Expand router from N to N+1
        new_w = torch.zeros(self.num_experts + 1, self.in_features, device=device, dtype=dtype)
        new_b = torch.zeros(self.num_experts + 1, device=device, dtype=dtype)
        new_w[: self.num_experts].copy_(self.router_weight.data)
        new_b[: self.num_experts].copy_(self.router_bias.data)
        # Silence dead N+1 scratchpad gate on non-TTT lower layers so 0% mass is wasted on B_dyn=0
        new_b[self.num_experts] = scratchpad_bias_init if self.is_ttt_layer else -20.0

        # Only TTT layers adapt/learn router gates in Stage 2; non-TTT layers stay locked to Stage 1 anchors
        router_grad = bool(self.is_ttt_layer)
        self.router_weight = nn.Parameter(new_w, requires_grad=router_grad)
        self.router_bias = nn.Parameter(new_b, requires_grad=router_grad)

        # Activate Outer Meta-Reader LoRA across ALL layers when requested (fixed during inner-loop TTT)
        self.use_meta_reader = bool(enable_meta_reader)
        if self.use_meta_reader:
            flat_A_reader = torch.empty(self.reader_rank, self.in_features, dtype=torch.float32)
            nn.init.orthogonal_(flat_A_reader)
            self.A_reader.copy_(flat_A_reader.to(device=device, dtype=dtype))
            self.B_reader.zero_()
            self.A_reader.requires_grad = True
            self.B_reader.requires_grad = True
        else:
            self.A_reader.requires_grad = False
            self.B_reader.requires_grad = False

        # Activate Scratchpad & Meta-SGD step sizes if this layer participates in TTT
        if self.is_ttt_layer:
            flat_A_dyn = torch.empty(self.dyn_rank, self.in_features, dtype=torch.float32)
            nn.init.orthogonal_(flat_A_dyn)
            self.A_dyn.copy_(flat_A_dyn.to(device=device, dtype=dtype))
            self.B_dyn.zero_()
            if scratchpad_bias_init >= 0.0:
                # Paradigm A fast-weight memory mode: initialize higher write step size (softplus(-1.8) ~= 0.15)
                self.raw_eta_gate.fill_(-3.0)
                self.raw_eta_A_dyn.fill_(-3.5)
                self.raw_eta_B_dyn.fill_(-1.8)
            self.A_dyn.requires_grad = True
            self.B_dyn.requires_grad = True
            self.raw_eta_gate.requires_grad = True
            self.raw_eta_A_dyn.requires_grad = True
            self.raw_eta_B_dyn.requires_grad = True
        else:
            self.A_dyn.requires_grad = False
            self.B_dyn.requires_grad = False
            self.raw_eta_gate.requires_grad = False
            self.raw_eta_A_dyn.requires_grad = False
            self.raw_eta_B_dyn.requires_grad = False

    def get_adaptable_params(self) -> Dict[str, nn.Parameter]:
        """Returns the dictionary of parameters that can be adapted during TTT."""
        if self.stage == 1 or not self.is_ttt_layer:
            return {}
        return {
            "router_weight": self.router_weight,
            "router_bias": self.router_bias,
            "A_dyn": self.A_dyn,
            "B_dyn": self.B_dyn,
        }

    def get_meta_step_sizes(self) -> Dict[str, torch.Tensor]:
        """Returns Softplus-transformed positive step sizes for each adaptable group."""
        if not self.is_ttt_layer:
            return {}
        return {
            "router_weight": F.softplus(self.raw_eta_gate),
            "router_bias": F.softplus(self.raw_eta_gate),
            "A_dyn": F.softplus(self.raw_eta_A_dyn),
            "B_dyn": F.softplus(self.raw_eta_B_dyn),
        }

    def set_adapted_params(self, params: Optional[Dict[str, torch.Tensor]]):
        """Temporarily sets adapted parameters during inner-loop TTT steps."""
        self._adapted_params = params

    def reset_adapted_params(self):
        """Clears adapted parameters, transient KL cache, and resets B_dyn to zero for next episode."""
        self._adapted_params = None
        self._last_anchor_kl = None
        if self.stage == 2 and self.is_ttt_layer:
            with torch.no_grad():
                self.B_dyn.zero_()

    def _apply_dyn_activation(self, z: torch.Tensor) -> torch.Tensor:
        """Applies optional C^1 sparse squared-ReLU key activation with tiny SiLU dead-slot recovery."""
        if self.dyn_activation == "relu2":
            return F.relu(z).pow(2) + 0.01 * F.silu(z)
        return z

    def forward(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        Returns:
            output: [..., d_out]
            logits: [..., N] or [..., N+1]
            gates:  [..., N] or [..., N+1]
        """
        base_out = self.base_layer(x)

        # Retrieve active router parameters
        if self._adapted_params is not None and "router_weight" in self._adapted_params:
            r_weight = self._adapted_params["router_weight"]
            r_bias = self._adapted_params["router_bias"]
        else:
            r_weight = self.router_weight
            r_bias = self.router_bias

        if r_weight.dtype != x.dtype:
            r_weight = r_weight.to(x.dtype)
            r_bias = r_bias.to(x.dtype)

        logits = F.linear(x, r_weight, r_bias) / self.router_temp
        gates = F.softmax(logits, dim=-1)

        # Batched static experts: x [..., d_in] -> [..., N, r] -> [..., N, d_out]
        A_static = self.A_static.to(x.dtype) if self.A_static.dtype != x.dtype else self.A_static
        B_static = self.B_static.to(x.dtype) if self.B_static.dtype != x.dtype else self.B_static

        static_hidden = torch.einsum("...d,nrd->...nr", x, A_static)
        static_out = torch.einsum("...nr,ndr->...nd", static_hidden, B_static)
        static_out = self.expert_norm(static_out)

        if self.stage == 1:
            routed_static = torch.einsum("...nd,...n->...d", static_out, gates)
            return base_out + self.scaling * routed_static, logits, gates

        # Stage 2: Route first N gates to static experts, (N+1)-th gate to dynamic scratchpad
        gates_static = gates[..., : self.num_experts]
        gate_dyn = gates[..., self.num_experts :]  # [..., 1]

        # Conditional static-router KL against frozen Stage 1 router (skipped during inner CLM & on frozen non-TTT routers)
        if self.training and self.reader_enabled and self.router_weight.requires_grad:
            w_anc = self.router_weight_anchor.to(x.dtype) if self.router_weight_anchor.dtype != x.dtype else self.router_weight_anchor
            b_anc = self.router_bias_anchor.to(x.dtype) if self.router_bias_anchor.dtype != x.dtype else self.router_bias_anchor
            with torch.no_grad():
                anc_logits = F.linear(x.detach(), w_anc, b_anc) / self.router_temp
                p_anc = F.softmax(anc_logits, dim=-1).clamp(min=1e-8)
            p_curr = (gates_static / (gates_static.sum(dim=-1, keepdim=True) + 1e-8)).clamp(min=1e-8)
            self._last_anchor_kl = (p_anc * (torch.log(p_anc) - torch.log(p_curr))).sum(dim=-1).mean()

        routed_static = torch.einsum("...nd,...n->...d", static_out, gates_static)
        total_out = base_out + self.scaling * routed_static

        # Stage 2 Outer Meta-Reader (decoupled from static softmax gates; active only at query/generation time)
        if self.use_meta_reader and self.reader_enabled:
            A_r = self.A_reader.detach() if self._detach_reader_in_inner else self.A_reader
            B_r = self.B_reader.detach() if self._detach_reader_in_inner else self.B_reader
            A_r_unit = F.normalize(A_r.float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
            B_r = B_r.to(x.dtype) if B_r.dtype != x.dtype else B_r
            reader_out = F.linear(F.linear(x, A_r_unit), B_r)
            total_out = total_out + self.reader_scaling * reader_out

        if not self.is_ttt_layer:
            return total_out, logits, gates

        # Dynamic Scratchpad (TTT layers only) — decouple A_dyn and B_dyn lookups for B_dyn-only TTT
        curr_A_dyn = (
            self._adapted_params["A_dyn"]
            if (self._adapted_params is not None and "A_dyn" in self._adapted_params)
            else self.A_dyn
        )
        curr_B_dyn = (
            self._adapted_params["B_dyn"]
            if (self._adapted_params is not None and "B_dyn" in self._adapted_params)
            else self.B_dyn
        )

        curr_A_dyn = curr_A_dyn.to(x.dtype) if curr_A_dyn.dtype != x.dtype else curr_A_dyn
        curr_B_dyn = curr_B_dyn.to(x.dtype) if curr_B_dyn.dtype != x.dtype else curr_B_dyn

        if self.dyn_activation == "relu2":
            # Input RMSNorm equalizes pre-activation variance across v/o/up/down; +0.25 floor prevents
            # dead negative-orthant noise (-0.002) and single-slot spikes from blowing up to norm sqrt(r_dyn)
            x_key = self.expert_norm(x)
            dyn_act = self._apply_dyn_activation(F.linear(x_key, curr_A_dyn))
            dyn_hidden = dyn_act * torch.rsqrt(dyn_act.pow(2).mean(-1, keepdim=True) + 0.25)
        else:
            dyn_hidden = self.expert_norm(F.linear(x, curr_A_dyn))  # [..., r_dyn]
        dyn_out = F.linear(dyn_hidden, curr_B_dyn)  # [..., d_out]
        routed_dyn = gate_dyn * dyn_out

        total_out = total_out + self.dyn_scaling * routed_dyn
        return total_out, logits, gates
