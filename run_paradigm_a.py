"""
Dedicated Paradigm A Pipeline Runner for Meta-MoLE-TTT.
Focuses on Fast-Weight Scratchpad Working Memory & Context Compression.

Stages:
  1: (Optional) Train ERM static collaborative anchors.
  surgery: Gate surgery N -> N+1 (reuses tier1/stage1 anchors if available).
  2: FOMAML meta-training specifically for Paradigm A (compiles premise into B_dyn, evaluates on isolated query).
  eval: Head-to-head benchmark evaluation (Base Model vs. Meta-MoLE-TTT Memory Recall).
  full: Surgery -> Stage 2 -> Eval.
"""

import argparse
import os
import sys
import time
from typing import Any, Dict

import torch
import yaml

from src.data.benchmarks import (
    PARADIGM_A_SAMPLE_ITEMS,
    compute_qa_metrics,
    extract_answer,
    load_paradigm_a_benchmark,
)
from src.data.paradigm_a_datamodule import create_paradigm_a_episodic_loader
from src.data.stage1_datamodule import create_stage1_dataloader
from src.models.model_wrapper import MetaMoLEModel
from src.trainers.stage1_erm_trainer import Stage1ERMTrainer
from src.trainers.stage2_fomaml_trainer import Stage2FOMAMLTrainer
from src.trainers.ttt_inference_engine import TTTInferenceEngine
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def build_model_and_tokenizer(cfg: Dict[str, Any], device: torch.device):
    model_cfg = cfg["model"]
    model_name = model_cfg.get("name_or_path", "Qwen/Qwen2.5-0.5B-Instruct")

    print(f"[Paradigm A] Loading base model and tokenizer: {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32

    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map=device if device.type == "cuda" else None,
    )
    if device.type != "cuda":
        base_model.to(device)

    mole_model = MetaMoLEModel(
        base_model=base_model,
        target_modules=model_cfg.get("target_modules"),
        ttt_target_modules=model_cfg.get("ttt_target_modules"),
        num_experts=model_cfg.get("num_experts", 3),
        rank=model_cfg.get("rank", 8),
        dyn_rank=model_cfg.get("dyn_rank"),
        dyn_activation=model_cfg.get("dyn_activation", "identity"),
        reader_rank=model_cfg.get("reader_rank", 16),
        reader_scaling=float(model_cfg.get("reader_scaling", 2.0)),
        alpha=model_cfg.get("alpha", 0.4),
        router_temp=model_cfg.get("router_temp", 1.0),
        ttt_layer_indices=model_cfg.get("ttt_layer_indices", "upper_half"),
    )

    return mole_model, tokenizer


def run_stage1(cfg: Dict[str, Any], device: torch.device):
    print("=" * 70)
    print("PARADIGM A - STAGE 1: Static MoLE Anchor Stabilization (ERM)")
    print("=" * 70)
    mole_model, tokenizer = build_model_and_tokenizer(cfg, device)
    s1_cfg = cfg["stage1"]

    train_loader = create_stage1_dataloader(
        tokenizer=tokenizer,
        dataset_name_or_path=s1_cfg.get("dataset_name_or_path", "yahma/alpaca-cleaned"),
        batch_size=s1_cfg.get("batch_size", 4),
        max_length=s1_cfg.get("max_length", 512),
        num_samples=s1_cfg.get("total_steps", 500) * s1_cfg.get("batch_size", 4),
    )

    trainer = Stage1ERMTrainer(
        model=mole_model,
        train_dataloader=train_loader,
        lr_experts=float(s1_cfg.get("lr_experts", 1e-4)),
        lr_router=float(s1_cfg.get("lr_router", 5e-4)),
        weight_decay=float(s1_cfg.get("weight_decay", 0.01)),
        total_steps=s1_cfg.get("total_steps", 500),
        warmup_steps=s1_cfg.get("warmup_steps", 50),
        lambda_bal=float(s1_cfg.get("lambda_bal", 0.01)),
        lambda_z=float(s1_cfg.get("lambda_z", 1e-3)),
        lambda_ortho=float(s1_cfg.get("lambda_ortho", 0.05)),
        temp_start=float(s1_cfg.get("temp_start", 1.5)),
        temp_end=float(s1_cfg.get("temp_end", 0.7)),
        logging_steps=s1_cfg.get("logging_steps", 25),
        save_steps=s1_cfg.get("save_steps", 250),
        output_dir=s1_cfg.get("output_dir", "checkpoints/paradigm_a/stage1"),
        device=device,
    )
    trainer.train()
    print("[Paradigm A] Stage 1 Completed.")


def run_surgery(cfg: Dict[str, Any], device: torch.device):
    print("=" * 70)
    print("PARADIGM A - GATE SURGERY: N -> N+1 Gate Expansion")
    print("=" * 70)
    mole_model, _ = build_model_and_tokenizer(cfg, device)
    surg_cfg = cfg["surgery"]

    # Prioritize this config's Stage 1 directory first so matching num_experts is loaded cleanly
    s1_primary = cfg["stage1"].get("output_dir", "checkpoints/paradigm_a/stage1")
    s1_alt = surg_cfg.get("stage1_source_dir")
    candidates = [c for c in [s1_primary, s1_alt] if c]

    chosen_s1 = None
    for cand in candidates:
        if os.path.exists(os.path.join(cand, "meta_mole_weights.pt")):
            chosen_s1 = cand
            break

    if chosen_s1:
        print(f"[Paradigm A] Loading static anchor weights from {chosen_s1}...")
        mole_model.load_mole_weights(chosen_s1, strict=False)
    else:
        print("[Paradigm A] Warning: No Stage 1 checkpoint found. Using fresh random initialization for anchors.")

    enable_reader = bool(surg_cfg.get("enable_meta_reader", True))
    print(f"[Paradigm A] Performing expand_for_stage2_surgery(enable_meta_reader={enable_reader})...")
    mole_model.expand_for_stage2_surgery(
        freeze_static_experts=surg_cfg.get("freeze_static_experts", True),
        scratchpad_bias_init=float(surg_cfg.get("scratchpad_bias_init", -2.0)),
        enable_meta_reader=enable_reader,
    )

    save_dir = surg_cfg.get("output_dir", "checkpoints/paradigm_a/stage2_init")
    print(f"[Paradigm A] Saving surgery checkpoint to {save_dir}...")
    mole_model.save_mole_weights(save_dir)
    print("[Paradigm A] Gate Surgery Completed.")


def run_stage2(cfg: Dict[str, Any], device: torch.device):
    print("=" * 70)
    print("PARADIGM A - STAGE 2: FOMAML Fast-Weight Memory Meta-Training")
    print("Inner loop ingests premise into B_dyn; outer loop evaluates isolated query")
    print("=" * 70)
    mole_model, tokenizer = build_model_and_tokenizer(cfg, device)
    surg_ckpt = cfg["surgery"].get("output_dir", "checkpoints/paradigm_a/stage2_init")
    s2_cfg = cfg["stage2"]

    mole_model.expand_for_stage2_surgery(
        freeze_static_experts=cfg["surgery"].get("freeze_static_experts", True),
        scratchpad_bias_init=float(cfg["surgery"].get("scratchpad_bias_init", 0.8)),
        enable_meta_reader=bool(cfg["surgery"].get("enable_meta_reader", True)),
    )

    s2_out_dir = s2_cfg.get("output_dir", "checkpoints/paradigm_a/stage2")
    if os.path.exists(os.path.join(s2_out_dir, "meta_mole_weights.pt")):
        print(f"[Paradigm A] Resuming continuous meta-training from existing Stage 2 checkpoint: {s2_out_dir}...")
        mole_model.load_mole_weights(s2_out_dir, strict=False)
    elif os.path.exists(os.path.join(surg_ckpt, "meta_mole_weights.pt")):
        print(f"[Paradigm A] Loading surgery checkpoint from {surg_ckpt}...")
        mole_model.load_mole_weights(surg_ckpt, strict=False)

    support_mode = s2_cfg.get("support_mode", "chunked_clm")
    maml_mode = s2_cfg.get("maml_mode", "fomaml")
    write_bridge_mode = s2_cfg.get("write_bridge_mode", "step0_st")
    adapt_only_b_dyn = bool(s2_cfg.get("adapt_only_b_dyn", True))
    inner_opt = s2_cfg.get("inner_opt", "muon")
    accum_chunks = bool(s2_cfg.get("accum_chunks", True))
    surprise_weighting = bool(s2_cfg.get("surprise_weighting", True))
    chunk_size = int(s2_cfg.get("chunk_size", 256))
    chunk_stride = int(s2_cfg.get("chunk_stride", 192))
    max_chunks = int(s2_cfg.get("max_chunks", 16))
    inner_chunk_bs = int(s2_cfg.get("inner_chunk_batch_size", 2))
    haystack_tokens = int(s2_cfg.get("haystack_tokens", 512))
    max_queries_per_passage = int(s2_cfg.get("max_queries_per_passage", 4))

    episodes = create_paradigm_a_episodic_loader(
        tokenizer=tokenizer,
        dataset_name_or_path=s2_cfg.get("dataset_name_or_path", "mixed"),
        max_length=s2_cfg.get("max_length", 512),
        num_episodes=s2_cfg.get("total_episodes", 200),
        support_mode=support_mode,
        chunk_size=chunk_size,
        chunk_stride=chunk_stride,
        max_chunks=max_chunks,
        haystack_tokens=haystack_tokens,
        max_queries_per_passage=max_queries_per_passage,
    )

    trainer = Stage2FOMAMLTrainer(
        model=mole_model,
        episodes=episodes,
        inner_steps=s2_cfg.get("inner_steps", 5),
        meta_lr_gate=float(s2_cfg.get("meta_lr_gate", 2e-4)),
        meta_lr_scratchpad=float(s2_cfg.get("meta_lr_scratchpad", 2e-4)),
        meta_lr_eta=float(s2_cfg.get("meta_lr_eta", 1e-3)),
        meta_lr_reader=float(s2_cfg.get("meta_lr_reader", 5e-4)),
        gamma_kl=float(s2_cfg.get("gamma_kl", 0.1)),
        gamma_ortho=float(s2_cfg.get("gamma_ortho", 0.05)),
        lambda_kl=float(s2_cfg.get("lambda_kl", 0.1)),
        lambda_cd=float(s2_cfg.get("lambda_cd", 0.0)),
        cd_temp=float(s2_cfg.get("cd_temp", 1.5)),
        cd_top_k=int(s2_cfg.get("cd_top_k", 32)),
        meta_batch_size=s2_cfg.get("meta_batch_size", 2),
        total_episodes=s2_cfg.get("total_episodes", 200),
        inner_chunk_batch_size=inner_chunk_bs,
        maml_mode=maml_mode,
        inner_opt=inner_opt,
        accum_chunks=accum_chunks,
        surprise_weighting=surprise_weighting,
        adapt_only_b_dyn=adapt_only_b_dyn,
        write_bridge_mode=write_bridge_mode,
        inner_weight_decay=float(s2_cfg.get("inner_weight_decay", 0.02)),
        target_inner_ce=float(s2_cfg.get("target_inner_ce", 0.40)),
        target_tail_nll=float(s2_cfg.get("target_tail_nll", 1.80)),
        adaptive_inner_steps=bool(s2_cfg.get("adaptive_inner_steps", False)),
        adaptive_step_scale=float(s2_cfg.get("adaptive_step_scale", 3.5)),
        logging_episodes=s2_cfg.get("logging_episodes", 20),
        save_episodes=s2_cfg.get("save_episodes", 100),
        output_dir=s2_cfg.get("output_dir", "checkpoints/paradigm_a/stage2"),
        device=device,
    )
    trainer.train()
    print("[Paradigm A] Stage 2 Meta-Training Completed.")


def run_eval(cfg: Dict[str, Any], device: torch.device, compare_perk: bool = False):
    inf_cfg = cfg["inference"]
    suite = inf_cfg.get("eval_suite", "hotpotqa")
    num_samples = int(inf_cfg.get("eval_num_samples", 18))
    haystack_tokens = int(inf_cfg.get("haystack_tokens", 1024))
    support_mode = inf_cfg.get("support_mode", "chunked_clm")
    adapt_only_b_dyn = bool(inf_cfg.get("adapt_only_b_dyn", True))
    inner_opt = inf_cfg.get("inner_opt", "muon")
    accum_chunks = bool(inf_cfg.get("accum_chunks", True))
    surprise_weighting = bool(inf_cfg.get("surprise_weighting", True))
    chunk_size = int(inf_cfg.get("chunk_size", 256))
    chunk_stride = int(inf_cfg.get("chunk_stride", 192))
    max_chunks = int(inf_cfg.get("max_chunks", 32))
    inner_chunk_bs = int(inf_cfg.get("inner_chunk_batch_size", 2))
    max_new_tokens = int(inf_cfg.get("max_new_tokens", 128))

    print("=" * 75)
    print(
        f"PARADIGM A - EVALUATION: Suite='{suite}' | Mode='{support_mode}' | "
        f"InnerOpt='{inner_opt}' (accum={accum_chunks}, only_B={adapt_only_b_dyn}, "
        f"dyn_rank={cfg['model'].get('dyn_rank', cfg['model'].get('rank', 8))}, "
        f"dyn_act={cfg['model'].get('dyn_activation', 'identity')})"
    )
    print(f"Chunked CLM: chunk_size={chunk_size}, stride={chunk_stride}, max_chunks={max_chunks}")
    print("=" * 75)

    mole_model, tokenizer = build_model_and_tokenizer(cfg, device)
    s2_ckpt = cfg["stage2"].get("output_dir", "checkpoints/paradigm_a/stage2")

    mole_model.expand_for_stage2_surgery(
        freeze_static_experts=cfg["surgery"].get("freeze_static_experts", True),
        scratchpad_bias_init=float(cfg["surgery"].get("scratchpad_bias_init", 0.8)),
        enable_meta_reader=bool(cfg["surgery"].get("enable_meta_reader", True)),
    )
    if os.path.exists(os.path.join(s2_ckpt, "meta_mole_weights.pt")):
        print(f"[Paradigm A] Loading trained checkpoint from {s2_ckpt}...")
        mole_model.load_mole_weights(s2_ckpt, strict=False)

    engine = TTTInferenceEngine(
        model=mole_model,
        tokenizer=tokenizer,
        inner_steps=inf_cfg.get("inner_steps", 12),
        support_mode=support_mode,
        chunk_size=chunk_size,
        chunk_stride=chunk_stride,
        max_chunks=max_chunks,
        inner_chunk_batch_size=inner_chunk_bs,
        inner_opt=inner_opt,
        accum_chunks=accum_chunks,
        surprise_weighting=surprise_weighting,
        adapt_only_b_dyn=adapt_only_b_dyn,
        inner_weight_decay=float(inf_cfg.get("inner_weight_decay", 0.02)),
        target_inner_ce=float(inf_cfg.get("target_inner_ce", 0.40)),
        target_tail_nll=float(inf_cfg.get("target_tail_nll", 1.80)),
        adaptive_inner_steps=bool(inf_cfg.get("adaptive_inner_steps", False)),
        adaptive_step_scale=float(inf_cfg.get("adaptive_step_scale", 3.5)),
        use_memory_eta_floor=bool(inf_cfg.get("use_memory_eta_floor", False)),
        device=device,
    )

    items = load_paradigm_a_benchmark(
        suite=suite,
        num_samples=num_samples,
        haystack_tokens=haystack_tokens,
    )
    print(f"\nRunning {len(items)} Paradigm A evaluation items:\n")

    stats = {
        "base_zero": {"em": 0.0, "f1": 0.0, "sub": 0.0},
        "base_full": {"em": 0.0, "f1": 0.0, "sub": 0.0},
        "mole_mem": {"em": 0.0, "f1": 0.0, "sub": 0.0},
        "no_reader_ablation": {"em": 0.0, "f1": 0.0, "sub": 0.0},
        "vanilla_single_lora": {"em": 0.0, "f1": 0.0, "sub": 0.0},
    }
    depth_stats: Dict[str, Dict[str, float]] = {
        d: {"n": 0.0, "sub": 0.0, "f1": 0.0} for d in ("start", "middle", "end")
    }

    for idx, item in enumerate(items):
        premise_words = len((item.context_premise or "").split())
        print("-" * 75)
        print(f"Test [{idx+1}/{len(items)}]: {item.task_name} (~{premise_words} words)")
        print(f"Target Query : \"{item.query_input[:120]}\"")
        print(f"Ground Truth : {item.ground_truth}")

        full_context_query = f"{item.context_premise}\n\nQuestion: {item.query_input}"

        orig_scalings = [(l.scaling, l.dyn_scaling) for l in mole_model.mole_layers]
        orig_steps = engine.inner_steps

        # 1. Base Model (Zero Context in Prompt — sanity check, all MoLE/Reader/Scratchpad off)
        mole_model.set_reader_enabled(False)
        for l in mole_model.mole_layers:
            l.scaling = 0.0
            l.dyn_scaling = 0.0
        engine.inner_steps = 0
        base_zero_out = engine.adapt_and_generate(
            query_prompt=item.query_input,
            few_shot_demos=None,
            context_premise=None,
            max_new_tokens=max_new_tokens,
            use_memory_system_prompt=True,
        ).strip().replace("\n", " ")

        # 2. Base Model (Full Context in Prompt — prompt-stuffing reference, all MoLE/Reader/Scratchpad off)
        base_full_out = engine.adapt_and_generate(
            query_prompt=full_context_query,
            few_shot_demos=None,
            context_premise=None,
            max_new_tokens=max_new_tokens,
        ).strip().replace("\n", " ")

        # Restore scaling, Meta-Reader & inner steps exclusively for Row 3 (Meta-MoLE-TTT)
        for l_i, l in enumerate(mole_model.mole_layers):
            l.scaling, l.dyn_scaling = orig_scalings[l_i]
        mole_model.set_reader_enabled(True)
        engine.inner_steps = orig_steps

        # 3. Meta-MoLE-TTT (Chunked CLM Scratchpad — Zero Context in Prompt)
        mole_mem_out = engine.adapt_and_generate(
            query_prompt=item.query_input,
            few_shot_demos=None,
            context_premise=item.context_premise,
            max_new_tokens=max_new_tokens,
        ).strip().replace("\n", " ")
        adapt_stats = dict(engine.last_adaptation_stats)

        m_bz = compute_qa_metrics(base_zero_out, item.ground_truth)
        m_bf = compute_qa_metrics(base_full_out, item.ground_truth)
        m_mm = compute_qa_metrics(mole_mem_out, item.ground_truth)

        for key, m in [("base_zero", m_bz), ("base_full", m_bf), ("mole_mem", m_mm)]:
            stats[key]["em"] += m["em"]
            stats[key]["f1"] += m["f1"]
            stats[key]["sub"] += m["substring"]

        if suite == "niah":
            parts = item.task_name.split("_")
            if len(parts) > 1 and parts[1] in depth_stats:
                depth_stats[parts[1]]["n"] += 1.0
                depth_stats[parts[1]]["sub"] += m_mm["substring"]
                depth_stats[parts[1]]["f1"] += m_mm["f1"]

        clm_str = (
            f"CLM={adapt_stats.get('inner_ce_start', 0.0):.2f}->{adapt_stats.get('inner_ce_end', 0.0):.2f} "
            f"K={int(adapt_stats.get('total_steps', 0))} "
            f"g_dyn={adapt_stats.get('mean_gate_dyn', 0.0):.2f}"
        )
        print(f"  [1. Base (Zero Context)]         F1={m_bz['f1']:.2f} Sub={int(m_bz['substring'])} | {base_zero_out[:65]}")
        print(f"  [2. Base (Full Context Prompt)]  F1={m_bf['f1']:.2f} Sub={int(m_bf['substring'])} | {base_full_out[:65]}")
        print(f"  [3. Meta-MoLE-TTT (Scratchpad)]  F1={m_mm['f1']:.2f} Sub={int(m_mm['substring'])} ({clm_str}) | {mole_mem_out[:55]}")

        # 4 & 5. Optional ablations (--compare-perk):
        #   Row 4: Meta-MoLE (No Reader, eta=0.1) — keeps meta-trained A_dyn, ReLU2 keys & g_dyn; disables Reader & static anchors
        #   Row 5: Vanilla Single-LoRA TTT — non-meta-trained orthogonal A_dyn, linear identity key, fixed g_dyn=1.0, Reader OFF
        if compare_perk:
            mole_model.set_reader_enabled(False)
            for l in mole_model.mole_layers:
                l.scaling = 0.0
            engine.ad_hoc_eta = 0.1
            no_reader_out = engine.adapt_and_generate(
                query_prompt=item.query_input,
                few_shot_demos=None,
                context_premise=item.context_premise,
                max_new_tokens=max_new_tokens,
            ).strip().replace("\n", " ")

            saved_ttt_state = []
            for l_i, l in enumerate(mole_model.mole_layers):
                if l.is_ttt_layer:
                    saved_ttt_state.append((
                        l_i,
                        l.A_dyn.data.clone(),
                        l.dyn_activation,
                        l.router_weight.data.clone(),
                        l.router_bias.data.clone(),
                    ))
            try:
                with torch.no_grad():
                    for l_i, _, _, _, _ in saved_ttt_state:
                        l = mole_model.mole_layers[l_i]
                        with torch.random.fork_rng():
                            torch.manual_seed(1000 + l_i)
                            flat_a = torch.empty(l.dyn_rank, l.in_features, dtype=torch.float32)
                            torch.nn.init.orthogonal_(flat_a)
                        l.A_dyn.data.copy_(flat_a.to(device=l.A_dyn.device, dtype=l.A_dyn.dtype))
                        l.dyn_activation = "identity"
                        l.router_weight.data.zero_()
                        l.router_bias.data.fill_(-20.0)
                        l.router_bias.data[-1] = 20.0  # Fixed g_dyn = 1.0 (no MoLE routing)

                vanilla_lora_out = engine.adapt_and_generate(
                    query_prompt=item.query_input,
                    few_shot_demos=None,
                    context_premise=item.context_premise,
                    max_new_tokens=max_new_tokens,
                ).strip().replace("\n", " ")
            finally:
                with torch.no_grad():
                    for l_i, a_orig, act_orig, rw_orig, rb_orig in saved_ttt_state:
                        l = mole_model.mole_layers[l_i]
                        l.A_dyn.data.copy_(a_orig)
                        l.dyn_activation = act_orig
                        l.router_weight.data.copy_(rw_orig)
                        l.router_bias.data.copy_(rb_orig)
                engine.ad_hoc_eta = None
                for l_i, l in enumerate(mole_model.mole_layers):
                    l.scaling, l.dyn_scaling = orig_scalings[l_i]
                mole_model.set_reader_enabled(True)

            m_nr = compute_qa_metrics(no_reader_out, item.ground_truth)
            m_vl = compute_qa_metrics(vanilla_lora_out, item.ground_truth)
            for k_stat, m_stat in [("no_reader_ablation", m_nr), ("vanilla_single_lora", m_vl)]:
                stats[k_stat]["em"] += m_stat["em"]
                stats[k_stat]["f1"] += m_stat["f1"]
                stats[k_stat]["sub"] += m_stat["substring"]
            print(f"  [4. Meta-MoLE (No Reader, 0.1)]  F1={m_nr['f1']:.2f} Sub={int(m_nr['substring'])} | {no_reader_out[:65]}")
            print(f"  [5. Vanilla Single-LoRA TTT]     F1={m_vl['f1']:.2f} Sub={int(m_vl['substring'])} | {vanilla_lora_out[:65]}")

    n = max(1, len(items))
    print("\n" + "=" * 75)
    print(f"PARADIGM A SUMMARY | Suite='{suite}' (N={len(items)}) | Mode='{support_mode}'")
    print(f"1. Base Model (Zero Context)         : EM={stats['base_zero']['em']/n*100:5.1f}% | F1={stats['base_zero']['f1']/n*100:5.1f}% | Sub={stats['base_zero']['sub']/n*100:5.1f}%")
    print(f"2. Base Model (Full Context Prompt)  : EM={stats['base_full']['em']/n*100:5.1f}% | F1={stats['base_full']['f1']/n*100:5.1f}% | Sub={stats['base_full']['sub']/n*100:5.1f}%")
    print(f"3. Meta-MoLE-TTT (Scratchpad Memory) : EM={stats['mole_mem']['em']/n*100:5.1f}% | F1={stats['mole_mem']['f1']/n*100:5.1f}% | Sub={stats['mole_mem']['sub']/n*100:5.1f}%")
    if compare_perk:
        print(f"4. Meta-MoLE (No Reader, eta=0.1)    : EM={stats['no_reader_ablation']['em']/n*100:5.1f}% | F1={stats['no_reader_ablation']['f1']/n*100:5.1f}% | Sub={stats['no_reader_ablation']['sub']/n*100:5.1f}%")
        print(f"5. Vanilla Single-LoRA TTT (No Meta) : EM={stats['vanilla_single_lora']['em']/n*100:5.1f}% | F1={stats['vanilla_single_lora']['f1']/n*100:5.1f}% | Sub={stats['vanilla_single_lora']['sub']/n*100:5.1f}%")
    if suite == "niah":
        print("-" * 75)
        print("NIAH DEPTH BREAKDOWN (Meta-MoLE-TTT Scratchpad):")
        for depth in ("start", "middle", "end"):
            dn = depth_stats[depth]["n"]
            if dn > 0:
                print(
                    f"  Depth={depth:<6} (N={int(dn):2d}) : "
                    f"F1={depth_stats[depth]['f1']/dn*100:5.1f}% | "
                    f"Sub={depth_stats[depth]['sub']/dn*100:5.1f}%"
                )
    print("=" * 75)


def main():
    parser = argparse.ArgumentParser(description="Paradigm A Runner: Fast-Weight Working Memory")
    parser.add_argument("--config", type=str, default="configs/paradigm_a_qwen05b.yaml", help="Path to YAML config")
    parser.add_argument(
        "--stage",
        type=str,
        default="eval",
        choices=["1", "surgery", "2", "eval", "full"],
        help="Stage to execute",
    )
    parser.add_argument("--device", type=str, default=None, help="Device (cuda or cpu)")
    parser.add_argument("--episodes", type=int, default=None, help="Override total_episodes for Stage 2")
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Override Stage 2 dataset_name_or_path (e.g. niah, mixed, hotpotqa, squad)",
    )
    parser.add_argument(
        "--maml-mode",
        type=str,
        default=None,
        choices=["fomaml", "full"],
        help="Override Stage 2 MAML mode ('fomaml' vs true second-order 'full')",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override Stage 2 checkpoint directory (used by both --stage 2 and --stage eval)",
    )
    parser.add_argument(
        "--inner-steps",
        type=int,
        default=None,
        help="Override inner_steps for both Stage 2 and inference",
    )
    parser.add_argument(
        "--inner-opt",
        type=str,
        default=None,
        choices=["muon", "adam", "sgd"],
        help="Override inner-loop optimizer ('muon', 'adam', or 'sgd')",
    )
    parser.add_argument(
        "--lambda-cd",
        type=float,
        default=None,
        help="Override Stage 2 Top-32 confidence-gated context distillation weight (e.g. 0.5 or 0.0)",
    )
    parser.add_argument(
        "--cd-temp",
        type=float,
        default=None,
        help="Override Stage 2 context distillation temperature (default 1.5)",
    )
    parser.add_argument(
        "--dyn-rank",
        type=int,
        default=None,
        help="Override decoupled dynamic scratchpad rank (e.g. 64)",
    )
    parser.add_argument(
        "--dyn-activation",
        type=str,
        default=None,
        choices=["identity", "relu2"],
        help="Override scratchpad key activation ('identity' or 'relu2')",
    )
    parser.add_argument(
        "--write-bridge",
        type=str,
        default=None,
        choices=["step0_st", "last_step"],
        help="Override Stage 2 FOMAML write bridge ('step0_st' vs 'last_step')",
    )
    parser.add_argument(
        "--adapt-all-inner",
        action="store_true",
        help="Ablation: adapt router & A_dyn in inner loop instead of B_dyn-only fast weights",
    )
    parser.add_argument(
        "--suite",
        type=str,
        default=None,
        choices=["sample", "niah", "squad", "squad_diverse", "hotpotqa", "quality"],
        help="Override Paradigm A evaluation suite",
    )
    parser.add_argument("--num-samples", type=int, default=None, help="Override number of eval samples")
    parser.add_argument("--haystack-tokens", type=int, default=None, help="Override NIAH haystack token length (Stage 2 + eval)")
    parser.add_argument(
        "--support-mode",
        type=str,
        default=None,
        choices=["chunked_clm", "regex"],
        help="Override inner-loop support formatting mode",
    )
    parser.add_argument("--compare-perk", action="store_true", help="Include Single-LoRA CLM TTT (PERK-style) ablation row")
    args = parser.parse_args()

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[Paradigm A] Using device: {device}")

    cfg = load_config(args.config)
    if args.episodes is not None:
        cfg["stage2"]["total_episodes"] = args.episodes
    if args.dataset is not None:
        cfg["stage2"]["dataset_name_or_path"] = args.dataset
    if args.maml_mode is not None:
        cfg["stage2"]["maml_mode"] = args.maml_mode
    if args.output_dir is not None:
        cfg["stage2"]["output_dir"] = args.output_dir
    if args.inner_steps is not None:
        cfg["stage2"]["inner_steps"] = args.inner_steps
        cfg["inference"]["inner_steps"] = args.inner_steps
        cfg["stage2"]["adaptive_inner_steps"] = False
        cfg["inference"]["adaptive_inner_steps"] = False
    if args.inner_opt is not None:
        cfg["stage2"]["inner_opt"] = args.inner_opt
        cfg["inference"]["inner_opt"] = args.inner_opt
    if args.lambda_cd is not None:
        cfg["stage2"]["lambda_cd"] = args.lambda_cd
    if args.cd_temp is not None:
        cfg["stage2"]["cd_temp"] = args.cd_temp
    if args.dyn_rank is not None:
        cfg["model"]["dyn_rank"] = args.dyn_rank
    if args.dyn_activation is not None:
        cfg["model"]["dyn_activation"] = args.dyn_activation
    if args.write_bridge is not None:
        cfg["stage2"]["write_bridge_mode"] = args.write_bridge
    if args.adapt_all_inner:
        cfg["stage2"]["adapt_only_b_dyn"] = False
        cfg["inference"]["adapt_only_b_dyn"] = False
    if args.suite is not None:
        cfg["inference"]["eval_suite"] = args.suite
    if args.num_samples is not None:
        cfg["inference"]["eval_num_samples"] = args.num_samples
    if args.haystack_tokens is not None:
        cfg["stage2"]["haystack_tokens"] = args.haystack_tokens
        cfg["inference"]["haystack_tokens"] = args.haystack_tokens
    if args.support_mode is not None:
        cfg["stage2"]["support_mode"] = args.support_mode
        cfg["inference"]["support_mode"] = args.support_mode

    if args.stage == "1":
        run_stage1(cfg, device)
    elif args.stage == "surgery":
        run_surgery(cfg, device)
    elif args.stage == "2":
        run_stage2(cfg, device)
    elif args.stage == "eval":
        run_eval(cfg, device, compare_perk=args.compare_perk)
    elif args.stage == "full":
        s2_out = cfg["stage2"].get("output_dir", "checkpoints/paradigm_a/stage2")
        surg_out = cfg["surgery"].get("output_dir", "checkpoints/paradigm_a/stage2_init")
        if not os.path.exists(os.path.join(s2_out, "meta_mole_weights.pt")) and not os.path.exists(
            os.path.join(surg_out, "meta_mole_weights.pt")
        ):
            run_surgery(cfg, device)
        run_stage2(cfg, device)
        run_eval(cfg, device, compare_perk=args.compare_perk)


if __name__ == "__main__":
    main()

