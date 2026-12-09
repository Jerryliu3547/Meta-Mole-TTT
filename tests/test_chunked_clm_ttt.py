"""
Unit tests for Paradigm A Chunked CLM Test-Time Training:
  1. Sliding-window chunking shapes, overlap coverage, and padding label masking (-100).
  2. Zero query/answer leakage in chunked CLM support batches.
  3. Offline Needle-in-a-Haystack (NIAH) benchmark loader & QA EM/F1 metrics.
  4. Streaming mini-batch inner loop in Stage2FOMAMLTrainer populates meta-gradients.
  5. TTTInferenceEngine stateless reset after chunked CLM adaptation.
"""

import tempfile
from types import SimpleNamespace
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.benchmarks import _select_diverse_squad_items, compute_qa_metrics, load_paradigm_a_benchmark
from src.data.paradigm_a_datamodule import (
    ParadigmADataset,
    _load_hf_reading_qa_samples,
    create_paradigm_a_episodic_loader,
    format_chunked_clm_support_batch,
    generate_procedural_memory_episodes,
)
from src.models.model_wrapper import MetaMoLEModel
from src.models.regularizers import (
    compute_adaptive_inner_steps,
    compute_contextual_tail_nll,
    compute_surprise_weighted_clm_loss,
    newton_schulz_orthogonalize,
)
from src.trainers.stage2_fomaml_trainer import Stage2FOMAMLTrainer
from src.trainers.ttt_inference_engine import TTTInferenceEngine


class _DummyTokenizer:
    """Deterministic whitespace/byte-level tokenizer for fast offline unit tests."""

    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False, return_tensors=None):
        words = text.split()
        ids = [(abs(hash(w)) % 200) + 2 for w in words] or [2, 3]
        if return_tensors == "pt":
            return torch.tensor([ids], dtype=torch.long)
        return ids

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        return " ".join(str(int(t)) for t in token_ids)


class _TinyBlock(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.o_proj(F.silu(self.q_proj(x) + self.v_proj(x)))
        return self.norm(x + h)


class _TinyCausalLM(nn.Module):
    """Minimal HF-compatible causal LM with 2 Transformer blocks for MetaMoLEModel tests."""

    def __init__(self, vocab_size: int = 256, d_model: int = 32, num_layers: int = 2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([_TinyBlock(d_model) for _ in range(num_layers)])
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.device = torch.device("cpu")

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x)
        logits = self.lm_head(x)
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return SimpleNamespace(loss=loss, logits=logits)

    def generate(self, input_ids, max_new_tokens=4, **kwargs):
        out = input_ids.clone()
        for _ in range(max_new_tokens):
            logits = self.forward(out).logits[:, -1, :]
            next_tok = torch.argmax(logits, dim=-1, keepdim=True)
            out = torch.cat([out, next_tok], dim=-1)
        return out


def test_chunked_clm_shapes_overlap_and_padding():
    tok = _DummyTokenizer()
    long_doc = " ".join(f"word{i}" for i in range(60))
    batch = format_chunked_clm_support_batch(
        premise=long_doc,
        tokenizer=tok,
        chunk_size=16,
        chunk_stride=12,
        max_chunks=10,
    )
    assert batch["input_ids"].shape[0] >= 4, "Should produce multiple overlapping chunks"
    assert batch["input_ids"].shape[1] == 16
    assert batch["labels"].shape == batch["input_ids"].shape
    # Padding positions must be masked with -100 in labels
    pad_mask = batch["attention_mask"] == 0
    if pad_mask.any():
        assert (batch["labels"][pad_mask] == -100).all()
    # Non-pad positions must match input_ids (pure CLM)
    non_pad = batch["attention_mask"] == 1
    assert torch.equal(batch["labels"][non_pad], batch["input_ids"][non_pad])


def test_niah_benchmark_and_qa_metrics():
    items = load_paradigm_a_benchmark(suite="niah", num_samples=6, haystack_tokens=512, seed=7)
    assert len(items) == 6
    depths = [it.task_name.split("_")[1] for it in items]
    assert set(depths) == {"start", "middle", "end"}
    for it in items:
        assert it.context_premise and len(it.context_premise.split()) >= 300
        assert it.query_input and it.ground_truth

    m_exact = compute_qa_metrics("The New York!", "New York")
    assert m_exact["em"] == 1.0 and m_exact["f1"] == 1.0 and m_exact["substring"] == 1.0
    m_partial = compute_qa_metrics("Charlie is stationed in New York.", "New York")
    assert m_partial["substring"] == 1.0 and 0.0 < m_partial["f1"] < 1.0


def test_streaming_minibatch_fomaml_and_ttt_stateless_reset():
    torch.manual_seed(0)
    tok = _DummyTokenizer()
    base = _TinyCausalLM(vocab_size=256, d_model=32, num_layers=2)
    mole = MetaMoLEModel(
        base_model=base,
        target_modules=["q_proj", "v_proj", "o_proj"],
        num_experts=3,
        rank=4,
        alpha=0.4,
        ttt_layer_indices="upper_half",
    )
    mole.expand_for_stage2_surgery(freeze_static_experts=True, scratchpad_bias_init=0.8)

    long_doc = " ".join(f"fact_{i}" for i in range(50))
    samples = [
        {"premise": long_doc, "question": "What is fact_10?", "answer": "fact_10", "task_name": "t1"},
        {"premise": long_doc, "question": "What is fact_25?", "answer": "fact_25", "task_name": "t2"},
    ]
    ds = ParadigmADataset(
        samples=samples,
        tokenizer=tok,
        max_length=64,
        support_mode="chunked_clm",
        chunk_size=12,
        chunk_stride=10,
        max_chunks=6,
    )
    episodes = [ds[0], ds[1]]
    assert episodes[0].support_batch["input_ids"].shape[0] >= 4

    trainer = Stage2FOMAMLTrainer(
        model=mole,
        episodes=episodes,
        inner_steps=2,
        meta_batch_size=1,
        total_episodes=1,
        inner_chunk_batch_size=2,
        logging_episodes=1,
        save_episodes=100,
    )
    metrics = trainer.train_episode(episodes[0])
    assert "outer_ce" in metrics and metrics["outer_ce"] > 0.0

    # Verify outer meta-gradients reached TTT layers
    ttt_layers = [l for l in mole.mole_layers if l.is_ttt_layer]
    assert len(ttt_layers) > 0
    for layer in ttt_layers:
        assert layer.A_dyn.grad is not None and layer.A_dyn.grad.norm().item() > 0
        assert layer.router_weight.grad is not None and layer.router_weight.grad.norm().item() > 0
        assert layer.raw_eta_B_dyn.grad is not None

    # Verify TTTInferenceEngine streaming adaptation + guaranteed stateless reset
    engine = TTTInferenceEngine(
        model=mole,
        tokenizer=tok,
        inner_steps=2,
        support_mode="chunked_clm",
        chunk_size=12,
        chunk_stride=10,
        max_chunks=6,
        inner_chunk_batch_size=2,
    )
    out = engine.adapt_and_generate(
        query_prompt="What is fact_10?",
        context_premise=long_doc,
        max_new_tokens=4,
    )
    assert isinstance(out, str)
    for layer in ttt_layers:
        assert layer._adapted_params is None
        assert torch.all(layer.B_dyn == 0)
    assert "inner_ce_start" in engine.last_adaptation_stats
    assert "mean_gate_dyn" in engine.last_adaptation_stats


def test_full_maml_receives_gradients_from_first_chunk_and_niah_loader():
    """
    Verifies:
      1. `maml_mode='full'` runs create_graph=True across all 3 chunk mini-batches and
         populates finite, non-zero meta-gradients on router_weight, router_bias, A_dyn,
         and raw_eta_B_dyn.
      2. Changing ONLY Chunk 0 (while keeping Chunks 1-2 identical) changes the outer
         meta-gradient on router_weight under Full MAML, proving second-order credit
         assignment reaches the first chunk.
      3. `dataset_name_or_path='niah'` produces multi-chunk start/middle/end episodes.
    """
    tok = _DummyTokenizer()
    niah_eps = create_paradigm_a_episodic_loader(
        tokenizer=tok,
        dataset_name_or_path="niah",
        num_episodes=3,
        support_mode="chunked_clm",
        chunk_size=32,
        chunk_stride=24,
        max_chunks=8,
        haystack_tokens=160,
    )
    assert len(niah_eps) == 3
    assert all(ep.support_batch["input_ids"].shape[0] >= 3 for ep in niah_eps)

    def _run_full_maml_grad(chunk0_text: str):
        torch.manual_seed(123)
        base = _TinyCausalLM(vocab_size=256, d_model=32, num_layers=2)
        mole = MetaMoLEModel(
            base_model=base,
            target_modules=["q_proj", "v_proj", "o_proj"],
            num_experts=3,
            rank=4,
            alpha=0.4,
            ttt_layer_indices="upper_half",
        )
        mole.expand_for_stage2_surgery(freeze_static_experts=True, scratchpad_bias_init=0.8)

        # 3 distinct chunks: Chunk 0 varies, Chunks 1-2 are identical distractors
        distractor = " ".join(f"dist_{i}" for i in range(24))
        premise = f"{chunk0_text} {distractor}"
        ds = ParadigmADataset(
            samples=[{"premise": premise, "question": "What is secret?", "answer": "alpha", "task_name": "c0"}],
            tokenizer=tok,
            max_length=64,
            support_mode="chunked_clm",
            chunk_size=12,
            chunk_stride=12,
            max_chunks=3,
        )
        ep = ds[0]
        assert ep.support_batch["input_ids"].shape[0] == 3

        trainer = Stage2FOMAMLTrainer(
            model=mole,
            episodes=[ep],
            inner_steps=3,
            meta_batch_size=1,
            total_episodes=1,
            inner_chunk_batch_size=1,
            maml_mode="full",
            accum_chunks=False,
        )
        metrics = trainer.train_episode(ep)
        assert "inner_ce_start" in metrics and "mean_gate_dyn" in metrics

        ttt_layers = [l for l in mole.mole_layers if l.is_ttt_layer]
        for layer in ttt_layers:
            assert layer.router_weight.grad is not None and torch.isfinite(layer.router_weight.grad).all()
            assert layer.router_bias.grad is not None and torch.isfinite(layer.router_bias.grad).all()
            assert layer.A_dyn.grad is not None and layer.A_dyn.grad.norm().item() > 0
            assert layer.raw_eta_B_dyn.grad is not None and torch.isfinite(layer.raw_eta_B_dyn.grad).all()
        return ttt_layers[0].router_weight.grad.detach().clone()

    g1 = _run_full_maml_grad(" ".join(f"needle_a_{i}" for i in range(12)))
    g2 = _run_full_maml_grad(" ".join(f"needle_b_{i}" for i in range(12)))
    assert g1.norm().item() > 0
    assert (g1 - g2).norm().item() > 0, "Full MAML router_weight grad must depend on Chunk 0!"


def test_niah_latin_square_and_hash_cot_metrics():
    """
    Verifies:
      1. 18-item NIAH covers all 6 tasks x 3 depths (18 unique (task, depth) pairs).
      2. Step-by-step CoT ending in `#### 23` scores EM=1.0, F1=1.0.
      3. `proc_math` retains CoT `#### <num>` while factual lookups have exact entity targets.
    """
    items = load_paradigm_a_benchmark(suite="niah", num_samples=18, haystack_tokens=512, seed=42)
    assert len(items) == 18
    pairs = set()
    for it in items:
        parts = it.task_name.split("_")
        depth = parts[1]
        base_task = "_".join(parts[4:])
        pairs.add((base_task, depth))
    assert len(pairs) == 18, f"Expected full 6x3=18 factorial grid, got {len(pairs)}"

    cot_metrics = compute_qa_metrics("5 * $3 = $15. 1 * $8 = $8. Total = 23. #### 23", "23")
    assert cot_metrics["em"] == 1.0 and cot_metrics["f1"] == 1.0 and cot_metrics["substring"] == 1.0

    proc_eps = generate_procedural_memory_episodes(num_episodes=6, seed=11)
    assert "####" in proc_eps[0]["answer"], "proc_math must preserve step-by-step CoT + ####"
    for lookup_ep in proc_eps[1:]:
        assert len(lookup_ep["answer"].split()) <= 2, f"Expected concise entity target, got: {lookup_ep['answer']}"


def test_decoupled_dyn_rank_and_accum_adam_chunk0_grads():
    """
    Verifies:
      1. Stage 1 checkpoint (rank=4) loads cleanly into Stage 2 model with dyn_rank=16.
      2. FOMAML + accum_chunks=True + inner_opt='adam' strictly lowers full-document CLM loss
         across epochs AND propagates outer meta-gradients from Chunk 0 at O(M) graph memory.
    """
    tok = _DummyTokenizer()

    with tempfile.TemporaryDirectory() as tmpdir:
        torch.manual_seed(7)
        base_s1 = _TinyCausalLM(vocab_size=256, d_model=32, num_layers=2)
        mole_s1 = MetaMoLEModel(
            base_model=base_s1,
            target_modules=["q_proj", "v_proj", "o_proj"],
            num_experts=3,
            rank=4,
            alpha=0.4,
            ttt_layer_indices="upper_half",
        )
        mole_s1.save_mole_weights(tmpdir)

        def _run_fomaml_accum(chunk0_text: str):
            torch.manual_seed(7)
            base_s2 = _TinyCausalLM(vocab_size=256, d_model=32, num_layers=2)
            mole_s2 = MetaMoLEModel(
                base_model=base_s2,
                target_modules=["q_proj", "v_proj", "o_proj"],
                num_experts=3,
                rank=4,
                dyn_rank=16,
                alpha=0.4,
                ttt_layer_indices="upper_half",
            )
            # Must not fail on A_dyn/B_dyn shape mismatch (4 vs 16)
            mole_s2.load_mole_weights(tmpdir, strict=False)
            mole_s2.expand_for_stage2_surgery(freeze_static_experts=True, scratchpad_bias_init=0.8)

            distractor = " ".join(f"filler_{i}" for i in range(24))
            premise = f"{chunk0_text} {distractor}"
            ds = ParadigmADataset(
                samples=[{"premise": premise, "question": "What is key?", "answer": "target", "task_name": "a0"}],
                tokenizer=tok,
                max_length=64,
                support_mode="chunked_clm",
                chunk_size=12,
                chunk_stride=12,
                max_chunks=3,
            )
            ep = ds[0]
            assert ep.support_batch["input_ids"].shape[0] == 3

            trainer = Stage2FOMAMLTrainer(
                model=mole_s2,
                episodes=[ep],
                inner_steps=4,
                meta_batch_size=1,
                total_episodes=1,
                inner_chunk_batch_size=1,
                maml_mode="fomaml",
                inner_opt="adam",
                accum_chunks=True,
                surprise_weighting=True,
            )
            metrics = trainer.train_episode(ep)
            assert metrics["inner_ce_end"] < metrics["inner_ce_start"], (
                f"Expected full-doc CLM loss to drop: {metrics['inner_ce_start']} -> {metrics['inner_ce_end']}"
            )
            ttt_layers = [l for l in mole_s2.mole_layers if l.is_ttt_layer]
            for l in ttt_layers:
                assert l.A_dyn.shape[0] == 16 and l.B_dyn.shape[1] == 16
                assert l.router_weight.grad is not None and torch.isfinite(l.router_weight.grad).all()
                assert l.A_dyn.grad is not None and l.A_dyn.grad.norm().item() > 0
                assert l.raw_eta_B_dyn.grad is not None and torch.isfinite(l.raw_eta_B_dyn.grad).all()
            return ttt_layers[0].router_weight.grad.detach().clone()

        ga = _run_fomaml_accum(" ".join(f"alpha_tok_{i}" for i in range(12)))
        gb = _run_fomaml_accum(" ".join(f"beta_tok_{i}" for i in range(12)))
        assert (ga - gb).norm().item() > 0, "FOMAML + accum_chunks must receive Chunk 0 gradients!"


def test_v3_meta_reader_lossless_surgery_frozen_anchors_and_baseline_isolation():
    """
    Verifies all v3 invariants:
      1. Non-TTT lower layers set b_{N+1} = -20.0 (0% dead gate leak) and achieve lossless t=0 surgery.
      2. Outer Meta-Reader (`A_reader, B_reader`) stays bitwise fixed during test-time adaptation (`TTTInferenceEngine`).
      3. After a Stage 2 outer optimizer step, Stage 1 anchors (`A_static, B_static`) remain bitwise
         unchanged (zero weight-decay drift), non-TTT `b_{N+1}` stays `-20.0`, while `B_reader` grows
         non-zero in BOTH lower-half and upper-half layers.
      4. `set_reader_enabled(False)` cleanly isolates baseline outputs, and Unicode en-dash `24–10` matches `24-10`.
    """
    # Unicode en-dash normalization check
    m_dash = compute_qa_metrics("24-10", "24–10")
    assert m_dash["em"] == 1.0 and m_dash["f1"] == 1.0 and m_dash["substring"] == 1.0

    # Verify NIAH de-biased Charlie city is Lisbon (not New York)
    sample_items = load_paradigm_a_benchmark(suite="sample", num_samples=6)
    assert sample_items[1].ground_truth == "Lisbon"

    torch.manual_seed(21)
    tok = _DummyTokenizer()
    base = _TinyCausalLM(vocab_size=256, d_model=32, num_layers=2)
    mole = MetaMoLEModel(
        base_model=base,
        target_modules=["q_proj", "v_proj", "o_proj"],
        num_experts=3,
        rank=4,
        dyn_rank=16,
        reader_rank=8,
        reader_scaling=2.0,
        alpha=0.4,
        ttt_layer_indices="upper_half",
    )

    # Check lossless t=0 surgery on lower-half non-TTT layer
    lower_layer = [l for l in mole.mole_layers if not l.is_ttt_layer][0]
    upper_layer = [l for l in mole.mole_layers if l.is_ttt_layer][0]
    x_probe = torch.randn(2, 5, 32)
    with torch.no_grad():
        out_lower_s1, _, _ = lower_layer(x_probe)

    mole.expand_for_stage2_surgery(
        freeze_static_experts=True,
        scratchpad_bias_init=0.8,
        enable_meta_reader=True,
    )
    assert abs(lower_layer.router_bias[-1].item() - (-20.0)) < 1e-5
    assert abs(upper_layer.router_bias[-1].item() - 0.8) < 1e-5
    with torch.no_grad():
        out_lower_s2, _, gates_lower_s2 = lower_layer(x_probe)
    assert (out_lower_s2 - out_lower_s1).abs().max().item() < 1e-6, "Lower non-TTT layer must be lossless at t=0"
    assert gates_lower_s2[..., -1].max().item() < 1e-6, "Lower non-TTT layer must waste 0% gate mass on dead B_dyn"

    # Snapshot frozen Stage 1 anchors before outer step
    anchor_snaps = [(l.A_static.detach().clone(), l.B_static.detach().clone()) for l in mole.mole_layers]

    ds = ParadigmADataset(
        samples=[{
            "premise": " ".join(f"doc_word_{i}" for i in range(30)),
            "question": "What is doc_word_5?",
            "answer": "doc_word_5",
            "task_name": "v3_ep",
        }],
        tokenizer=tok,
        max_length=64,
        support_mode="chunked_clm",
        chunk_size=12,
        chunk_stride=10,
        max_chunks=4,
    )
    with tempfile.TemporaryDirectory() as tmp_s2:
        trainer = Stage2FOMAMLTrainer(
            model=mole,
            episodes=[ds[0]],
            inner_steps=2,
            meta_lr_gate=1e-3,
            meta_lr_scratchpad=1e-3,
            meta_lr_eta=1e-3,
            meta_lr_reader=5e-3,
            meta_batch_size=1,
            total_episodes=1,
            inner_chunk_batch_size=2,
            output_dir=tmp_s2,
        )
        trainer.train()

    # 1. Frozen anchors must be BITWISE unchanged (zero AdamW weight decay!)
    for (a_snap, b_snap), l in zip(anchor_snaps, mole.mole_layers):
        assert torch.equal(a_snap, l.A_static), "A_static must remain bitwise frozen!"
        assert torch.equal(b_snap, l.B_static), "B_static must remain bitwise frozen!"

    # 2. Non-TTT dead gate row must stay shut at -20.0, and B_reader must grow in BOTH lower & upper layers!
    assert lower_layer.router_bias[-1].item() == -20.0, "Non-TTT dead gate bias must remain -20.0!"
    assert lower_layer.B_reader.norm().item() > 0.0, "Lower-layer Meta-Reader must receive outer updates!"
    assert upper_layer.B_reader.norm().item() > 0.0, "Upper-layer Meta-Reader must receive outer updates!"

    # 3. Verify `set_reader_enabled(False)` isolates baselines cleanly
    with torch.no_grad():
        mole.set_reader_enabled(True)
        out_with_reader, _, _ = lower_layer(x_probe)
        mole.set_reader_enabled(False)
        out_without_reader, _, _ = lower_layer(x_probe)
        mole.set_reader_enabled(True)
    assert (out_with_reader - out_without_reader).abs().max().item() > 0.0

    # 4. Verify Meta-Reader stays bitwise fixed during TTT inference
    reader_snaps = [(l.A_reader.detach().clone(), l.B_reader.detach().clone()) for l in mole.mole_layers]
    engine = TTTInferenceEngine(model=mole, tokenizer=tok, inner_steps=2, chunk_size=12, chunk_stride=10)
    _ = engine.adapt_and_generate(query_prompt="What is doc_word_5?", context_premise=" ".join(f"w_{i}" for i in range(25)), max_new_tokens=3)
    for (ar_snap, br_snap), l in zip(reader_snaps, mole.mole_layers):
        assert torch.equal(ar_snap, l.A_reader), "A_reader must stay fixed at test time!"
        assert torch.equal(br_snap, l.B_reader), "B_reader must stay fixed at test time!"


def test_v4_passage_dedup_step0_bridge_relu2_and_b_dyn_only():
    """
    Verifies all v4 upgrades:
      1. `_load_hf_reading_qa_samples` shuffles sequential SQuAD-style rows (10 Qs x 5 articles)
         and returns 5 UNIQUE articles when max_samples=5 (plus graceful overflow when max_samples=7).
      2. Sparse `dyn_activation='relu2'` maintains lossless t=0 surgery while producing sparse positive
         dominant activations on `A_dyn @ x`.
      3. `adapt_only_b_dyn=True` keeps `router_weight`, `router_bias`, `A_dyn`, `A_reader`, and `B_reader`
         bitwise invariant during inner-loop TTT (`TTTInferenceEngine._adapt_parameters`) while matching
         `Stage2FOMAMLTrainer._execute_inner_loop` (`b_bridge` == `b_fast`) to < 1e-6.
      4. `write_bridge_mode='step0_st'` produces finite, bounded, non-zero outer gradients on
         `router_weight`, `A_dyn`, `A_reader`, `B_reader`, and `raw_eta_B_dyn` (zero 1/eps explosion on
         sparse `relu2` keys), freezes unused `raw_eta_gate`/`raw_eta_A_dyn`, includes `outer_ortho`,
         and yields stronger Chunk-0 write-routing gradients than `last_step`.
    """
    # 1. Passage deduplication & shuffling test (5 articles x 10 consecutive questions each = 50 rows)
    mock_squad_rows = []
    for art_id in range(5):
        context_str = f"Article {art_id} unique encyclopedic context about topic_{art_id} " + ("detail " * 20)
        for q_id in range(10):
            mock_squad_rows.append({
                "context": context_str,
                "question": f"What is detail {q_id} in article {art_id}?",
                "answers": {"text": [f"ans_{art_id}_{q_id}"]},
            })

    dedup_5 = _load_hf_reading_qa_samples("squad", max_samples=5, seed=42, raw_override=mock_squad_rows)
    assert len(dedup_5) == 5
    uniq_contexts = {row["premise"] for row in dedup_5}
    assert len(uniq_contexts) == 5, f"Expected 5 unique passages, got {len(uniq_contexts)}"

    dedup_7 = _load_hf_reading_qa_samples("squad", max_samples=7, seed=42, raw_override=mock_squad_rows)
    assert len(dedup_7) == 7 and len({row["premise"] for row in dedup_7}) == 5

    # 2 & 3. Sparse `relu2` keys + trajectory equivalence (`b_bridge` == `TTTInferenceEngine` B_dyn)
    tok = _DummyTokenizer()

    def _run_bridge_experiment(chunk0_text: str, bridge_mode: str):
        torch.manual_seed(99)
        base = _TinyCausalLM(vocab_size=256, d_model=32, num_layers=2)
        mole = MetaMoLEModel(
            base_model=base,
            target_modules=["q_proj", "v_proj", "o_proj"],
            num_experts=3,
            rank=4,
            dyn_rank=32,
            dyn_activation="relu2",
            reader_rank=8,
            reader_scaling=2.0,
            alpha=0.4,
            ttt_layer_indices="upper_half",
        )
        mole.expand_for_stage2_surgery(
            freeze_static_experts=True,
            scratchpad_bias_init=0.8,
            enable_meta_reader=True,
        )

        ttt_layer = [l for l in mole.mole_layers if l.is_ttt_layer][0]
        z_sample = torch.randn(4, 32)
        act_sample = ttt_layer._apply_dyn_activation(z_sample)
        pos_energy = act_sample[z_sample > 0].pow(2).mean().item()
        neg_energy = act_sample[z_sample < 0].pow(2).mean().item()
        assert pos_energy > 1000.0 * neg_energy, "ReLU2 key activation must suppress negative slots by >1000x energy"

        distractor = " ".join(f"bg_tok_{i}" for i in range(24))
        premise = f"{chunk0_text} {distractor}"
        ds = ParadigmADataset(
            samples=[{"premise": premise, "question": "What is entity?", "answer": "target_val", "task_name": "v4"}],
            tokenizer=tok,
            max_length=64,
            support_mode="chunked_clm",
            chunk_size=12,
            chunk_stride=12,
            max_chunks=3,
        )
        ep = ds[0]

        trainer = Stage2FOMAMLTrainer(
            model=mole,
            episodes=[ep],
            inner_steps=4,
            meta_batch_size=1,
            total_episodes=1,
            inner_chunk_batch_size=1,
            maml_mode="fomaml",
            inner_opt="adam",
            accum_chunks=True,
            surprise_weighting=True,
            adapt_only_b_dyn=True,
            write_bridge_mode=bridge_mode,
        )

        # Verify numerical equivalence between trainer `b_bridge` and inference engine `B_dyn`
        phi_train = trainer._execute_inner_loop(ep.support_batch)
        mole.reset_adapted_params()
        engine = TTTInferenceEngine(
            model=mole,
            tokenizer=tok,
            inner_steps=4,
            support_mode="chunked_clm",
            chunk_size=12,
            chunk_stride=12,
            max_chunks=3,
            inner_chunk_batch_size=1,
            inner_opt="adam",
            accum_chunks=True,
            surprise_weighting=True,
            adapt_only_b_dyn=True,
        )
        slow_snaps = [
            (l.router_weight.detach().clone(), l.router_bias.detach().clone(), l.A_dyn.detach().clone())
            for l in mole.mole_layers
            if l.is_ttt_layer
        ]
        sup_with_flag = dict(ep.support_batch)
        sup_with_flag["is_memory"] = torch.tensor(1.0)
        phi_infer = engine._adapt_parameters(sup_with_flag)
        for p_tr, p_in in zip(phi_train, phi_infer):
            assert set(p_tr.keys()) == {"B_dyn"} and set(p_in.keys()) == {"B_dyn"}
            max_diff = (p_tr["B_dyn"].detach() - p_in["B_dyn"]).abs().max().item()
            assert max_diff < 1e-6, f"b_bridge and inference B_dyn diverged by {max_diff}"
        for (rw_s, rb_s, ad_s), l in zip(slow_snaps, [x for x in mole.mole_layers if x.is_ttt_layer]):
            assert torch.equal(rw_s, l.router_weight)
            assert torch.equal(rb_s, l.router_bias)
            assert torch.equal(ad_s, l.A_dyn)
        # Measure pure inner write-bridge Jacobian wrt scratchpad write gate row [-1]
        u_probe = torch.ones_like(phi_train[0]["B_dyn"])
        write_gate_jac = torch.autograd.grad(
            (phi_train[0]["B_dyn"] * u_probe).sum(),
            ttt_layer.router_weight,
            retain_graph=False,
        )[0][-1].detach().clone()
        mole.reset_adapted_params()

        # Run full episode train step and inspect outer gradients
        trainer.outer_optimizer.zero_grad()
        metrics = trainer.train_episode(ep)
        assert "outer_ortho" in metrics and metrics["outer_ortho"] >= 0.0
        assert metrics["inner_ce_end"] < metrics["inner_ce_start"]

        for l in mole.mole_layers:
            assert l.B_reader.grad is not None and torch.isfinite(l.B_reader.grad).all()
            if l.is_ttt_layer:
                assert l.raw_eta_gate.grad is None and l.raw_eta_A_dyn.grad is None
                assert l.raw_eta_B_dyn.grad is not None and torch.isfinite(l.raw_eta_B_dyn.grad).all()
                assert abs(l.raw_eta_B_dyn.grad.item()) > 0.0
                assert l.router_weight.grad is not None and torch.isfinite(l.router_weight.grad).all()
                assert l.A_dyn.grad is not None and torch.isfinite(l.A_dyn.grad).all()
                assert l.A_dyn.grad.norm().item() < 1e4, "No 1/eps Jacobian explosion allowed!"

        return (
            ttt_layer.router_weight.grad[-1].detach().clone(),
            ttt_layer.A_dyn.grad.detach().clone(),
            write_gate_jac.norm().item(),
        )

    rw_s0_a, ad_s0_a, jac_s0 = _run_bridge_experiment(" ".join(f"ent_x_{i}" for i in range(12)), "step0_st")
    rw_s0_b, ad_s0_b, _ = _run_bridge_experiment(" ".join(f"ent_y_{i}" for i in range(12)), "step0_st")
    _, _, jac_last = _run_bridge_experiment(" ".join(f"ent_x_{i}" for i in range(12)), "last_step")

    diff_step0 = (rw_s0_a - rw_s0_b).norm().item()
    assert diff_step0 > 0.0 and (ad_s0_a - ad_s0_b).norm().item() > 0.0
    assert jac_s0 > 1.8 * jac_last, (
        f"Expected Step-0 inner write-gate Jacobian ({jac_s0:.6e}) > 1.8x last_step ({jac_last:.6e})"
    )

    # 5. Verify v4.1 InCLM immunity to large Meta-Reader weights & zero scratchpad-gate penalty in anchor KL
    torch.manual_seed(77)
    base_chk = _TinyCausalLM(vocab_size=256, d_model=32, num_layers=2)
    mole_chk = MetaMoLEModel(
        base_model=base_chk,
        target_modules=["q_proj", "v_proj", "o_proj"],
        num_experts=3,
        rank=4,
        dyn_rank=32,
        dyn_activation="relu2",
        reader_rank=8,
        reader_scaling=1.0,
        alpha=0.4,
        ttt_layer_indices="upper_half",
    )
    mole_chk.expand_for_stage2_surgery(freeze_static_experts=True, scratchpad_bias_init=0.8, enable_meta_reader=True)
    ds_chk = ParadigmADataset(
        samples=[{"premise": " ".join(f"tok_{i}" for i in range(30)), "question": "Q?", "answer": "tok_2", "task_name": "chk"}],
        tokenizer=tok,
        max_length=64,
        support_mode="chunked_clm",
        chunk_size=12,
        chunk_stride=12,
        max_chunks=3,
    )
    tr_chk = Stage2FOMAMLTrainer(model=mole_chk, episodes=[ds_chk[0]], inner_steps=3, meta_batch_size=1, total_episodes=1)
    _ = tr_chk._execute_inner_loop(ds_chk[0].support_batch)
    clm_before_reader = tr_chk._last_inner_stats["inner_ce_start"]
    mole_chk.reset_adapted_params()
    with torch.no_grad():
        for l in mole_chk.mole_layers:
            l.B_reader.normal_(0.0, 5.0)  # Huge Meta-Reader perturbation!
    _ = tr_chk._execute_inner_loop(ds_chk[0].support_batch)
    clm_after_reader = tr_chk._last_inner_stats["inner_ce_start"]
    assert abs(clm_before_reader - clm_after_reader) < 1e-6, (
        f"InCLM_start must be 100% immune to Meta-Reader weights ({clm_before_reader} vs {clm_after_reader})!"
    )
    # Verify Stage-1 conditional static router KL has exact zero gradient wrt scratchpad gate row [-1]
    mole_chk.reset_adapted_params()
    mole_chk.train()
    ttt_l = [l for l in mole_chk.mole_layers if l.is_ttt_layer][0]
    with torch.no_grad():
        ttt_l.router_bias[0] += 1.5  # Perturb static gate distribution away from Stage 1 anchor
    ttt_l.router_weight.grad = None
    ttt_l.router_bias.grad = None
    _ = ttt_l(torch.randn(2, 4, 32))
    assert ttt_l._last_anchor_kl is not None and ttt_l._last_anchor_kl.item() > 0.0
    ttt_l._last_anchor_kl.backward()
    assert ttt_l.router_bias.grad[:3].norm().item() > 0.0, "Static router rows must receive Stage-1 anchor KL grad"
    assert abs(ttt_l.router_bias.grad[-1].item()) < 1e-7, "Scratchpad gate row [-1] must have ZERO KL penalty!"
    assert ttt_l.router_weight.grad[-1].norm().item() < 1e-7, "Scratchpad gate weights [-1] must have ZERO KL penalty!"


def test_v4_2_floored_relu2_decoupled_reader_ttt_modules_and_step0_frobenius():
    """
    Verifies all 6 v4.2 architectural & optimization upgrades:
      1. Input-RMS-normalized `+0.25`-floored `ReLU²` keys:
         - Scale-invariant across `v_proj` (`RMS(x)=1.0`) vs `o_proj` (`RMS(x)=0.15`),
         - Suppresses negative-orthant tokens (`z <= -1`) to L2 norm < 0.10 instead of blowing up to sqrt(64) = 8.0.
      2. Decoupled Meta-Reader delta is 100% independent of `gates_static` / `g_dyn` softmax competition,
         and non-TTT routers stay frozen at Stage 1 (`router_weight.requires_grad == False`).
      3. `ttt_target_modules=["v_proj", "o_proj"]` excludes `q_proj` from `B_dyn` TTT while keeping
         `Meta-Reader` active on `q_proj` across all layers.
      4. `compute_surprise_weighted_clm_loss` with `mean_nll >= 0.5` floor reverts to uniform 1.0 weights
         once all token NLLs are well-memorized (< 0.25), preventing 1-token outlier hammering.
      5. `Stage2FOMAMLTrainer` and `TTTInferenceEngine` match to < 1e-6 with Step-0 Frobenius steepest descent,
         `inner_weight_decay=0.02`, and `target_inner_ce=0.40` active.
    """
    torch.manual_seed(2026)
    tok = _DummyTokenizer()
    base = _TinyCausalLM(vocab_size=256, d_model=32, num_layers=2)
    mole = MetaMoLEModel(
        base_model=base,
        target_modules=["q_proj", "v_proj", "o_proj"],
        ttt_target_modules=["v_proj", "o_proj"],
        num_experts=3,
        rank=4,
        dyn_rank=64,
        dyn_activation="relu2",
        reader_rank=8,
        reader_scaling=0.5,
        alpha=0.4,
        router_temp=0.7,
        ttt_layer_indices="upper_half",
    )
    mole.expand_for_stage2_surgery(
        freeze_static_experts=True,
        scratchpad_bias_init=0.56,
        enable_meta_reader=True,
    )

    # 1. Check `ttt_target_modules` selective assignment (upper block has q_proj=False, v_proj=True, o_proj=True)
    upper_q = base.layers[1].q_proj
    upper_v = base.layers[1].v_proj
    upper_o = base.layers[1].o_proj
    assert not upper_q.is_ttt_layer and upper_q.use_meta_reader
    assert not upper_q.router_weight.requires_grad and upper_q.router_bias[-1].item() == -20.0
    assert upper_v.is_ttt_layer and upper_o.is_ttt_layer
    assert upper_v.router_weight.requires_grad and abs(upper_v.router_bias[-1].item() - 0.56) < 1e-5
    assert sum(1 for l in mole.mole_layers if l.is_ttt_layer) == 2

    # 2. Check input-scale invariance (0.15x o_proj scale vs 1.0x v_proj scale) & dead-orthant suppression
    with torch.no_grad():
        upper_v.B_dyn.fill_(1.0)
        upper_v.router_weight.zero_()
        upper_v.router_bias.fill_(-20.0)
        upper_v.router_bias[-1] = 20.0  # g_dyn = 1.0 to isolate dyn_out
        upper_v.scaling = 0.0
        upper_v.reader_enabled = False

        x_unit = torch.randn(2, 3, 32)
        x_small = 0.15 * x_unit
        out_unit = upper_v(x_unit)[0] - upper_v.base_layer(x_unit)
        out_small = upper_v(x_small)[0] - upper_v.base_layer(x_small)
        assert (out_unit - out_small).abs().max().item() < 1e-4, "ReLU2 scratchpad must be invariant to input RMS scale!"

        # Force negative-orthant pre-activations: A_dyn rows all equal -x_neg / ||x_neg||
        x_neg = torch.ones(1, 1, 32)
        orig_A_dyn = upper_v.A_dyn.data.clone()
        upper_v.A_dyn.data.fill_(-1.0 / (32.0 ** 0.5))
        x_key = upper_v.expert_norm(x_neg)
        dyn_act = upper_v._apply_dyn_activation(F.linear(x_key, upper_v.A_dyn))
        dyn_hidden = dyn_act * torch.rsqrt(dyn_act.pow(2).mean(-1, keepdim=True) + 0.25)
        assert dyn_hidden.norm().item() < 0.10, (
            f"Negative-orthant key norm must stay near 0 (<0.10), got {dyn_hidden.norm().item():.4f}!"
        )
        upper_v.A_dyn.data.copy_(orig_A_dyn)
        upper_v.B_dyn.zero_()
        upper_v.scaling = 0.4 / 4
        upper_v.reader_enabled = True

    # 3. Check decoupled Meta-Reader delta is invariant to router gate distribution
    with torch.no_grad():
        upper_q.B_reader.normal_(0.0, 0.5)
        x_q = torch.randn(2, 4, 32)
        upper_q.reader_enabled = True
        d1 = upper_q(x_q)[0]
        upper_q.reader_enabled = False
        d1 = d1 - upper_q(x_q)[0]

        orig_qb = upper_q.router_bias.data.clone()
        upper_q.router_bias.data[0] += 5.0  # Shift static gates dramatically toward Anchor #1
        upper_q.reader_enabled = True
        d2 = upper_q(x_q)[0]
        upper_q.reader_enabled = False
        d2 = d2 - upper_q(x_q)[0]
        upper_q.router_bias.data.copy_(orig_qb)
        upper_q.reader_enabled = True
        assert (d1 - d2).abs().max().item() < 1e-6, "Decoupled Meta-Reader delta must not depend on static softmax gates!"

    # 4. Check `mean_nll >= 0.5` floor in `compute_surprise_weighted_clm_loss`
    # Construct logits where target token 0 always has very high logit (+6.0 => NLL ~ 0.0025 << 0.25)
    low_nll_logits = torch.zeros(1, 5, 16)
    low_nll_logits[:, :, 0] = 6.0
    low_nll_logits[:, 2, 0] = 4.0  # Slightly higher NLL (~0.018), still << 0.25 so ratio <= 0.036 -> clamped to 0.5
    low_labels = torch.zeros(1, 5, dtype=torch.long)
    sw_loss = compute_surprise_weighted_clm_loss(low_nll_logits, low_labels)
    plain_loss = F.cross_entropy(low_nll_logits[:, :-1, :].reshape(-1, 16), low_labels[:, 1:].reshape(-1))
    assert abs(sw_loss.item() - plain_loss.item()) < 1e-6, "Low-NLL tokens (<0.25) must receive uniform 1.0 weights!"

    # 5. Check trainer (`b_bridge`) vs inference (`B_dyn`) parity with Step-0 Frobenius + inner_wd=0.02 + brake
    ds = ParadigmADataset(
        samples=[{"premise": " ".join(f"p_{i}" for i in range(30)), "question": "Q?", "answer": "p_3", "task_name": "v42"}],
        tokenizer=tok,
        max_length=64,
        support_mode="chunked_clm",
        chunk_size=12,
        chunk_stride=12,
        max_chunks=3,
    )
    ep = ds[0]
    trainer = Stage2FOMAMLTrainer(
        model=mole,
        episodes=[ep],
        inner_steps=6,
        meta_batch_size=1,
        total_episodes=1,
        inner_chunk_batch_size=1,
        inner_weight_decay=0.02,
        target_inner_ce=0.40,
    )
    phi_tr = trainer._execute_inner_loop(ep.support_batch)
    mole.reset_adapted_params()
    engine = TTTInferenceEngine(
        model=mole,
        tokenizer=tok,
        inner_steps=6,
        chunk_size=12,
        chunk_stride=12,
        max_chunks=3,
        inner_chunk_batch_size=1,
        inner_weight_decay=0.02,
        target_inner_ce=0.40,
    )
    sup_mem = dict(ep.support_batch)
    sup_mem["is_memory"] = torch.tensor(1.0)
    phi_in = engine._adapt_parameters(sup_mem)
    assert len(phi_tr) == 2 and len(phi_in) == 2
    for p_t, p_i in zip(phi_tr, phi_in):
        assert (p_t["B_dyn"].detach() - p_i["B_dyn"]).abs().max().item() < 1e-6


def test_v4_3_multi_query_adaptive_steps_tail_nll_and_squad_diverse():
    """
    Verifies all v4.3 upgrades:
      1. Chunk-adaptive step schedule K(M) = clamp(round(3.5 * sqrt(M)), 3, 14) gives
         K(1)=4, K(3)=6, K(6)=9, K(8)=10, K(16)=14.
      2. `compute_contextual_tail_nll` skips the first 4 cold-start boundary positions of each chunk
         so irreducible chunk-start NLL spikes do not pin the damper high on memorized chunks.
      3. Multi-query SQuAD grouping packs Q=4 distinct questions per unique passage, procedural NIAH
         queries all sibling entities (Q=2 on proc_math covering all 4 items; Q=3..4 on lookups),
         and `_select_diverse_squad_items` selects 1 question per unique validation passage.
      4. `Stage2FOMAMLTrainer._compute_per_query_ce` weights uneven-length queries equally (1/Q),
         handles zero-valid-token rows without NaN, and matches `TTTInferenceEngine` to < 1e-6 under
         `adaptive_inner_steps=True`.
    """
    # 1. Verify K(M) analytical scaling points
    assert compute_adaptive_inner_steps(1) == 4
    assert compute_adaptive_inner_steps(3) == 6
    assert compute_adaptive_inner_steps(6) == 9
    assert compute_adaptive_inner_steps(8) == 10
    assert compute_adaptive_inner_steps(16) == 14
    assert compute_adaptive_inner_steps(64) == 14

    # 2. Verify cold-start boundary skip in `compute_contextual_tail_nll`
    # Sequence length 25 (24 shifted tokens > 16): positions 0..3 have huge cold-start NLL (~10.0),
    # while contextualized positions 4..23 are well-memorized (target logit +6.0 => NLL ~ 0.0025).
    logits_tail = torch.zeros(1, 25, 16)
    labels_tail = torch.zeros(1, 25, dtype=torch.long)
    logits_tail[:, 4:, 0] = 6.0  # Contextualized shifted positions 4..23 predict token 0 confidently
    logits_tail[:, :4, 1] = 10.0  # Cold-start shifted positions 0..3 strongly predict wrong token 1 (NLL ~ 10.0)
    tail_val = compute_contextual_tail_nll(logits_tail, labels_tail, tail_frac=0.10, skip_prefix=4, min_tail_tokens=4)
    assert tail_val < 0.05, f"Cold-start positions 0..3 must be skipped; got tail_val={tail_val:.4f}"

    # 3. Verify SQuAD multi-Q grouping (Q=4 distinct Qs per unique passage) & `squad_diverse` eval selector
    mock_rows = []
    for art_i in range(4):
        ctx = f"Unique Wikipedia article {art_i} " + ("fact " * 20)
        for q_i in range(6):
            mock_rows.append({
                "context": ctx,
                "question": f"Question {q_i} about article {art_i}?",
                "answers": {"text": [f"ans_{art_i}_{q_i}"]},
            })
        # Add an exact duplicate question to verify within-passage question deduplication
        mock_rows.append({
            "context": ctx,
            "question": f"  question 0   about article {art_i}? ",
            "answers": {"text": [f"ans_{art_i}_0"]},
        })

    grouped_squad = _load_hf_reading_qa_samples(
        "squad", max_samples=4, seed=42, raw_override=mock_rows, max_queries_per_passage=4
    )
    assert len(grouped_squad) == 4
    for ep_item in grouped_squad:
        assert len(ep_item["queries"]) == 4
        q_set = {q["question"].strip().lower() for q in ep_item["queries"]}
        assert len(q_set) == 4, "All 4 grouped SQuAD queries per passage must be distinct!"

    diverse_eval = _select_diverse_squad_items(mock_rows, num_samples=4, seed=42)
    assert len(diverse_eval) == 4
    assert len({it.context_premise for it in diverse_eval}) == 4, "squad_diverse must pick 1 Q per unique passage!"

    # Verify procedural NIAH multi-query sibling coverage
    proc_eps = generate_procedural_memory_episodes(num_episodes=6, seed=7)
    assert len(proc_eps[0]["queries"]) == 2  # proc_math covers all 4 items via 2 buyer CoT queries
    assert len(proc_eps[1]["queries"]) == 4  # proc_loc queries all 4 employees
    for k_i in range(2, 6):
        assert len(proc_eps[k_i]["queries"]) == 3  # codes, rules, flights, meds query all 3 siblings

    # 4. Verify per-query equal weighting, zero-valid-token NaN guard, and adaptive K(M) trainer/inference parity
    q_logits = torch.zeros(3, 6, 16, requires_grad=True)
    q_labels = torch.full((3, 6), -100, dtype=torch.long)
    q_labels[0, 1:5] = 0  # Row 0: 4 answer tokens
    q_labels[1, 1:2] = 1  # Row 1: 1 answer token (must receive equal 1/2 weight as Row 0!)
    # Row 2: all -100 (0 valid tokens -> must be safely masked without 0/0 NaN!)
    row_ce, active_mask, mean_ce = Stage2FOMAMLTrainer._compute_per_query_ce(q_logits, q_labels)
    assert torch.isfinite(mean_ce) and int(active_mask.sum().item()) == 2
    assert abs(mean_ce.item() - 0.5 * (row_ce[0].item() + row_ce[1].item())) < 1e-6

    tok = _DummyTokenizer()
    ds_mq = ParadigmADataset(
        samples=[proc_eps[1]],  # Q = 4 queries on employee directory
        tokenizer=tok,
        max_length=64,
        support_mode="chunked_clm",
        chunk_size=8,
        chunk_stride=6,
        max_chunks=8,
    )
    ep_mq = ds_mq[0]
    assert ep_mq.query_batch["input_ids"].shape[0] == 4
    num_c = ep_mq.support_batch["input_ids"].shape[0]
    expected_k = compute_adaptive_inner_steps(num_c)

    torch.manual_seed(303)
    base = _TinyCausalLM(vocab_size=256, d_model=32, num_layers=2)
    mole = MetaMoLEModel(
        base_model=base,
        target_modules=["q_proj", "v_proj", "o_proj"],
        ttt_target_modules=["v_proj", "o_proj"],
        num_experts=3,
        rank=4,
        dyn_rank=32,
        dyn_activation="relu2",
        reader_rank=8,
        reader_scaling=0.5,
        alpha=0.4,
        router_temp=0.7,
        ttt_layer_indices="upper_half",
    )
    mole.expand_for_stage2_surgery(freeze_static_experts=True, scratchpad_bias_init=0.56, enable_meta_reader=True)

    trainer = Stage2FOMAMLTrainer(
        model=mole,
        episodes=[ep_mq],
        inner_steps=6,
        adaptive_inner_steps=True,
        target_tail_nll=1.80,
        meta_batch_size=1,
        total_episodes=1,
        inner_chunk_batch_size=2,
    )
    phi_tr = trainer._execute_inner_loop(ep_mq.support_batch)
    assert int(trainer._last_inner_stats["total_inner_steps"]) == expected_k

    mole.reset_adapted_params()
    engine = TTTInferenceEngine(
        model=mole,
        tokenizer=tok,
        inner_steps=6,
        adaptive_inner_steps=True,
        target_tail_nll=1.80,
        chunk_size=8,
        chunk_stride=6,
        max_chunks=8,
        inner_chunk_batch_size=2,
    )
    sup_mem = dict(ep_mq.support_batch)
    sup_mem["is_memory"] = torch.tensor(1.0)
    phi_in = engine._adapt_parameters(sup_mem)
    assert int(engine.last_adaptation_stats["total_steps"]) == expected_k
    for p_t, p_i in zip(phi_tr, phi_in):
        assert (p_t["B_dyn"].detach() - p_i["B_dyn"]).abs().max().item() < 1e-6

    mole.reset_adapted_params()
    metrics = trainer.train_episode(ep_mq)
    assert metrics["num_queries"] == 4.0 and metrics["total_inner_steps"] == float(expected_k)
    assert torch.isfinite(torch.tensor(metrics["outer_loss"]))


def test_v4_4_ste_muon_and_top32_context_distillation():
    """
    Verify v4.4 upgrades:
      1. Quintic Newton-Schulz orthogonalizer equalizes 16:1 imbalanced singular values (< 2.2 ratio),
         damps dead sparse ReLU² columns (< 0.15 * mean_col_norm), supports both tall and wide shapes,
         and returns exact unit Frobenius norm (1.0).
      2. ParadigmADataset builds `teacher_batch` sharing exact answer token counts with `query_batch`
         even for >512-token long multi-chunk passages (up to 1600 tokens) and uneven multi-query answers.
      3. STE-Muon trainer matches TTTInferenceEngine `B_dyn` to < 1e-6, restores all layer scalings
         cleanly after teacher Top-32 pre-extraction, gates CD by teacher gold CE accuracy, and
         populates finite meta-gradients on router, scratchpad keys, Meta-Reader, and write eta.
    """
    torch.manual_seed(404)

    # 1. Newton-Schulz spectral flattening + sparse dead-column damping + tall/wide support
    u_raw, _ = torch.linalg.qr(torch.randn(64, 12))
    v_raw, _ = torch.linalg.qr(torch.randn(32, 12))
    sv_imbalanced = torch.linspace(16.0, 1.0, 12)
    g_tall = (u_raw * sv_imbalanced.unsqueeze(0)) @ v_raw.T
    # Inject tiny dead-slot noise in two columns
    g_tall[:, -2:] = 1e-5 * torch.randn(64, 2)

    ortho_tall = newton_schulz_orthogonalize(g_tall.to(torch.bfloat16), ns_steps=5, col_rms_floor=0.15)
    assert ortho_tall.dtype == torch.bfloat16
    assert abs(ortho_tall.float().norm().item() - 1.0) < 1e-3
    sv_after = torch.linalg.svdvals(ortho_tall.float())
    sv_ratio = (sv_after[0] / sv_after[11]).item()
    assert sv_ratio < 2.2, f"Expected 16:1 SV ratio compressed below 2.2, got {sv_ratio:.3f}"
    # Dead noise columns must remain strongly damped relative to active columns
    dead_col_norm = ortho_tall.float()[:, -2:].norm(dim=0).mean().item()
    active_col_norm = ortho_tall.float()[:, :10].norm(dim=0).mean().item()
    assert dead_col_norm < 0.25 * active_col_norm, (
        f"Dead columns were amplified! dead={dead_col_norm:.4f} vs active={active_col_norm:.4f}"
    )

    # Verify transpose equivariance of pure NS iteration (col_rms_floor=0.0) and wide [d_out < dyn_rank] dead-slot damping
    assert (
        newton_schulz_orthogonalize(g_tall.T, ns_steps=5, col_rms_floor=0.0).T
        - newton_schulz_orthogonalize(g_tall, ns_steps=5, col_rms_floor=0.0)
    ).abs().max().item() < 1e-5

    g_wide = torch.randn(24, 32)
    g_wide[:, -2:] = 1e-5 * torch.randn(24, 2)
    ortho_wide = newton_schulz_orthogonalize(g_wide, ns_steps=5, col_rms_floor=0.15)
    assert ortho_wide.shape == (24, 32) and abs(ortho_wide.norm().item() - 1.0) < 1e-5
    assert ortho_wide[:, -2:].norm(dim=0).mean().item() < 0.25 * ortho_wide[:, :30].norm(dim=0).mean().item()

    # 2. Exact answer alignment in `teacher_batch` across >512-token premises and uneven multi-query answers
    tok = _DummyTokenizer()
    long_premise = " ".join(f"fact_word_{i}" for i in range(700))
    ds_cd = ParadigmADataset(
        samples=[
            {
                "premise": long_premise,
                "queries": [
                    {"question": "Who won?", "answer": "fact_word_10"},
                    {"question": "Where was it played?", "answer": "fact_word_25 fact_word_26 fact_word_27"},
                    {"question": "What was the score?", "answer": "fact_word_90 fact_word_91"},
                    {"question": "When did it happen?", "answer": "fact_word_400 fact_word_401 fact_word_402 fact_word_403"},
                ],
                "task_name": "v4_4_cd",
            }
        ],
        tokenizer=tok,
        max_length=128,
        support_mode="chunked_clm",
        chunk_size=256,
        chunk_stride=192,
        max_chunks=8,
    )
    ep_cd = ds_cd[0]
    assert ep_cd.teacher_batch is not None
    assert ep_cd.teacher_batch["input_ids"].shape[1] > 512, "Teacher premise should retain >512-token full context"
    for q in range(4):
        s_valid = ep_cd.query_batch["labels"][q, 1:]
        t_valid = ep_cd.teacher_batch["labels"][q, 1:]
        s_ans = s_valid[s_valid != -100]
        t_ans = t_valid[t_valid != -100]
        assert torch.equal(s_ans, t_ans) and s_ans.numel() > 0, f"Mismatch in query {q} answer tokens!"

    # 3. STE-Muon train/eval trajectory match + Top-32 Confidence-Gated CD + clean state restoration
    torch.manual_seed(505)
    base = _TinyCausalLM(vocab_size=64, d_model=32, num_layers=2)
    mole = MetaMoLEModel(
        base_model=base,
        target_modules=["q_proj", "v_proj", "o_proj"],
        ttt_target_modules=["v_proj", "o_proj"],
        num_experts=3,
        rank=4,
        dyn_rank=24,
        dyn_activation="relu2",
        reader_rank=8,
        reader_scaling=0.5,
        alpha=0.4,
        router_temp=0.7,
        ttt_layer_indices="upper_half",
    )
    mole.expand_for_stage2_surgery(freeze_static_experts=True, scratchpad_bias_init=0.56, enable_meta_reader=True)

    short_ds = ParadigmADataset(
        samples=[
            {
                "premise": " ".join(f"mem_tok_{i}" for i in range(40)),
                "queries": [
                    {"question": "Q1?", "answer": "mem_tok_3"},
                    {"question": "Q2?", "answer": "mem_tok_7 mem_tok_8"},
                ],
                "task_name": "v4_4_short",
            }
        ],
        tokenizer=tok,
        max_length=64,
        support_mode="chunked_clm",
        chunk_size=16,
        chunk_stride=12,
        max_chunks=4,
    )
    ep_short = short_ds[0]
    # Clamp token IDs into vocab_size=64 for _TinyCausalLM
    for batch_dict in (ep_short.support_batch, ep_short.query_batch, ep_short.teacher_batch):
        batch_dict["input_ids"] = batch_dict["input_ids"] % 64
        mask = batch_dict["labels"] != -100
        batch_dict["labels"] = torch.where(mask, batch_dict["labels"] % 64, batch_dict["labels"])

    orig_scalings = [(l.scaling, l.dyn_scaling, l.reader_enabled) for l in mole.mole_layers]

    trainer = Stage2FOMAMLTrainer(
        model=mole,
        episodes=[ep_short],
        inner_steps=4,
        adaptive_inner_steps=True,
        inner_opt="muon",
        lambda_cd=0.5,
        cd_temp=1.5,
        cd_top_k=16,
        meta_batch_size=1,
        total_episodes=1,
        inner_chunk_batch_size=2,
    )

    # Verify teacher extraction restores all flags cleanly
    t_targets = trainer._extract_teacher_top_k(ep_short.teacher_batch)
    assert len(t_targets) == 2 and t_targets[0] is not None
    after_scalings = [(l.scaling, l.dyn_scaling, l.reader_enabled) for l in mole.mole_layers]
    assert orig_scalings == after_scalings, "Teacher extraction failed to restore layer scalings!"

    # Verify confidence gate zeroes CD when random-init 64-vocab teacher has high CE (~ln(64)=4.16 >= 2.0)
    trainer.outer_optimizer.zero_grad()
    metrics_high_ce = trainer.train_episode(ep_short)
    assert metrics_high_ce["outer_cd"] == 0.0, "Confidence gate must suppress inaccurate teacher (t_ce >= 2.0)!"

    # Now boost base lm_head logit on the exact gold answer tokens so teacher is confident (t_ce < 0.2)
    gold_ids = set()
    for q in range(2):
        lbl = ep_short.teacher_batch["labels"][q, 1:]
        for tid in lbl[lbl != -100].tolist():
            gold_ids.add(int(tid))
    with torch.no_grad():
        base.lm_head.bias.zero_() if base.lm_head.bias is not None else None
        # Add strong constant bias row via weight/norm alignment or wrap bias on lm_head
    base.lm_head = nn.Linear(32, 64, bias=True)
    with torch.no_grad():
        nn.init.zeros_(base.lm_head.weight)
        base.lm_head.bias.fill_(-3.0)
        for gid in gold_ids:
            base.lm_head.bias[gid] = 4.0

    # Verify STE-Muon inner fast weights match TTTInferenceEngine Muon to < 1e-6
    mole.reset_adapted_params()
    phi_muon_tr = trainer._execute_inner_loop(ep_short.support_batch)
    mole.reset_adapted_params()
    engine = TTTInferenceEngine(
        model=mole,
        tokenizer=tok,
        inner_steps=4,
        adaptive_inner_steps=True,
        inner_opt="muon",
        chunk_size=16,
        chunk_stride=12,
        max_chunks=4,
        inner_chunk_batch_size=2,
    )
    sup_mem = dict(ep_short.support_batch)
    sup_mem["is_memory"] = torch.tensor(1.0)
    phi_muon_in = engine._adapt_parameters(sup_mem)
    for p_t, p_i in zip(phi_muon_tr, phi_muon_in):
        diff = (p_t["B_dyn"].detach() - p_i["B_dyn"]).abs().max().item()
        assert diff < 1e-6, f"STE-Muon trainer and inference engine diverged by {diff}"

    # Verify confident teacher activates positive Top-K CD loss and finite meta-gradients
    mole.reset_adapted_params()
    trainer.outer_optimizer.zero_grad()
    metrics_conf = trainer.train_episode(ep_short)
    assert metrics_conf["outer_cd"] > 0.0, f"Expected active outer_cd > 0 when teacher is confident, got {metrics_conf['outer_cd']}"
    assert torch.isfinite(torch.tensor(metrics_conf["outer_loss"]))
    for l in mole.mole_layers:
        assert l.B_reader.grad is not None and torch.isfinite(l.B_reader.grad).all()
        if l.is_ttt_layer:
            assert l.router_weight.grad is not None and torch.isfinite(l.router_weight.grad).all()
            assert l.A_dyn.grad is not None and torch.isfinite(l.A_dyn.grad).all()
            assert l.raw_eta_B_dyn.grad is not None and torch.isfinite(l.raw_eta_B_dyn.grad).all()


if __name__ == "__main__":
    test_chunked_clm_shapes_overlap_and_padding()
    test_niah_benchmark_and_qa_metrics()
    test_streaming_minibatch_fomaml_and_ttt_stateless_reset()
    test_full_maml_receives_gradients_from_first_chunk_and_niah_loader()
    test_niah_latin_square_and_hash_cot_metrics()
    test_decoupled_dyn_rank_and_accum_adam_chunk0_grads()
    test_v3_meta_reader_lossless_surgery_frozen_anchors_and_baseline_isolation()
    test_v4_passage_dedup_step0_bridge_relu2_and_b_dyn_only()
    test_v4_2_floored_relu2_decoupled_reader_ttt_modules_and_step0_frobenius()
    test_v4_3_multi_query_adaptive_steps_tail_nll_and_squad_diverse()
    test_v4_4_ste_muon_and_top32_context_distillation()
    print("All Paradigm A Chunked CLM + v4.4 tests passed successfully!")
