"""Self-contained unit tests for Muse-Glimmer-1.5-30B native text encoder & generation."""

import dataclasses
import json

import pytest
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, models

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.model_management  # noqa: E402
import comfy.ops  # noqa: E402
import comfy.sd  # noqa: E402
from comfy.text_encoders import gemma4, llama, muse_glimmer as muse  # noqa: E402


def _mini_config(sliding_window=8):
    return muse.MuseGlimmerConfig(
        hidden_size=64,
        intermediate_size=128,
        vocab_size=97,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=sliding_window,
        stop_tokens=[],
    )


def _mini_model(dtype, sliding_window=8, seed=42):
    torch.manual_seed(seed)
    cfg = _mini_config(sliding_window=sliding_window)
    model = muse.MuseGlimmer30B(dataclasses.asdict(cfg), dtype, "cpu", comfy.ops.manual_cast)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "layernorm.weight" in name:
                param.uniform_(-0.15, 0.15)
            elif name.endswith("norm.weight"):
                param.uniform_(0.85, 1.15)
            else:
                param.normal_(0.0, 0.05)
    return model, cfg


def _all_logits(model, hidden):
    cfg = model.model.config
    logits = model.model.lm_head(hidden) * cfg.output_multiplier
    return torch.tanh(logits / cfg.final_logit_softcapping) * cfg.final_logit_softcapping


def test_detect_and_normalize_state_dict():
    stripped = {
        "model.layers.0.self_attn.gate_proj.weight": torch.empty(4, 2),
        "model.layers.0.post_feedforward_layernorm.weight": torch.empty(2),
        "model.norm.weight": torch.empty(2),
        "lm_head.weight": torch.empty(8, 2),
    }
    hf = {
        "model.language_model.layers.0.self_attn.gate_proj.weight": torch.empty(4, 2),
        "model.language_model.layers.0.post_feedforward_layernorm.weight": torch.empty(2),
        "model.language_model.norm.weight": torch.empty(2),
        "lm_head.weight": torch.empty(8, 2),
    }

    assert muse.is_muse_state_dict(stripped)
    assert muse.is_muse_state_dict(hf)
    assert comfy.sd.detect_te_model(stripped) == comfy.sd.TEModel.MUSE_GLIMMER_30B
    assert comfy.sd.detect_te_model(hf) == comfy.sd.TEModel.MUSE_GLIMMER_30B

    norm_stripped = muse.normalize_state_dict(stripped)
    norm_hf = muse.normalize_state_dict(hf)
    expected_keys = {
        "model.layers.0.self_attn.gate_proj.weight",
        "model.layers.0.post_feedforward_layernorm.weight",
        "model.norm.weight",
        "model.lm_head.weight",
    }
    assert set(norm_stripped.keys()) == expected_keys
    assert set(norm_hf.keys()) == expected_keys

    # Partial signatures and other model families must not match Muse-Glimmer.
    partial = {"model.layers.0.self_attn.gate_proj.weight": torch.empty(4, 2)}
    assert not muse.is_muse_state_dict(partial)
    assert comfy.sd.detect_te_model(partial) != comfy.sd.TEModel.MUSE_GLIMMER_30B
    assert comfy.sd.detect_te_model({"model.layers.0.post_feedforward_layernorm.weight": torch.empty(2)}) == comfy.sd.TEModel.GEMMA_2_2B
    assert comfy.sd.detect_te_model({"text_model.encoder.layers.0.mlp.fc1.weight": torch.empty(2)}) == comfy.sd.TEModel.CLIP_L


def test_checkpoint_config_ensures_eot_stop_token():
    def _encode(cfg):
        return {"muse_glimmer_config": torch.tensor(list(json.dumps(cfg).encode("utf-8")), dtype=torch.uint8)}

    # Missing config returns None.
    assert muse.checkpoint_config({}) is None

    # Config without <|eot|> (200008) gets 200008 appended.
    sd = _encode({"hidden_size": 64, "stop_tokens": [200001]})
    cfg = muse.checkpoint_config(sd)
    assert "muse_glimmer_config" not in sd
    assert cfg["stop_tokens"] == [200001, 200008]

    # Empty or omitted stop_tokens defaults to [200001, 200008].
    cfg_empty = muse.checkpoint_config(_encode({"hidden_size": 64, "stop_tokens": []}))
    assert cfg_empty["stop_tokens"] == [200001, 200008]
    cfg_missing = muse.checkpoint_config(_encode({"hidden_size": 64}))
    assert cfg_missing["stop_tokens"] == [200001, 200008]

    # Existing 200008 is not duplicated.
    cfg_dup = muse.checkpoint_config(_encode({"hidden_size": 64, "stop_tokens": [200001, 200008]}))
    assert cfg_dup["stop_tokens"] == [200001, 200008]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_prefill_cached_decode_and_ring_kv_wrap(dtype):
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            model, cfg = _mini_model(dtype, sliding_window=8)
            prefill = 6
            decode = 10  # total 16 > sliding_window=8, exercising RingKV wrap-around
            ids = torch.arange(prefill + decode)[None] % cfg.vocab_size

            # Full uncached forward reference on all tokens.
            full_hidden, _ = model(ids)
            full_logits = _all_logits(model, full_hidden)

            cache = model.init_kv_cache(1, prefill + decode + 2, "cpu", dtype)
            # 3:1 sliding:global ratio -> layers 0,1,2 use RingKV, layer 3 uses FixedKV.
            for idx in (0, 1, 2):
                assert isinstance(cache[idx], gemma4.RingKV)
                assert cache[idx].key.shape[2] == cfg.sliding_window
            assert type(cache[3]) is llama.FixedKV
            assert cache[3].key.shape[2] == prefill + decode + 2

            h, _, cache = model(ids[:, :prefill], past_key_values=cache)
            prefill_diff = (_all_logits(model, h).float() - full_logits[:, :prefill].float()).abs().max().item()
            assert prefill_diff < (1e-5 if dtype == torch.float32 else 5e-3)

            for step in range(decode):
                tok = ids[:, prefill + step : prefill + step + 1]
                h, _, cache = model(tok, past_key_values=cache)
                step_logits = model.logits(h).float()
                ref_logits = full_logits[:, prefill + step : prefill + step + 1].float()
                diff = (step_logits - ref_logits).abs().max().item()
                assert diff < (1e-5 if dtype == torch.float32 else 1e-2)
                assert step_logits.argmax(-1).item() == ref_logits.argmax(-1).item()

            assert all(kv.index == prefill + decode for kv in cache)
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_static_kv_decode_exact_parity_vs_eager(dtype):
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            m_eager, cfg = _mini_model(dtype, sliding_window=8, seed=123)
            m_static, _ = _mini_model(dtype, sliding_window=8, seed=123)
            m_static.model._force_static_decode = True

            prefill = 6
            decode = 12  # crosses sliding_window=8 wrap boundary
            ids = torch.arange(prefill)[None] % cfg.vocab_size
            cap = prefill + decode + 4

            ce = m_eager.init_kv_cache(1, cap, "cpu", dtype)
            cs = m_static.init_kv_cache(1, cap, "cpu", dtype)

            he, _, ce = m_eager(ids, past_key_values=ce)
            hs, _, cs = m_static(ids, past_key_values=cs)
            assert torch.equal(he, hs)

            max_diff = 0.0
            eager_tokens, static_tokens = [], []
            for _ in range(decode):
                te = m_eager.logits(he).argmax(-1)
                ts = m_static.logits(hs).argmax(-1)
                eager_tokens.append(te.item())
                static_tokens.append(ts.item())

                he, _, ce = m_eager(te, past_key_values=ce)
                hs, _, cs = m_static(ts, past_key_values=cs)
                diff = (m_eager.logits(he).float() - m_static.logits(hs).float()).abs().max().item()
                max_diff = max(max_diff, diff)

            assert static_tokens == eager_tokens
            assert m_static.model._decode_state is not None
            assert m_static.model._decode_state.used_static
            assert not m_static.model.cuda_graph_active
            assert all(kv.index == prefill + decode for kv in cs)
            if dtype == torch.bfloat16:
                assert max_diff == 0.0
            else:
                assert max_diff < 1e-5

            # Resuming eager multi-token forward after static decode resyncs kv.seqlen cleanly.
            tail = torch.tensor([[1, 2, 3]])
            he, _, ce = m_eager(tail, past_key_values=ce)
            hs, _, cs = m_static(tail, past_key_values=cs)
            tail_diff = (m_eager.logits(he).float() - m_static.logits(hs).float()).abs().max().item()
            assert tail_diff < (1e-5 if dtype == torch.float32 else 1e-2)
            assert all(kv.index == prefill + decode + 3 for kv in cs)
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


def test_muse_norm_centered_weight_cache_invalidation():
    norm = muse.MuseNorm(64, 1e-5, centered=True, device="cpu", dtype=torch.bfloat16)
    with torch.no_grad():
        norm.weight.uniform_(-0.15, 0.15)

    with torch.inference_mode():
        x = torch.randn(1, 3, 64, dtype=torch.bfloat16)
        y1 = norm(x)
        assert norm._w_cache is not None
        cached_ptr = norm._w_cache[3].data_ptr()
        y2 = norm(x)
        assert norm._w_cache[3].data_ptr() == cached_ptr
        assert torch.equal(y1, y2)

        # In-place mutation invalidates cache via tensor _version.
        with torch.inference_mode(False), torch.no_grad():
            norm.weight.add_(0.25)
        y3 = norm(x)
        expected_mut = F.rms_norm(x.float(), (64,), norm.weight.float() + 1.0, 1e-5).to(torch.bfloat16)
        assert torch.equal(y3, expected_mut)

        # _load_from_state_dict explicitly clears _w_cache.
        norm.load_state_dict({"weight": torch.zeros(64, dtype=torch.bfloat16)})
        assert norm._w_cache is None
        y4 = norm(x)
        expected_zero = F.rms_norm(x.float(), (64,), torch.ones(64, dtype=torch.float32), 1e-5).to(torch.bfloat16)
        assert torch.equal(y4, expected_zero)


def test_cuda_graph_env_auto_skips_cleanly_on_cpu(monkeypatch):
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            m_base, cfg = _mini_model(torch.bfloat16, sliding_window=8, seed=7)
            ids = torch.arange(6)[None] % cfg.vocab_size
            gen_base = m_base.generate(
                m_base.get_input_embeddings()(ids),
                do_sample=False,
                max_length=10,
                execution_dtype=torch.bfloat16,
            )

            monkeypatch.setenv("COMFY_MUSE_CUDA_GRAPH", "1")
            m_cpu, _ = _mini_model(torch.bfloat16, sliding_window=8, seed=7)
            gen_cpu = m_cpu.generate(
                m_cpu.get_input_embeddings()(ids),
                do_sample=False,
                max_length=10,
                execution_dtype=torch.bfloat16,
            )
            assert gen_cpu == gen_base
            assert not m_cpu.model.cuda_graph_active
            assert m_cpu.model._decode_state is None
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


def test_load_text_encoder_state_dicts_end_to_end():
    with torch.inference_mode():
        model, cfg = _mini_model(torch.bfloat16, sliding_window=8, seed=99)
        sd = {k: v.clone() for k, v in model.state_dict().items()}
        sd["muse_glimmer_config"] = torch.tensor(
            list(json.dumps(dataclasses.asdict(cfg)).encode("utf-8")), dtype=torch.uint8
        )
        tok = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1, "<|eot|>": 2}, unk_token="[UNK]"))
        sd["tokenizer_json"] = torch.tensor(list(tok.to_str().encode("utf-8")), dtype=torch.uint8)

        clip = comfy.sd.load_text_encoder_state_dicts(
            [sd],
            model_options={"load_device": torch.device("cpu"), "offload_device": torch.device("cpu")},
            disable_dynamic=True,
        )
        assert isinstance(clip.cond_stage_model.muse_glimmer.transformer, muse.MuseGlimmer30B)
        tokens = clip.tokenize("hello")
        assert "muse_glimmer" in tokens
        encoded = clip.encode_from_tokens(tokens)
        assert encoded.shape[-1] == cfg.hidden_size
        assert torch.isfinite(encoded).all()
        generated = clip.generate(tokens, do_sample=False, max_length=4)
        assert len(generated) > 0
        assert all(0 <= token < cfg.vocab_size for token in generated)
