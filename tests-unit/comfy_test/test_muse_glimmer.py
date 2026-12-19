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


def test_cuda_graph_env_modes(monkeypatch):
    monkeypatch.delenv("COMFY_MUSE_CUDA_GRAPH", raising=False)
    assert muse._cuda_graph_enabled() is True
    for enabled_val in ("auto", "AUTO", "1", "true", "yes", "on"):
        monkeypatch.setenv("COMFY_MUSE_CUDA_GRAPH", enabled_val)
        assert muse._cuda_graph_enabled() is True
    for disabled_val in ("0", "false", "FALSE", "no", "off"):
        monkeypatch.setenv("COMFY_MUSE_CUDA_GRAPH", disabled_val)
        assert muse._cuda_graph_enabled() is False


def test_weight_ptr_and_residency_invalidation_frees_decode_state():
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        m_ref, cfg = _mini_model(torch.float32, sliding_window=8, seed=314)
        m_dyn, _ = _mini_model(torch.float32, sliding_window=8, seed=314)
        m_dyn.model._force_static_decode = True

        # require_cuda=True rejects CPU tensors; require_cuda=False builds a deterministic CPU signature.
        assert m_dyn.model._resident_weight_signature(torch.device("cpu"), require_cuda=True) is None
        sig_initial = m_dyn.model._resident_weight_signature(torch.device("cpu"), require_cuda=False)
        assert sig_initial is not None

        ids = torch.arange(6)[None] % cfg.vocab_size
        c_ref = m_ref.init_kv_cache(1, 32, "cpu", torch.float32)
        c_dyn = m_dyn.init_kv_cache(1, 32, "cpu", torch.float32)

        with torch.no_grad():
            hr, _, c_ref = m_ref(ids, past_key_values=c_ref)
            hd, _, c_dyn = m_dyn(ids, past_key_values=c_dyn)

            # Decode steps 0 & 1 build and reuse the same _decode_state.
            tok0 = torch.tensor([[11]])
            hr, _, c_ref = m_ref(tok0, past_key_values=c_ref)
            hd, _, c_dyn = m_dyn(tok0, past_key_values=c_dyn)
            state1 = m_dyn.model._decode_state
            assert state1 is not None
            assert state1.weight_sig == sig_initial
            assert (m_ref.logits(hr) - m_dyn.logits(hd)).abs().max().item() < 1e-5

            tok1 = torch.tensor([[12]])
            hr, _, c_ref = m_ref(tok1, past_key_values=c_ref)
            hd, _, c_dyn = m_dyn(tok1, past_key_values=c_dyn)
            assert m_dyn.model._decode_state is state1

            # 1) Simulate Aimdo/DynamicVRAM VBAR stub on a layer -> residency check fails, _decode_state freed, eager fallback exact.
            m_dyn.model.layers[1].self_attn.q_proj._v = ("fake_vbar", 0, 1024)
            assert m_dyn.model._resident_weight_signature(torch.device("cpu"), require_cuda=False) is None
            tok2 = torch.tensor([[13]])
            hr, _, c_ref = m_ref(tok2, past_key_values=c_ref)
            hd, _, c_dyn = m_dyn(tok2, past_key_values=c_dyn)
            assert m_dyn.model._decode_state is None
            assert state1.x_buf is None and state1.slot_ranges == {}
            assert (m_ref.logits(hr) - m_dyn.logits(hd)).abs().max().item() < 1e-5

            # Removing _v restores residency -> next decode step automatically recaptures a fresh _decode_state.
            del m_dyn.model.layers[1].self_attn.q_proj._v
            tok3 = torch.tensor([[14]])
            hr, _, c_ref = m_ref(tok3, past_key_values=c_ref)
            hd, _, c_dyn = m_dyn(tok3, past_key_values=c_dyn)
            state2 = m_dyn.model._decode_state
            assert state2 is not None and state2 is not state1
            assert (m_ref.logits(hr) - m_dyn.logits(hd)).abs().max().item() < 1e-5

            # 2) Moving a weight to a new buffer (data_ptr change) invalidates state2 and captures state3.
            old_w = m_dyn.model.layers[0].mlp.down_proj.weight.data
            new_w = old_w.clone()
            assert new_w.data_ptr() != old_w.data_ptr()
            m_dyn.model.layers[0].mlp.down_proj.weight = torch.nn.Parameter(new_w, requires_grad=False)
            tok4 = torch.tensor([[15]])
            hr, _, c_ref = m_ref(tok4, past_key_values=c_ref)
            hd, _, c_dyn = m_dyn(tok4, past_key_values=c_dyn)
            state3 = m_dyn.model._decode_state
            assert state3 is not None and state3 is not state2
            assert state2.x_buf is None
            assert (m_ref.logits(hr) - m_dyn.logits(hd)).abs().max().item() < 1e-5

            # 3) Non-resident embed_tokens / lm_head or lowvram patch hooks invalidate residency signature.
            m_dyn.model.lm_head.weight_lowvram_function = lambda w: w
            assert m_dyn.model._resident_weight_signature(torch.device("cpu"), require_cuda=False) is None
            m_dyn.model.lm_head.weight_lowvram_function = None
            m_dyn.model.embed_tokens.comfy_patched_weights = False
            assert m_dyn.model._resident_weight_signature(torch.device("cpu"), require_cuda=False) is None
            m_dyn.model.embed_tokens.comfy_patched_weights = True
            assert m_dyn.model._resident_weight_signature(torch.device("cpu"), require_cuda=False) is not None

            # 4) In-place weight mutation changes signature via tensor _version.
            sig_before_mut = m_dyn.model._resident_weight_signature(torch.device("cpu"), require_cuda=False)
            m_dyn.model.norm.weight.add_(0.0)
            sig_after_mut = m_dyn.model._resident_weight_signature(torch.device("cpu"), require_cuda=False)
            assert sig_after_mut != sig_before_mut

            # 5) _apply / invalidate_cuda_graphs releases _decode_state cleanly.
            assert m_dyn.invalidate_cuda_graphs() == 1
            assert m_dyn.model._decode_state is None
            assert state3.x_buf is None
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


def test_muse_norm_weight_cache_device_move_and_inference_guard():
    norm = muse.MuseNorm(64, 1e-5, centered=True, device="cpu", dtype=torch.bfloat16)
    with torch.no_grad():
        norm.weight.uniform_(-0.15, 0.15)

    x = torch.randn(1, 3, 64, dtype=torch.bfloat16)
    with torch.no_grad():
        y1 = norm(x)
        assert norm._w_cache is not None
        old_cache_ptr = norm._w_cache[3].data_ptr()
        assert norm._w_cache[1] == torch.device("cpu")

        # Replacing weight with a cloned tensor at a new data_ptr invalidates cache.
        new_weight = (norm.weight.detach() + 0.3).clone()
        assert new_weight.data_ptr() != norm.weight.data_ptr()
        norm.weight = torch.nn.Parameter(new_weight, requires_grad=False)
        y2 = norm(x)
        assert norm._w_cache is not None
        assert norm._w_cache[3].data_ptr() != old_cache_ptr
        expected2 = F.rms_norm(x.float(), (64,), norm.weight.float() + 1.0, 1e-5).to(torch.bfloat16)
        assert torch.equal(y2, expected2)

        # Calling .to(...) (_apply) clears _w_cache.
        norm.to(dtype=torch.bfloat16)
        assert norm._w_cache is None

        # Populate cache, then simulate a mismatched cached device entry -> must recompute, never return stale device.
        y3 = norm(x)
        assert norm._w_cache is not None
        fake_stale = (norm.weight.data_ptr(), torch.device("meta"), int(norm.weight._version),
                      torch.zeros(64, dtype=torch.float32), norm.weight.dtype, norm.weight)
        norm._w_cache = fake_stale
        y4 = norm(x)
        assert torch.equal(y4, y3)
        assert norm._w_cache[1] == torch.device("cpu")

        # Inference-mode weight must never reuse a stale _w_cache and clears it.
        with torch.inference_mode():
            inf_w = torch.full((64,), 0.5, dtype=torch.bfloat16)
        norm.weight = torch.nn.Parameter(inf_w, requires_grad=False)
        y5 = norm(x)
        assert norm._w_cache is None
        expected5 = F.rms_norm(x.float(), (64,), torch.full((64,), 1.5, dtype=torch.float32), 1e-5).to(torch.bfloat16)
        assert torch.equal(y5, expected5)


def test_evict_vram_caches_and_patcher_detach_hooks():
    model, cfg = _mini_model(torch.bfloat16, sliding_window=8, seed=77)
    model.model._force_static_decode = True

    # Verify DynamicVRAM unit ordering: lm_head first, embed_tokens last.
    hot_units, last_units = model.get_dynamic_vram__units()
    assert hot_units[0] is model.model.lm_head
    assert hot_units[1:] == list(model.model.layers)
    assert last_units == [model.model.embed_tokens]

    with torch.no_grad():
        ids = torch.arange(10)[None] % cfg.vocab_size
        cache = model.init_kv_cache(1, 24, "cpu", torch.bfloat16)
        h, _, cache = model(ids[:, :6], past_key_values=cache)
        model.prefix_cache.save(tuple(ids[0, :6].tolist()), cache, is_root=True)
        h, _, cache = model(ids[:, 6:7], past_key_values=cache)
        model.prefix_cache.save(tuple(ids[0, :7].tolist()), cache)

        assert model.model._decode_state is not None
        assert model.prefix_cache.stats()["slots_used"] == 1
        assert model.prefix_cache.stats()["root_slots_used"] == 1
        assert any(m._w_cache is not None for m in model.modules() if isinstance(m, muse.MuseNorm) and m.centered)

        # Simulate a GPU-tagged snapshot alongside CPU snapshots to verify keep_cpu vs full eviction.
        gpu_snap = model.prefix_cache._entries[tuple(ids[0, :7].tolist())]
        gpu_snap.device_type = "cuda"
        assert model.prefix_cache.stats()["gpu_slots_used"] == 1
        assert model.prefix_cache.stats()["gpu_bytes"] > 0

        evicted = model.evict_vram_caches()
        assert evicted >= 3  # _decode_state + 1 session slot + 1 root slot
        assert model.model._decode_state is None
        stats = model.prefix_cache.stats()
        assert stats["slots_used"] == 0
        assert stats["root_slots_used"] == 0
        assert stats["gpu_slots_used"] == 0
        assert stats["gpu_bytes"] == 0
        assert all(m._w_cache is None for m in model.modules() if isinstance(m, muse.MuseNorm))
        assert len(model.model._rope_inv_freq_cache) == 0

    # End-to-end CLIP ModelPatcher detach/cleanup automatically calls evict_vram_caches().
    with torch.no_grad():
        sd = {k: v.clone() for k, v in model.state_dict().items()}
        sd["muse_glimmer_config"] = torch.tensor(
            list(json.dumps(dataclasses.asdict(cfg)).encode("utf-8")), dtype=torch.uint8
        )
        tok = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1, "world": 2, "<|eot|>": 3}, unk_token="[UNK]"))
        sd["tokenizer_json"] = torch.tensor(list(tok.to_str().encode("utf-8")), dtype=torch.uint8)
        clip = comfy.sd.load_text_encoder_state_dicts(
            [sd],
            model_options={"load_device": torch.device("cpu"), "offload_device": torch.device("cpu")},
            disable_dynamic=True,
        )
        inner = clip.cond_stage_model.muse_glimmer.transformer
        inner.model._force_static_decode = True
        tokens = clip.tokenize("hello world")
        clip.generate(tokens, do_sample=False, max_length=4)
        assert inner.prefix_cache.stats()["slots_used"] > 0
        assert inner.model._decode_state is not None

        clip.patcher.detach()
        assert inner.prefix_cache.stats()["slots_used"] == 0
        assert inner.model._decode_state is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("prefix_len,suffix_len", [
    (5, 4),   # prefix_len < sliding_window (8)
    (8, 3),   # prefix_len == sliding_window (8)
    (14, 5),  # prefix_len > sliding_window (8) -> wrapped RingKV!
    (14, 1),  # wrapped RingKV + single-token suffix!
])
def test_prefix_cache_exact_parity_short_and_wrapped_ring_kv(dtype, prefix_len, suffix_len):
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            window = 8
            model, cfg = _mini_model(dtype, sliding_window=window, seed=2026)
            decode_steps = 6
            total_prompt = prefix_len + suffix_len
            ids = (torch.arange(total_prompt)[None] * 3 + 1) % cfg.vocab_size
            embeds = model.get_input_embeddings()(ids).to(dtype)
            full_keys = tuple(ids[0].tolist())
            prefix_keys = full_keys[:prefix_len]

            # Uncached full prefill + decode reference.
            cap = total_prompt + decode_steps + 4
            c_ref = model.init_kv_cache(1, cap, "cpu", dtype)
            h_ref, _, c_ref = model(None, embeds=embeds, past_key_values=c_ref)
            ref_last_logits = model.logits(h_ref).float()
            ref_tokens = []
            cur_h = h_ref
            for _ in range(decode_steps):
                nxt = model.logits(cur_h).argmax(-1)
                ref_tokens.append(nxt.item())
                cur_h, _, c_ref = model(nxt, past_key_values=c_ref)

            # Seed prefix cache with the first `prefix_len` tokens.
            c_seed = model.init_kv_cache(1, prefix_len + 4, "cpu", dtype)
            _, _, c_seed = model(None, embeds=embeds[:, :prefix_len], past_key_values=c_seed)
            snap = model.prefix_cache.save(prefix_keys, c_seed)
            assert snap is not None
            assert snap.seq_len == prefix_len

            # Prefill full prompt using MusePrefixCache and verify exact logit + token parity.
            c_hit = model.init_kv_cache(1, cap, "cpu", dtype)
            h_hit, c_hit, cached_len = model.model.prefill_with_prefix_cache(
                embeds, full_keys, c_hit, save_to_prefix_cache=False
            )
            assert cached_len == prefix_len
            assert model.prefix_cache.hits == 1
            hit_last_logits = model.logits(h_hit).float()
            prefill_diff = (hit_last_logits - ref_last_logits).abs().max().item()
            assert prefill_diff < (1e-5 if dtype == torch.float32 else 1e-2)
            assert hit_last_logits.argmax(-1).item() == ref_last_logits.argmax(-1).item()

            # Continue decoding across another RingKV wrap boundary and verify 100% greedy match.
            hit_tokens = []
            cur_h = h_hit
            for step in range(decode_steps):
                nxt = model.logits(cur_h).argmax(-1)
                hit_tokens.append(nxt.item())
                cur_h, _, c_hit = model(nxt, past_key_values=c_hit)
            assert hit_tokens == ref_tokens
            assert all(kv.index == total_prompt + decode_steps for kv in c_hit)

            # End-to-end generate() with prefix cache must produce 100% identical tokens vs uncached generate().
            gen_uncached = model.generate(
                embeds, do_sample=False, max_length=decode_steps, execution_dtype=dtype, use_prefix_cache=False
            )
            gen_cached = model.generate(
                embeds, do_sample=False, max_length=decode_steps, execution_dtype=dtype,
                use_prefix_cache=True, prefix_keys=full_keys, save_to_prefix_cache=True,
            )
            assert gen_cached == gen_uncached == ref_tokens
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


def test_prefix_cache_root_sharing_lru_eviction_and_cpu_spill(monkeypatch):
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            # Verify env var configuration (0 disables prefix cache).
            monkeypatch.setenv("COMFY_MUSE_PREFIX_CACHE_SLOTS", "0")
            disabled_cache = muse.MusePrefixCache()
            assert disabled_cache.max_slots == 0
            assert disabled_cache.lookup((1, 2, 3, 4)) is None

            monkeypatch.setenv("COMFY_MUSE_PREFIX_CACHE_SLOTS", "2")
            monkeypatch.setenv("COMFY_MUSE_PREFIX_CACHE_CPU_SLOTS", "2")
            model, cfg = _mini_model(torch.float32, sliding_window=8, seed=555)
            assert model.prefix_cache.max_slots == 2
            assert model.prefix_cache.max_cpu_slots == 2

            # Shared root prefix longer than sliding_window=8 so RingKV wraps inside the root itself.
            root_ids = [((i * 5 + 2) % cfg.vocab_size) for i in range(11)]
            sess_a_ids = root_ids + [10, 20, 30, 40]
            sess_b_ids = root_ids + [50, 60, 70, 80]

            # Session A populates pinned root + session entry.
            emb_a = model.get_input_embeddings()(torch.tensor([sess_a_ids])).float()
            gen_a_ref = model.generate(emb_a, do_sample=False, max_length=5, execution_dtype=torch.float32, use_prefix_cache=False)
            gen_a = model.generate(
                emb_a, do_sample=False, max_length=5, execution_dtype=torch.float32,
                use_prefix_cache=True, prefix_keys=sess_a_ids, root_prefix_len=len(root_ids),
            )
            assert gen_a == gen_a_ref
            assert model.prefix_cache.stats()["root_slots_used"] == 1

            # Flood session LRU pool (max_slots=2) with 3 unrelated sessions -> triggers LRU eviction + CPU spill,
            # while pinned root prefix MUST remain resident in _root_entries!
            for s in range(3):
                other_ids = [(s * 17 + j + 1) % cfg.vocab_size for j in range(9)]
                emb_o = model.get_input_embeddings()(torch.tensor([other_ids])).float()
                c_o = model.init_kv_cache(1, 16, "cpu", torch.float32)
                model.model.prefill_with_prefix_cache(emb_o, other_ids, c_o, save_to_prefix_cache=True)

            stats_after_flood = model.prefix_cache.stats()
            assert stats_after_flood["slots_used"] == 2
            assert stats_after_flood["root_slots_used"] == 1
            assert stats_after_flood["cpu_slots_used"] == 2

            # Session B shares ONLY the pinned root prefix -> hits root pool and matches uncached exact output!
            emb_b = model.get_input_embeddings()(torch.tensor([sess_b_ids])).float()
            gen_b_ref = model.generate(emb_b, do_sample=False, max_length=6, execution_dtype=torch.float32, use_prefix_cache=False)
            prev_root_hits = model.prefix_cache.root_hits
            gen_b = model.generate(
                emb_b, do_sample=False, max_length=6, execution_dtype=torch.float32,
                use_prefix_cache=True, prefix_keys=sess_b_ids, root_prefix_len=len(root_ids),
            )
            assert model.prefix_cache.root_hits == prev_root_hits + 1
            assert gen_b == gen_b_ref

            # Multi-turn continuation of Session B reuses Session B's generated turn history directly.
            turn2_ids = sess_b_ids + gen_b + [3, 4, 5]
            emb_t2 = model.get_input_embeddings()(torch.tensor([turn2_ids])).float()
            gen_t2_ref = model.generate(emb_t2, do_sample=False, max_length=5, execution_dtype=torch.float32, use_prefix_cache=False)
            prev_hits = model.prefix_cache.hits
            gen_t2 = model.generate(
                emb_t2, do_sample=False, max_length=5, execution_dtype=torch.float32,
                use_prefix_cache=True, prefix_keys=turn2_ids,
            )
            assert model.prefix_cache.hits == prev_hits + 1
            assert gen_t2 == gen_t2_ref
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


def test_prefix_cache_wrapped_ring_kv_into_static_decode():
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            window = 8
            m_ref, cfg = _mini_model(torch.float32, sliding_window=window, seed=808)
            m_hit, _ = _mini_model(torch.float32, sliding_window=window, seed=808)
            m_hit.model._force_static_decode = True

            prefix_len = 13  # > sliding_window=8 (wrapped RingKV)
            ids = (torch.arange(prefix_len + 2)[None] * 7 + 3) % cfg.vocab_size
            embeds = m_ref.get_input_embeddings()(ids).float()
            keys = tuple(ids[0].tolist())

            # Uncached reference generation.
            ref_gen = m_ref.generate(embeds, do_sample=False, max_length=8, execution_dtype=torch.float32, use_prefix_cache=False)

            # Seed wrapped prefix snapshot, then generate with static decode active.
            c_seed = m_hit.init_kv_cache(1, prefix_len + 2, "cpu", torch.float32)
            _, _, c_seed = m_hit(None, embeds=embeds[:, :prefix_len], past_key_values=c_seed)
            assert m_hit.prefix_cache.save(keys[:prefix_len], c_seed) is not None

            hit_gen = m_hit.generate(
                embeds, do_sample=False, max_length=8, execution_dtype=torch.float32,
                use_prefix_cache=True, prefix_keys=keys,
            )
            assert hit_gen == ref_gen
            assert m_hit.prefix_cache.hits == 1
            assert m_hit.model._decode_state is not None
            assert m_hit.model._decode_state.used_static
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


def test_duck_typed_memory_free_callback_respects_keep_loaded(monkeypatch):
    callbacks = []
    monkeypatch.setattr(comfy.model_management, "register_memory_free_callback", callbacks.append, raising=False)
    monkeypatch.setattr(
        comfy.model_management,
        "unregister_memory_free_callback",
        lambda cb: callbacks.remove(cb) if cb in callbacks else None,
        raising=False,
    )

    model, cfg = _mini_model(torch.float32, sliding_window=8, seed=909)
    assert len(callbacks) == 1
    cb = callbacks[0]

    class _DummyPatcher:
        pass

    owner = _DummyPatcher()
    import weakref
    model.model._owner_patcher_ref = weakref.ref(owner)

    with torch.inference_mode():
        ids = torch.arange(6)[None] % cfg.vocab_size
        c = model.init_kv_cache(1, 12, "cpu", torch.float32)
        _, _, c = model(ids, past_key_values=c)
        model.prefix_cache.save(tuple(ids[0].tolist()), c)
        assert model.prefix_cache.stats()["slots_used"] == 1

        # When owner patcher is in keep_loaded, callback must NOT evict.
        assert cb(None, 1e12, [owner]) == 0
        assert model.prefix_cache.stats()["slots_used"] == 1

        # When another model requests VRAM (owner not in keep_loaded), callback evicts immediately.
        assert cb(None, 1e12, []) >= 1
        assert model.prefix_cache.stats()["slots_used"] == 0


def test_patcher_detach_unpatch_all_preserves_or_evicts_prefix_cache():
    """Live-silicon regression test: load_models_gpu calls detach(unpatch_all=False)
    on every subsequent turn, which must preserve MusePrefixCache, whereas
    detach(unpatch_all=True) must evict it immediately."""
    from comfy.model_patcher import ModelPatcher
    import comfy.text_encoders.muse_glimmer as mg
    import types

    model, cfg = _mini_model(torch.float32, sliding_window=8, seed=910)
    clip_model = types.SimpleNamespace(transformer=model)

    class _DummyTE:
        def __init__(self, inner):
            self.muse_glimmer = inner

    te = _DummyTE(clip_model)
    patcher = ModelPatcher(model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    mg.muse_glimmer_te().register_patcher_callbacks(te, patcher)

    with torch.inference_mode():
        ids = torch.arange(6)[None] % cfg.vocab_size
        c = model.init_kv_cache(1, 12, "cpu", torch.float32)
        _, _, c = model(ids, past_key_values=c)
        model.prefix_cache.save(tuple(ids[0].tolist()), c)
        assert model.prefix_cache.stats()["slots_used"] == 1

        # Turn-to-turn reload path: unpatch_all=False must keep prefix cache intact.
        patcher.detach(unpatch_all=False)
        assert model.prefix_cache.stats()["slots_used"] == 1

        # Full unload / diffusion swap path: unpatch_all=True must evict immediately.
        patcher.detach(unpatch_all=True)
        assert model.prefix_cache.stats()["slots_used"] == 0
