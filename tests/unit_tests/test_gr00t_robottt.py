# Copyright 2026 The RLinf Authors. SPDX-License-Identifier: Apache-2.0
"""CPU contracts for GR00T RoboTTT imports, recurrence and checkpoint resume."""

import copy
import importlib
import io
from collections import Counter
from itertools import islice
from types import SimpleNamespace

import pytest
import torch

MODEL = "rlinf.models.embodiment.gr00t.gr00t_n1d7"
DATA = "rlinf.data.datasets.gr00t"
LEGACY_DATA = "rlinf.data.datasets.gr00t_n1d7"


@pytest.mark.parametrize(
    "canonical_module,canonical_name,legacy_module,legacy_name",
    [
        (MODEL + ".ttt", "TTTMemory", MODEL + ".ttt", "Memory"),
        (
            MODEL + ".ttt_rollout",
            "TTTRolloutState",
            MODEL + ".rollout",
            "NativeTTTRollout",
        ),
        (
            DATA + ".sequence",
            "Gr00tSequenceDataset",
            LEGACY_DATA + ".sequence_dataset",
            "EpisodeDataset",
        ),
        (
            DATA + ".sequence",
            "Gr00tSequenceWindowDataset",
            LEGACY_DATA + ".sequence_window_dataset",
            "SequenceWindowDataset",
        ),
        (
            DATA + ".sequence",
            "Gr00tSequenceCollator",
            LEGACY_DATA + ".sequence_dataset",
            "SequenceCollator",
        ),
        (
            DATA + ".dataloader",
            "Gr00tSftDataset",
            LEGACY_DATA + ".window_dataset",
            "WindowDataset",
        ),
        (
            DATA + ".dataloader",
            "Gr00tSftCollator",
            LEGACY_DATA + ".window_dataset",
            "WindowCollator",
        ),
    ],
)
def test_legacy_imports_keep_runtime_type_identity(
    canonical_module, canonical_name, legacy_module, legacy_name
):
    canonical = getattr(importlib.import_module(canonical_module), canonical_name)
    legacy = getattr(importlib.import_module(legacy_module), legacy_name)
    assert canonical is legacy


@pytest.mark.parametrize(
    "canonical_name,legacy_name",
    [
        ("TTTTransformerBlock", "NativeTTTBlock"),
        ("TTTDiT", "NativeTTTDiT"),
        ("install_ttt", "configure_native_ttt"),
        ("ttt_sequence_forward", "native_ttt_sequence_forward"),
        ("ttt_predict_actions", "native_ttt_predict"),
    ],
)
def test_native_adapter_legacy_aliases_share_implementation(
    canonical_name, legacy_name
):
    pytest.importorskip("gr00t.model.modules.dit")
    canonical = importlib.import_module(MODEL + ".ttt_dit")
    legacy = importlib.import_module(MODEL + ".native_ttt")
    assert getattr(canonical, canonical_name) is getattr(legacy, legacy_name)


def _fast_module(position_mode="flattened"):
    core = importlib.import_module(MODEL + ".ttt")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1947)
        return core.FastWeightTTT(
            core.TTTConfig(
                hidden_size=16,
                num_heads=2,
                mlp_ratio=2,
                tokens_per_anchor=4,
                gate_init=0.08,
                position_mode=position_mode,
            )
        )


def _training_step(module, optimizer, x):
    valid = torch.tensor([[True, True, False], [True, False, True]])
    rng = torch.get_rng_state().clone()
    output, state, update = module(
        x,
        incoming=None,
        position=torch.tensor([0, 3]),
        valid=valid,
        active_tokens=3,
    )
    assert torch.equal(rng, torch.get_rng_state())
    loss = output.square().sum() + sum(value.square().mean() for value in state)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    assert torch.count_nonzero(output[~valid]) == 0
    assert torch.count_nonzero(output[:, :, 3:]) == 0
    assert torch.count_nonzero(x.grad[~valid]) == 0
    assert torch.count_nonzero(x.grad[:, :, 3:]) == 0
    gradients = {
        name: parameter.grad.clone() for name, parameter in module.named_parameters()
    }
    assert all(torch.isfinite(value).all() for value in gradients.values())
    assert any(torch.count_nonzero(value) for value in gradients.values())
    optimizer.step()
    return output.detach(), state.detach(), update.detach(), gradients


def _assert_nested_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        assert actual.dtype == expected.dtype
        assert torch.equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_nested_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for value, reference in zip(actual, expected, strict=True):
            _assert_nested_equal(value, reference)
    else:
        assert actual == expected


def test_fast_weight_backward_and_adam_resume_are_exact():
    module = _fast_module()
    optimizer = torch.optim.Adam(module.parameters(), lr=3e-4)
    generator = torch.Generator().manual_seed(37)
    first = torch.randn(2, 3, 4, 16, generator=generator).requires_grad_()
    _training_step(module, optimizer, first)
    checkpoint = io.BytesIO()
    torch.save(
        {"model": module.state_dict(), "optimizer": optimizer.state_dict()},
        checkpoint,
    )
    checkpoint.seek(0)
    saved = torch.load(checkpoint, weights_only=True)
    restored = _fast_module()
    restored.load_state_dict(saved["model"], strict=True)
    resumed_optimizer = torch.optim.Adam(restored.parameters(), lr=3e-4)
    resumed_optimizer.load_state_dict(saved["optimizer"])
    second = torch.randn(2, 3, 4, 16, generator=generator)
    expected = _training_step(module, optimizer, second.clone().requires_grad_())
    actual = _training_step(
        restored, resumed_optimizer, second.clone().requires_grad_()
    )
    _assert_nested_equal(actual, expected)
    _assert_nested_equal(restored.state_dict(), module.state_dict())
    _assert_nested_equal(resumed_optimizer.state_dict(), optimizer.state_dict())


@pytest.mark.parametrize("position_mode", ["flattened", "shared_temporal", "slot_only"])
@pytest.mark.parametrize("active_tokens", [3, 4])
def test_anchor_chunks_preserve_recurrence_and_selective_reset(
    position_mode, active_tokens
):
    module = _fast_module(position_mode)
    generator = torch.Generator().manual_seed(63)
    x = torch.randn(2, 3, 4, 16, generator=generator)
    valid = torch.tensor([[True, False, True], [False, True, True]])
    reset = torch.tensor([True, False])
    initial = module.initial_state(2)
    incoming = type(initial)(*(value + 0.03 for value in initial))
    position = torch.tensor([0, 7])
    full_output, full_state, _ = module(
        x, incoming, position, valid, reset, active_tokens=active_tokens
    )
    state = incoming
    outputs = []
    for anchor in range(3):
        output, state, _ = module(
            x[:, anchor : anchor + 1],
            state,
            position,
            valid[:, anchor : anchor + 1],
            reset if anchor == 0 else None,
            active_tokens=active_tokens,
        )
        outputs.append(output)
        position = position + valid[:, anchor].long()
    torch.testing.assert_close(
        torch.cat(outputs, dim=1), full_output, rtol=2e-5, atol=2e-7
    )
    for actual, expected in zip(state, full_state, strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-7)
    unchanged_output, unchanged_state, _ = module(
        x, incoming, position, torch.zeros_like(valid), active_tokens=active_tokens
    )
    assert torch.count_nonzero(unchanged_output) == 0
    _assert_nested_equal(unchanged_state, incoming)


def test_memory_reset_reorder_and_detach_preserve_caller_ownership():
    core = importlib.import_module(MODEL + ".ttt")
    module = _fast_module()
    initial = core.TTTMemory(
        (module.initial_state(2),), torch.zeros(2, dtype=torch.long)
    )
    changed = core.TTTMemory(
        (core.FastState(*(value + 0.2 for value in initial.layers[0])),),
        torch.tensor([2, 5]),
    )
    before = copy.deepcopy(changed.detach())
    reset = changed.reset(initial, torch.tensor([True, False]))
    assert isinstance(reset, core.Memory)
    assert reset.position.tolist() == [0, 5]
    for actual, start, prior in zip(
        reset.layers[0], initial.layers[0], changed.layers[0], strict=True
    ):
        assert torch.equal(actual[0], start[0])
        assert torch.equal(actual[1], prior[1])
    reordered = reset.reorder(torch.tensor([1, 0])).detach()
    assert reordered.position.tolist() == [5, 0]
    assert all(value.grad_fn is None for value in reordered.layers[0])
    for actual, expected in zip(reordered.layers[0], reset.layers[0], strict=True):
        assert torch.equal(actual, expected.flip(0))
    _assert_nested_equal(changed, before)


def _sequence_windows():
    sequence = importlib.import_module(DATA + ".sequence")
    source = SimpleNamespace(
        episode_lengths=[10, 14, 17],
        episodes_metadata=[
            {"episode_index": episode, "length": length}
            for episode, length in zip((101, 203, 307), (10, 14, 17), strict=True)
        ],
    )
    return sequence.Gr00tSequenceWindowDataset(
        {
            "seed": 42,
            "data": {
                "sampling_mode": "sequence_windows",
                "stride": 2,
                "max_anchors": 3,
                "action_horizon": 4,
            },
        },
        None,
        source,
    )


def test_sequence_sampler_preserves_epoch_tails_and_resume():
    sampling = importlib.import_module(DATA + ".sequence")
    dataset = _sequence_windows()
    assert len(dataset) == 20
    assert dataset.describe((0, 0))["anchors"] == [0, 2, 4]
    assert dataset.describe((0, 19))["anchors"] == [9, 11, 13]
    assert dataset.describe((0, 19))["terminal_aligned"]
    streams = [iter(sampling.WindowSampler(20, 42, rank, 3)) for rank in range(3)]
    global_stream = [next(stream) for _ in range(14) for stream in streams]
    for epoch in range(2):
        assert Counter(index for e, index in global_stream if e == epoch) == Counter(
            range(20)
        )
    sampler = sampling.WindowSampler(20, 42, 2, 3)
    stream = iter(sampler)
    list(islice(stream, 7))
    sampler_state, cursor = sampler.state_dict(), stream.state_dict()
    expected = list(islice(stream, 17))
    restored_sampler = sampling.WindowSampler(20, 42, 2, 3)
    restored_sampler.load_state_dict(sampler_state)
    restored = iter(restored_sampler)
    restored.load_state_dict(cursor)
    assert list(islice(restored, 17)) == expected
    with pytest.raises(ValueError, match="identity"):
        sampling.WindowSampler(20, 43, 2, 3).load_state_dict(sampler_state)


def test_install_preserves_native_parameters_rng_and_fast_weight_scopes():
    native = pytest.importorskip("gr00t.model.modules.dit")
    adapter = importlib.import_module(MODEL + ".ttt_dit")
    policy = torch.nn.Module()
    policy.action_head = torch.nn.Module()
    head = policy.action_head
    head.action_dim, head.action_horizon, head.num_inference_timesteps = 6, 2, 4
    head.model = native.AlternateVLDiT(
        num_attention_heads=2,
        attention_head_dim=8,
        output_dim=16,
        num_layers=4,
        dropout=0.0,
        cross_attention_dim=16,
        interleave_self_attention=True,
        positional_embeddings=None,
    )
    native_parameters = dict(policy.named_parameters())
    values = {name: value.detach().clone() for name, value in native_parameters.items()}
    rng = torch.get_rng_state().clone()
    adapter.install_ttt(
        policy,
        {
            "rl_head_config": {
                "use_ttt": True,
                "ttt": {"num_register_tokens": 1, "num_heads": 2, "mlp_ratio": 2},
            }
        },
    )
    assert torch.equal(rng, torch.get_rng_state())
    installed_parameters = dict(policy.named_parameters())
    for name, parameter in native_parameters.items():
        assert installed_parameters[name] is parameter
        assert torch.equal(installed_parameters[name], values[name])
    assert isinstance(head.model, adapter.TTTDiT)
    assert all(
        isinstance(block, adapter.TTTTransformerBlock)
        for block in head.model.transformer_blocks
    )
    assert [
        (name, module._fsdp_wrap_name)
        for name, module in policy.named_modules()
        if hasattr(module, "_fsdp_wrap_name")
    ] == [
        (
            f"action_head.model.transformer_blocks.{layer}.ttt",
            "robottt_fast_weights",
        )
        for layer in range(4)
    ]
