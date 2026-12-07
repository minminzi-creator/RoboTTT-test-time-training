# Copyright 2026 The RLinf Authors. SPDX-License-Identifier: Apache-2.0
"""Native evaluation execution horizon, repeated scenes, and memory acceptance."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from evaluations import check_gr00t_native_memory as memory_check
from evaluations import gr00t_native_policy as policy
from evaluations import run_gr00t_native_trials as trials

ROOT = Path(__file__).resolve().parents[2]


def model_config():
    return OmegaConf.load(
        ROOT / "evaluations/robocasa365/bowlandcup_gr00t_native_ttt.yaml"
    ).rollout.model


def metadata():
    config = OmegaConf.load(
        ROOT / "examples/sft/config/robocasa365BowlandCup_ttt_sequence.yaml"
    )
    return {
        "format": "rlinf_native_gr00t_sequence_v1",
        "source": {"source_sha256": {}},
        "resolved_config": OmegaConf.to_container(config, resolve=True),
    }


def test_current_eval_matches_training_with_execution_h16():
    cfg = model_config()
    assert cfg.num_action_chunks == 16
    policy.validate_training_identity(metadata(), cfg, ROOT)


@pytest.mark.parametrize("chunks", [8, 16])
def test_execution_horizon_is_independent_of_training_metadata(chunks):
    saved = metadata()
    cfg = OmegaConf.create(copy.deepcopy(saved["resolved_config"]["actor"]["model"]))
    cfg.num_action_chunks = chunks
    policy.validate_training_identity(saved, cfg, ROOT)
    adapter = policy.NativeActionAdapter(SimpleNamespace(), None, None, chunks=chunks)
    assert adapter.chunks == chunks


@pytest.mark.parametrize(
    "field,value",
    [
        ("memory_action_horizon", 8),
        ("rl_head_config.ttt.tokens_per_anchor", 33),
        ("rl_head_config.ttt.base_lr", 0.2),
        ("num_action_chunks", 40),
    ],
)
def test_algorithm_identity_remains_strict(field, value):
    cfg = OmegaConf.create(
        copy.deepcopy(metadata()["resolved_config"]["actor"]["model"])
    )
    OmegaConf.update(cfg, field, value)
    with pytest.raises(ValueError):
        policy.validate_training_identity(metadata(), cfg, ROOT)


def args(tmp_path, chunks=16):
    return SimpleNamespace(
        checkpoint=str(tmp_path / "ckpt"),
        output=str(tmp_path / "out"),
        memory_check=None,
        preflight_only=False,
        execute=False,
        override=[],
        gpus="0,1,2,3,4,5,6,7",
        dependency="/dep",
        robocasa="/casa",
        robosuite="/suite",
        renderer_library_path=None,
        python="python",
        reference=None,
        reference_width=8,
        memory_mode="carry",
        execution_horizon=chunks,
    )


def test_plan_runs_four_scenes_with_ten_policy_trials(tmp_path):
    plan = trials.build_plan(args(tmp_path))
    assert len(plan["batches"]) == 16
    assert plan["formal_episodes"] == 40
    for phase in ("preflight", "formal"):
        batches = [b for b in plan["batches"] if b["phase"] == phase]
        assert [b["seed"] for b in batches] == [7, 7, 9, 9, 11, 11, 13, 13]
        for b in batches:
            assert b["scene_seeds"] == [b["seed"]] * len(b["trial_ids"])
            assert b["trial_ids"] in (list(range(8)), [8, 9])
            assert "env.eval.seed_strategy=same" in b["command"]
            assert "rollout.model.num_action_chunks=16" in b["command"]
            assert (
                "env.eval.max_steps_per_rollout_epoch=16" in b["command"]
                if phase == "preflight"
                else True
            )
            assert len(
                {policy.policy_seed(b["seed"], t) for t in b["trial_ids"]}
            ) == len(b["trial_ids"])
    assert not (tmp_path / "out").exists()


def test_eight_seeds_are_distinct_and_invalid_trials_rejected():
    assert len({policy.policy_seed(s, t) for s in (7, 11, 13) for t in range(8)}) == 24
    for t in (-1, 10, True):
        with pytest.raises(ValueError):
            policy.policy_seed(7, t)


def test_same_scene_reference_and_legacy_reference(tmp_path):
    directory = tmp_path / "scene_11"
    directory.mkdir()
    assert policy.reference_for_scene(tmp_path, 11, 8) == (directory, 0)
    assert policy.reference_for_scene(tmp_path, 13, 8) == (tmp_path / "seeds_7_14", 6)


def test_long_memory_check_uses_real_ttt_carry():
    from rlinf.models.embodiment.gr00t.gr00t_n1d7.ttt import (
        FastWeightTTT,
        Memory,
        TTTConfig,
    )

    torch.manual_seed(9)
    module = FastWeightTTT(
        TTTConfig(
            hidden_size=32,
            num_heads=2,
            tokens_per_anchor=57,
            compile_inner=False,
            compile_full=False,
        )
    ).eval()
    initial = Memory(
        (module.initial_state(1),), torch.zeros(1, dtype=torch.long)
    ).detach()
    carried = initial

    def predict():
        nonlocal carried
        x = torch.randn(1, 1, 57, 32)
        with torch.no_grad():
            out, state, _ = module(
                x,
                carried.layers[0],
                carried.position,
                torch.ones(1, 1, dtype=torch.bool),
                active_tokens=33,
            )
        carried = Memory((state,), carried.position + 1)
        return {"memory": carried, "actions": out[:, 0, :16, :12]}

    report = memory_check.run_long_memory_check(predict, initial, anchors=150)
    assert report["passed"]
    assert report["anchors"] == 150
    assert [r["position"] for r in report["trace"]][31:34] == [32, 33, 34]
    assert report["trace"][-1]["position"] == 150
    assert all(np.isfinite(r["update_rms"]) for r in report["trace"])
    assert report["trace"][-1]["max_abs"] > 0


def test_long_memory_rejects_reset_or_nonfinite():
    from rlinf.models.embodiment.gr00t.gr00t_n1d7.ttt import FastState, Memory

    state = FastState(*(torch.ones(1, 1, 1, 1) for _ in range(4)))
    initial = Memory((state,), torch.zeros(1, dtype=torch.long))
    with pytest.raises(ValueError, match="position"):
        memory_check.run_long_memory_check(
            lambda: {"memory": initial, "actions": torch.zeros(1, 16, 12)},
            initial,
            anchors=150,
        )


def test_trial_config_rejects_mixed_scenes_and_repeated_policy_trials(tmp_path):
    cfg = OmegaConf.load(
        ROOT / "evaluations/robocasa365/bowlandcup_gr00t_native_ttt.yaml"
    )
    cfg.runner.ckpt_path = str(
        tmp_path / "weights" / "actor" / "model_state_dict" / "full_weights.pt"
    )
    cfg.runner.logger.log_path = str(tmp_path / "output")
    for scene in (7, 9, 11, 13):
        cfg.env.eval.seed = scene
        cfg.rollout.scene_seeds = [scene] * 8
        policy.validate_trial_config(cfg)
    for key, value in [
        ("env.eval.seed_strategy", "global_unique"),
        ("rollout.scene_seeds", list(range(7, 15))),
        ("rollout.trial_ids", [0] * 8),
    ]:
        bad = copy.deepcopy(cfg)
        OmegaConf.update(bad, key, value)
        with pytest.raises(ValueError):
            policy.validate_trial_config(bad)


def paired_observation():
    identity = {
        "version": 1,
        **dict.fromkeys(
            (
                "integration_state_sha256",
                "model_xml_sha256",
                "model_arrays_sha256",
                "camera_sha256",
            ),
            "a" * 64,
        ),
    }
    return {
        "states": np.zeros((1, 16), np.float32),
        "task_descriptions": np.array(["BowlAndCup"]),
        "native_scene_identity": np.array([json.dumps(identity)]),
        "main_images": np.zeros((1, 256, 256, 3), np.uint8),
        "wrist_images": np.zeros((1, 256, 256, 3), np.uint8),
        "extra_view_images": np.zeros((1, 1, 256, 256, 3), np.uint8),
    }


def batch_records(tmp_path):
    plan = trials.build_plan(args(tmp_path))
    batch = plan["batches"][0]
    output = Path(batch["output"])
    output.mkdir(parents=True)
    obs = paired_observation()
    for rank in range(8):
        ident = {
            "scene_seed": 7,
            "trial_id": rank,
            "policy_seed": policy.policy_seed(7, rank),
        }
        audit = {
            **ident,
            "first_action_shape": [1, 16, 12],
            "first_action_finite": True,
            "pairing": policy.compare_paired_observations(obs, obs),
            "initial_observation_sha256": policy.observation_hash(obs),
            "cpu_rng_sha256": str(rank),
            "device_rng_sha256": str(rank),
        }
        model = {
            "checkpoint": plan["checkpoint"],
            "strict_load": True,
            "finite_weights": True,
            "memory_mode": "carry",
            "execution_horizon": 16,
            "use_ttt": True,
            "parameter_dtypes": ["torch.bfloat16", "torch.float32"],
            "buffer_dtypes": ["torch.float32"],
            "processor_sha256": "processor",
        }
        episode = {**ident, "preflight": True, "episode_len": 16, "success": False}
        for name, obj in [
            ("trial_audit", audit),
            ("model", model),
            ("episode", episode),
        ]:
            (output / f"{name}_rank{rank}.json").write_text(json.dumps(obj))
        np.savez(output / f"reset_rank{rank}.npz", **obs)
        (output / f"memory_trace_rank{rank}.jsonl").write_text(
            json.dumps(
                {
                    "scene_seed": 7,
                    "trial_id": rank,
                    "position": 1,
                    "rms": 0.1,
                    "max_abs": 0.2,
                    "update_rms": None,
                }
            )
            + "\n"
        )
    return batch, plan


def test_batch_audit_accepts_paired_h16_and_rejects_h8_shape(tmp_path):
    batch, plan = batch_records(tmp_path)
    assert len(trials.check_batch(batch, plan)) == 8
    p = Path(batch["output"]) / "trial_audit_rank3.json"
    bad = json.loads(p.read_text())
    bad["first_action_shape"] = [1, 8, 12]
    p.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="action chunk"):
        trials.check_batch(batch, plan)


def test_batch_audit_rejects_same_seed_with_different_physics(tmp_path):
    batch, plan = batch_records(tmp_path)
    obs = paired_observation()
    identity = json.loads(obs["native_scene_identity"][0])
    identity["camera_sha256"] = "b" * 64
    obs["native_scene_identity"] = np.array([json.dumps(identity)])
    np.savez(Path(batch["output"]) / "reset_rank7.npz", **obs)
    with pytest.raises(ValueError, match="physical scene"):
        trials.check_batch(batch, plan)


def test_long_memory_rejects_nan():
    from rlinf.models.embodiment.gr00t.gr00t_n1d7.ttt import FastState, Memory

    initial = Memory(
        (FastState(*(torch.zeros(1, 1, 1, 1) for _ in range(4))),),
        torch.zeros(1, dtype=torch.long),
    )
    bad = Memory(
        (FastState(*(torch.full((1, 1, 1, 1), float("nan")) for _ in range(4))),),
        torch.ones(1, dtype=torch.long),
    )
    with pytest.raises(ValueError, match="finite"):
        memory_check.run_long_memory_check(
            lambda: {"memory": bad, "actions": torch.zeros(1, 16, 12)},
            initial,
            anchors=150,
        )


def test_preserves_ttt_parameters_exactly_while_casting_base():
    from rlinf.models.embodiment.gr00t.gr00t_n1d7.ttt import FastWeightTTT, TTTConfig

    model = torch.nn.Module()
    model.base = torch.nn.Linear(32, 32)
    model.ttt = FastWeightTTT(
        TTTConfig(hidden_size=32, num_heads=2, tokens_per_anchor=57)
    )
    original = {name: value.clone() for name, value in model.ttt.named_parameters()}
    policy.set_inference_precision(model)
    assert model.base.weight.dtype == torch.bfloat16
    assert all(
        p.dtype == torch.float32 and torch.equal(p, original[n])
        for n, p in model.ttt.named_parameters()
    )


@pytest.mark.parametrize("anchors,trace", [(150, []), (float("nan"), [])])
def test_memory_report_rejects_missing_or_invalid_long_evidence(
    tmp_path, monkeypatch, anchors, trace
):
    report = {
        "version": 1,
        "passed": True,
        "identity": {"fixed": True},
        "checks": {k: {"passed": True} for k in memory_check.REQUIRED_CHECKS},
    }
    report["checks"]["long_memory"].update(anchors=anchors, trace=trace)
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report))
    # Hashing the checkpoint and its source is external to evidence schema validation.
    monkeypatch.setattr(memory_check, "report_identity", lambda *a: {"fixed": True})
    with pytest.raises(ValueError):
        memory_check.validate_report(
            path, "unused", {"num_action_chunks": 16}, tmp_path
        )
