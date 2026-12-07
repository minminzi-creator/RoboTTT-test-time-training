# Copyright 2026 The RLinf Authors. SPDX-License-Identifier: Apache-2.0
"""Plan or explicitly execute paired OSMesa native GR00T trials.

Use --dry-run to inspect commands without creating paths, importing the
simulator, loading weights, or launching workers. Execution requires --execute.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def build_plan(args) -> dict:
    """Construct four scenes with ten trials each, in batches of eight and two."""
    repo = Path(__file__).resolve().parents[1]
    output = Path(args.output).resolve()
    checkpoint = str(Path(args.checkpoint).resolve())
    memory_check = getattr(args, "memory_check", None)
    preflight_only = getattr(args, "preflight_only", False)
    formal_only = getattr(args, "formal_only", False)
    if preflight_only and formal_only:
        raise ValueError("Choose preflight-only or formal-only")

    if getattr(args, "execute", False) and not memory_check and not formal_only:
        raise ValueError("Execution requires --memory-check from the checkpoint audit")
    for override in args.override:
        key = override.split("=", 1)[0].lstrip("+")
        if (
            key.startswith("~")
            or key in {"rollout", "rollout.model", "defaults"}
            or "/" in key
        ):
            raise ValueError(
                "Use dotted field overrides; parent/deletion/group overrides are not audited"
            )
    if len(args.gpus.split(",")) != 8 or len(set(args.gpus.split(","))) != 8:
        raise ValueError("Select exactly eight distinct GPUs for eight rollout workers")
    environment = {
        "PYTHONPATH": os.pathsep.join(
            [str(repo), args.dependency, args.robocasa, args.robosuite]
        ),
        "EMBODIED_PATH": str(repo / "examples/embodiment"),
        "REPO_PATH": str(repo),
        "CUDA_VISIBLE_DEVICES": args.gpus,
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "MUJOCO_GL": "osmesa",
        "PYOPENGL_PLATFORM": "osmesa",
        "USE_TF": "0",
        "NO_ALBUMENTATIONS_UPDATE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "NUMBA_DISABLE_JIT": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "RAY_ADDRESS": "local",
        "RLINF_NODE_RANK": "0",
        "RAY_USAGE_STATS_ENABLED": "0",
        "RLINF_CODE_WORKING_DIR": "0",
        "RAY_DEFAULT_OBJECT_STORE_MAX_MEMORY_BYTES": "4294967296",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "HYDRA_FULL_ERROR": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONUNBUFFERED": "1",
    }
    if args.renderer_library_path:
        environment["LD_LIBRARY_PATH"] = args.renderer_library_path
    chunks = args.execution_horizon
    if type(chunks) is not int or chunks not in (8, 16):
        raise ValueError("Execution horizon must be 8 or 16")
    batches = []
    phases = (
        ("formal",)
        if formal_only
        else (("preflight",) if preflight_only else ("preflight", "formal"))
    )
    for phase in phases:
        for seed in (7, 9, 11, 13):
            for ids in (list(range(8)), [8, 9]):
                count = len(ids)
                path = output / phase / f"scene_{seed}" / f"trials_{ids[0]}_{ids[-1]}"
                reference_phase = "formal" if formal_only else "preflight"
                reference = (
                    Path(args.reference) if args.reference else output
                ) / reference_phase
                horizon = chunks if phase == "preflight" else 2400
                command = [
                    args.python,
                    str(repo / "evaluations/eval_embodied_agent.py"),
                    "--config-path",
                    str(repo / "evaluations/robocasa365"),
                    "--config-name",
                    "bowlandcup_gr00t_native_ttt",
                    *args.override,
                    f"runner.ckpt_path={checkpoint}",
                    f"runner.logger.log_path={path}",
                    f"env.eval.seed={seed}",
                    "env.eval.seed_strategy=same",
                    f"env.eval.total_num_envs={count}",
                    f"cluster.component_placement.env=0-{count - 1}",
                    f"cluster.component_placement.rollout=0-{count - 1}",
                    "rollout.scene_seeds=[" + ",".join([str(seed)] * count) + "]",
                    "rollout.trial_ids=[" + ",".join(map(str, ids)) + "]",
                    f"rollout.memory_mode={args.memory_mode}",
                    f"rollout.model.num_action_chunks={chunks}",
                    f"rollout.model.dependency_path={args.dependency}",
                    f"rollout.preflight={str(phase == 'preflight').lower()}",
                    f"env.eval.max_episode_steps={horizon}",
                    f"env.eval.max_steps_per_rollout_epoch={horizon}",
                ]
                if (
                    args.reference
                    or ids[0] > 0
                    or (phase == "formal" and not formal_only)
                ):
                    command += [
                        f"rollout.reference_dir={reference}",
                        f"rollout.reference_batch_size={args.reference_width if args.reference else 8}",
                    ]
                batches.append(
                    {
                        "phase": phase,
                        "seed": seed,
                        "scene_seeds": [seed] * count,
                        "trial_ids": ids,
                        "output": str(path),
                        "command": command,
                    }
                )

    return {
        "checkpoint": checkpoint,
        "output": str(output),
        "memory_mode": args.memory_mode,
        "execution_horizon": chunks,
        "scene_seeds": [7, 9, 11, 13],
        "trials_per_scene": 10,
        "memory_check": str(Path(memory_check).resolve()) if memory_check else None,
        "preflight_only": preflight_only,
        "formal_only": formal_only,
        "memory_acceptance": "provided" if memory_check else "skipped_by_user_request",
        "formal_episodes": 0 if preflight_only else 40,
        "environment": environment,
        "batches": batches,
    }


def _read(path):
    return Path(path).read_text()


def _write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def check_batch(batch, plan) -> list[dict]:
    """Validate eight paired scenes, distinct policy RNGs, and executed H16/H8."""
    import math

    import numpy as np

    from evaluations.gr00t_native_policy import (
        compare_paired_observations,
        observation_hash,
    )

    output = Path(batch["output"])
    records, reference = [], None
    chunks = plan["execution_horizon"]
    for rank, scene in enumerate(batch["scene_seeds"]):
        audit = json.loads(_read(output / f"trial_audit_rank{rank}.json"))
        model = json.loads(_read(output / f"model_rank{rank}.json"))
        episode = json.loads(_read(output / f"episode_rank{rank}.json"))
        trial = batch["trial_ids"][rank]
        expected_seed = scene + 1000000 * trial
        for identity in (audit, episode):
            if (
                identity["scene_seed"],
                identity["trial_id"],
                identity["policy_seed"],
            ) != (scene, trial, expected_seed):
                raise ValueError(
                    "Trial identity disagrees with the planned scene and RNG"
                )
        if (
            audit["first_action_shape"] != [1, chunks, 12]
            or not audit["first_action_finite"]
        ):
            raise ValueError("Invalid first action chunk")
        if not audit["pairing"]["physical_identity_equal"]:
            raise ValueError("Scene pairing failed")
        with np.load(output / f"reset_rank{rank}.npz", allow_pickle=False) as saved:
            observation = {key: saved[key].copy() for key in saved.files}
        if observation_hash(observation) != audit["initial_observation_sha256"]:
            raise ValueError("Reset observation disagrees with audit")
        if reference is None:
            reference = observation
        compare_paired_observations(observation, reference)
        if (
            model["checkpoint"] != plan["checkpoint"]
            or not model["strict_load"]
            or not model["finite_weights"]
            or model["memory_mode"] != plan["memory_mode"]
            or model["execution_horizon"] != chunks
        ):
            raise ValueError(
                "Checkpoint identity or execution protocol disagrees with the plan"
            )
        expected_dtypes = (
            ["torch.bfloat16", "torch.float32"]
            if model["use_ttt"]
            else ["torch.bfloat16"]
        )
        if model["parameter_dtypes"] != expected_dtypes or model["buffer_dtypes"] != [
            "torch.float32"
        ]:
            raise ValueError(
                "Native/TTT inference precision disagrees with the protocol"
            )
        preflight = batch["phase"] == "preflight"
        if episode["preflight"] != preflight or not 1 <= episode["episode_len"] <= (
            chunks if preflight else 2400
        ):
            raise ValueError("Episode phase or horizon disagrees with the plan")
        if model["use_ttt"]:
            trace = [
                json.loads(line)
                for line in _read(
                    output / f"memory_trace_rank{rank}.jsonl"
                ).splitlines()
            ]
            if len(trace) != math.ceil(episode["episode_len"] / chunks):
                raise ValueError(
                    "Memory trace must record exactly one write per action chunk"
                )
            for index, row in enumerate(trace, 1):
                expected_position = index if plan["memory_mode"] == "carry" else 1
                if row["position"] != expected_position or (
                    row["scene_seed"],
                    row["trial_id"],
                ) != (scene, trial):
                    raise ValueError("Memory trace position or trial identity mismatch")
                for field in ("rms", "max_abs", "update_rms"):
                    if row[field] is None and field == "update_rms" and index == 1:
                        continue
                    if not math.isfinite(row[field]) or row[field] < 0:
                        raise ValueError("Nonfinite or negative memory diagnostic")
        records.append({"audit": audit, "model": model, "episode": episode})
    for field in ("cpu_rng_sha256", "device_rng_sha256"):
        if len({row["audit"][field] for row in records}) != len(records):
            raise ValueError("Trials must use independent policy seeds")
    if len({row["model"]["processor_sha256"] for row in records}) != 1:
        raise ValueError("Processor changed between trials")
    return records


def runtime_environment(plan, runtime_path) -> dict:
    """Use a short OS temporary root; Ray appends session/socket path components."""
    runtime_path = str(runtime_path)
    if not Path(runtime_path).is_absolute() or len(runtime_path.encode("utf-8")) > 24:
        raise ValueError(
            "Use a short absolute Ray runtime path to fit its socket limit"
        )
    environment = {**os.environ, **plan["environment"]}
    environment.pop("__EGL_VENDOR_LIBRARY_FILENAMES", None)
    environment["RAY_TMPDIR"] = runtime_path
    return environment


def require_idle_gpus(plan, timeout=30):
    """Wait for the preceding trial to release GPUs; never stop other jobs."""
    selected = set(plan["environment"]["CUDA_VISIBLE_DEVICES"].split(","))
    inventory = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True
    )
    uuids = {
        row.split(",")[1].strip()
        for row in inventory.splitlines()
        if row.split(",")[0].strip() in selected
    }
    if len(uuids) != 8:
        raise ValueError("Expected eight visible physical GPUs")
    deadline = time.monotonic() + timeout
    while True:
        processes = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid",
                "--format=csv,noheader",
            ],
            text=True,
        )
        busy = [
            row for row in processes.splitlines() if row.split(",")[0].strip() in uuids
        ]
        if not busy:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Evaluation GPUs remain occupied: {busy}")
        time.sleep(2)


def execute(plan) -> None:
    """Run only an explicit plan into a fresh output directory."""
    from omegaconf import OmegaConf

    from evaluations.check_gr00t_native_memory import validate_report
    from evaluations.gr00t_native_policy import (
        check_checkpoint,
        validate_output_destination,
    )

    repo = Path(__file__).resolve().parents[1]
    # Compose the model overrides exactly as ordered in the worker command.
    model_cfg = OmegaConf.load(
        repo / "evaluations/robocasa365/bowlandcup_gr00t_native_ttt.yaml"
    ).rollout.model
    for option in plan["batches"][0]["command"]:
        option = option.lstrip("+")
        if option.startswith("rollout.model.") and "=" in option:
            model_cfg = OmegaConf.merge(
                model_cfg, OmegaConf.from_dotlist([option[len("rollout.model.") :]])
            )
    model_cfg = OmegaConf.to_container(model_cfg, resolve=True)
    expected_episodes = len(plan["scene_seeds"]) * plan["trials_per_scene"]
    if not plan.get("memory_check") and not plan["formal_only"]:
        raise ValueError("Execution requires --memory-check or explicit --formal-only")
    if plan.get("memory_check"):
        validate_report(plan["memory_check"], plan["checkpoint"], model_cfg, repo)
    validate_output_destination(plan["checkpoint"], plan["output"])
    check_checkpoint(plan["checkpoint"])
    require_idle_gpus(plan, timeout=0)
    root = Path(plan["output"])
    sources = {
        name: hashlib.sha256((repo / name).read_bytes()).hexdigest()
        for name in (
            "evaluations/gr00t_native_policy.py",
            "evaluations/gr00t_native_worker.py",
            "evaluations/eval_embodied_agent.py",
            "evaluations/run_gr00t_native_trials.py",
            "evaluations/check_gr00t_native_memory.py",
            "evaluations/robocasa365/bowlandcup_gr00t_native_ttt.yaml",
            "rlinf/envs/sim/robocasa365/robocasa365_env.py",
        )
    }
    saved_plan = root / "plan.json"
    resume = saved_plan.is_file()
    preflight = {}
    if resume:
        previous = json.loads(saved_plan.read_text())
        fields = (
            "checkpoint",
            "output",
            "memory_mode",
            "memory_check",
            "environment",
            "execution_horizon",
            "scene_seeds",
            "trials_per_scene",
        )
        if any(previous.get(key) != plan.get(key) for key in fields):
            raise ValueError("Existing preflight plan does not match this execution")
        if previous.get("source_sha256") != sources:
            raise ValueError("Source changed since the saved preflight")
        if not previous.get("preflight_only") or plan["preflight_only"]:
            raise FileExistsError("Only completed preflight-only runs may continue")
        if not (root / "preflight_passed.json").is_file() or (root / "formal").exists():
            raise FileExistsError(
                "Preflight incomplete or formal evaluation already started"
            )
        for batch in previous["batches"]:
            if batch not in plan["batches"] or batch["phase"] != "preflight":
                raise ValueError("Saved preflight batch does not match")
            for row in check_batch(batch, plan):
                key = (row["episode"]["scene_seed"], row["episode"]["trial_id"])
                preflight[key] = row
        if len(preflight) != expected_episodes:
            raise ValueError("Incomplete validated preflight episodes")
        _write(root / "formal_plan.json", {**plan, "source_sha256": sources})
    else:
        # Audit evidence may already be present; trial outputs must be new.
        reserved = (
            "preflight",
            "formal",
            "runtime.json",
            "results.json",
            "preflight_passed.json",
        )
        if any((root / name).exists() for name in reserved):
            raise FileExistsError("Existing trial artifacts require manual inspection")
        root.mkdir(parents=True, exist_ok=True)
        _write(saved_plan, {**plan, "source_sha256": sources})
    # Runtime-only files live under a short OS temporary path, not the long
    # experiment root: installed Ray limits Linux Unix sockets to 107 bytes.
    runtime_path = tempfile.mkdtemp(prefix="r3-", dir="/tmp")
    environment = runtime_environment(plan, runtime_path)
    _write(
        root / ("formal_runtime.json" if resume else "runtime.json"),
        {"ray_tmpdir": runtime_path},
    )
    episodes = []
    for batch in plan["batches"]:
        if resume and batch["phase"] == "preflight":
            continue
        if plan.get("memory_check"):
            validate_report(plan["memory_check"], plan["checkpoint"], model_cfg, repo)
        require_idle_gpus(plan)
        for name, expected in sources.items():
            if hashlib.sha256((repo / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Evaluation source changed: {name}")
        output = Path(batch["output"])
        output.mkdir(parents=True, exist_ok=False)
        with (output / "eval.log").open("x") as stream:
            result = subprocess.run(
                batch["command"],
                cwd=repo,
                env=environment,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
        _write(output / "exit.json", {"exit_code": result.returncode})
        if result.returncode:
            raise RuntimeError(
                f"Evaluation batch failed; inspect {output / 'eval.log'}"
            )
        rows = check_batch(batch, plan)
        for row in rows:
            key = (row["episode"]["scene_seed"], row["episode"]["trial_id"])
            if batch["phase"] == "preflight":
                preflight[key] = row
            else:
                for field in (
                    ()
                    if plan["formal_only"]
                    else ("cpu_rng_sha256", "device_rng_sha256")
                ):
                    if row["audit"][field] != preflight[key]["audit"][field]:
                        raise ValueError(
                            "Formal trial RNG disagrees with its preflight"
                        )
                episodes.append(row["episode"])
        if len(preflight) == expected_episodes and batch["phase"] == "preflight":
            for scene in plan["scene_seeds"]:
                rows = [
                    preflight[(scene, trial)]
                    for trial in range(plan["trials_per_scene"])
                ]
                for field in ("cpu_rng_sha256", "device_rng_sha256"):
                    if (
                        len({row["audit"][field] for row in rows})
                        != plan["trials_per_scene"]
                    ):
                        raise ValueError("Trials must use independent policy seeds")
                if len({row["model"]["processor_sha256"] for row in rows}) != 1:
                    raise ValueError("Processor changed between trials")
            _write(
                root / "preflight_passed.json",
                {"passed": True, "episodes": expected_episodes},
            )
    if plan["preflight_only"]:
        if len(preflight) != expected_episodes or episodes:
            raise ValueError("Incomplete preflight-only execution")
        return
    if len(episodes) != expected_episodes:
        raise ValueError("Incomplete formal episodes")
    _write(
        root / "results.json",
        {
            "complete": True,
            "formal_only": plan["formal_only"],
            "execution_horizon": plan["execution_horizon"],
            "scene_seeds": plan["scene_seeds"],
            "trials_per_scene": plan["trials_per_scene"],
            "episodes": episodes,
            "total": expected_episodes,
            "successes": sum(row["success"] for row in episodes),
            "success_rate": sum(row["success"] for row in episodes) / expected_episodes,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "output", "dependency", "robocasa", "robosuite"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument(
        "--formal-only",
        action="store_true",
        help="Run formal episodes directly; skip preflight and optional memory acceptance",
    )
    parser.add_argument("--execution-horizon", type=int, choices=(8, 16), default=16)
    parser.add_argument("--memory-mode", choices=("carry", "reset"), default="carry")
    parser.add_argument(
        "--memory-check", help="Successful current checkpoint memory audit JSON"
    )
    parser.add_argument(
        "--preflight-only", action="store_true", help="Stop before formal episodes"
    )
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--renderer-library-path")
    parser.add_argument("--reference", help="Existing paired evaluation root")
    parser.add_argument(
        "--reference-width",
        type=int,
        choices=(4, 8),
        default=8,
        help="Reference worker count; use 4 explicitly for historical baseline trials",
    )
    parser.add_argument("--override", action="append", default=[])
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--dry-run", action="store_true")
    selection.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    plan = build_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
    else:
        # Direct script execution places evaluations/, not its parent, on sys.path.
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        execute(plan)


if __name__ == "__main__":
    main()
