# Copyright 2026 The RLinf Authors. SPDX-License-Identifier: Apache-2.0
"""Sequence datasets and resumable global index streams."""

import hashlib
import inspect
import json
import random
from bisect import bisect_right
from contextlib import contextmanager
from itertools import accumulate
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

# Copyright 2026 The RLinf Authors. SPDX-License-Identifier: Apache-2.0


class WindowIndex:
    """Map each legal H-frame target to one (episode row, start frame)."""

    def __init__(self, lengths: list[int], horizon: int = 40):
        if horizon <= 0 or not lengths or any(n < horizon for n in lengths):
            raise ValueError(
                "Expected nonempty episodes with length >= positive horizon"
            )
        self.ends = list(accumulate(n - horizon + 1 for n in lengths))

    def __len__(self) -> int:
        return self.ends[-1]

    def locate(self, index: int) -> tuple[int, int]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        row = bisect_right(self.ends, index)
        return row, index - (self.ends[row - 1] if row else 0)


class WindowSampler:
    """Shard an infinite shuffled-window stream without dropping epoch tails."""

    def __init__(self, size: int, seed: int, rank: int, world_size: int):
        if size <= 0 or world_size <= 0 or not 0 <= rank < world_size:
            raise ValueError("Expected positive size/world size and rank in range")
        self.size, self.seed, self.rank, self.world_size = size, seed, rank, world_size

    def __iter__(self):
        return _WindowIterator(self)

    def state_dict(self) -> dict:
        return {
            "size": self.size,
            "seed": self.seed,
            "rank": self.rank,
            "world_size": self.world_size,
        }

    def load_state_dict(self, state: dict) -> None:
        if state != self.state_dict():
            raise ValueError("Window sampler identity changed on resume")


class _WindowIterator:
    def __init__(self, sampler: WindowSampler):
        self.sampler = sampler
        self.cursor = 0
        self.cached_epoch = -1
        self.order = []

    def __iter__(self):
        return self

    def __next__(self) -> tuple[int, int]:
        sampler = self.sampler
        position = self.cursor * sampler.world_size + sampler.rank
        epoch, offset = divmod(position, sampler.size)
        if epoch != self.cached_epoch:
            self.order = list(range(sampler.size))
            random.Random(f"{sampler.seed}:{epoch}:window").shuffle(self.order)
            self.cached_epoch = epoch
        result = epoch, self.order[offset]
        self.cursor += 1
        return result

    def state_dict(self) -> dict:
        return {"cursor": self.cursor}

    def load_state_dict(self, state: dict) -> None:
        cursor = state["cursor"]
        if type(cursor) is not int or cursor < 0:
            raise ValueError("Window cursor must be a nonnegative integer")
        self.cursor = cursor
        self.cached_epoch = -1


def sequence_window_budgets(
    lengths: list[int],
    seed: int,
    world_size: int,
    global_batch_size: int,
    micro_batch_size: int,
    stride: int,
    max_anchors: int,
    horizon: int,
    steps: int,
) -> list[int]:
    """Replay the reference episode sampler to count valid windows per update."""
    from .sequence_dataset import PackedEpisodeSampler

    if (
        min(
            world_size,
            global_batch_size,
            micro_batch_size,
            stride,
            max_anchors,
            horizon,
            steps,
        )
        <= 0
    ):
        raise ValueError("Reference dimensions and step count must be positive")
    if global_batch_size % (world_size * micro_batch_size):
        raise ValueError(
            "Reference global batch must divide world size times micro batch"
        )
    if not lengths or any(n < horizon for n in lengths):
        raise ValueError("All reference episodes must contain a complete action window")
    counts = [min(max_anchors, (n - horizon) // stride + 1) for n in lengths]
    streams = [
        iter(PackedEpisodeSampler(len(lengths), seed, r, world_size))
        for r in range(world_size)
    ]
    return [
        sum(
            counts[next(stream)[1]]
            for stream in streams
            for _ in range(global_batch_size // world_size)
        )
        for _ in range(steps)
    ]


def window_backward_scale(
    windows: int, world_size: int, micro_batch_size: int
) -> float:
    """Convert padded microbatch means to a global valid-window mean after FSDP."""
    if min(windows, world_size, micro_batch_size) <= 0:
        raise ValueError("Window count, world size and micro batch must be positive")
    return world_size * micro_batch_size / windows


class MatchedWindowBatchSampler(WindowSampler):
    """Emit equal-size rank microbatches with masked tails and exact step budgets."""

    def __init__(
        self,
        size: int,
        seed: int,
        rank: int,
        world_size: int,
        micro_batch_size: int,
        budgets: list[int],
    ):
        super().__init__(size, seed, rank, world_size)
        if (
            micro_batch_size <= 0
            or not budgets
            or any(type(n) is not int or n <= 0 for n in budgets)
        ):
            raise ValueError("Expected positive micro batch and integer window budgets")
        self.micro_batch_size = micro_batch_size
        self.budgets = tuple(budgets)
        capacity = world_size * micro_batch_size
        self.micro_ends = list(
            accumulate((n + capacity - 1) // capacity for n in budgets)
        )
        self.window_ends = list(accumulate(budgets))

    def __len__(self) -> int:
        return self.micro_ends[-1]

    def __iter__(self):
        return _MatchedWindowIterator(self)

    def state_dict(self) -> dict:
        import hashlib
        import json

        return {
            **super().state_dict(),
            "micro_batch_size": self.micro_batch_size,
            "budget_sha256": hashlib.sha256(
                json.dumps(self.budgets).encode()
            ).hexdigest(),
        }


class _MatchedWindowIterator:
    def __init__(self, sampler: MatchedWindowBatchSampler):
        self.sampler = sampler
        self.cursor = 0
        self.cached_epoch = -1
        self.order = []

    def __iter__(self):
        return self

    def __next__(self) -> list[tuple[int, int, bool, int, int, int]]:
        s = self.sampler
        if self.cursor >= len(s):
            raise StopIteration
        step = bisect_right(s.micro_ends, self.cursor)
        micro = self.cursor - (s.micro_ends[step - 1] if step else 0)
        prefix = s.window_ends[step - 1] if step else 0
        batch = []
        for j in range(s.micro_batch_size):
            offset = (
                micro * s.world_size * s.micro_batch_size
                + s.rank * s.micro_batch_size
                + j
            )
            valid = offset < s.budgets[step]
            # Padding reuses a real payload but consumes no uniform-stream position.
            position = prefix + min(offset, s.budgets[step] - 1)
            epoch, within = divmod(position, s.size)
            if epoch != self.cached_epoch:
                self.order = list(range(s.size))
                random.Random(f"{s.seed}:{epoch}:window").shuffle(self.order)
                self.cached_epoch = epoch
            batch.append(
                (epoch, self.order[within], valid, step + 1, micro, s.budgets[step])
            )
        self.cursor += 1
        return batch

    def state_dict(self) -> dict:
        return {"cursor": self.cursor}

    def load_state_dict(self, state: dict) -> None:
        cursor = state["cursor"]
        if type(cursor) is not int or not 0 <= cursor <= len(self.sampler):
            raise ValueError("Matched sampler cursor must be within its finite plan")
        self.cursor, self.cached_epoch = cursor, -1


# Copyright 2026 The RLinf Authors. SPDX-License-Identifier: Apache-2.0


CAMERAS = ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"]
STATE_KEYS = [
    "base_position",
    "base_rotation",
    "end_effector_position_relative",
    "end_effector_rotation_relative",
    "gripper_qpos",
]
ACTION_KEYS = [
    "base_motion",
    "control_mode",
    "end_effector_position",
    "end_effector_rotation",
    "gripper_close",
]
LANGUAGE_KEY = "annotation.human.task_description"


# dataset modality：视频、状态、动作、语言
# delta_indices：时间步长索引 0表示当前时间步长
# modality_keys：视频、状态、动作、语言的键
def modality_dict(horizon: int = 40) -> dict:
    return {
        "video": {"delta_indices": [0], "modality_keys": CAMERAS},
        "state": {"delta_indices": [0], "modality_keys": STATE_KEYS},
        "action": {"delta_indices": list(range(horizon)), "modality_keys": ACTION_KEYS},
        "language": {"delta_indices": [0], "modality_keys": [LANGUAGE_KEY]},
    }


# random seed
def sample_seed(seed: int, epoch: int, episode: int, purpose: int = 0) -> int:
    return int(
        np.random.SeedSequence([seed, epoch, episode, purpose]).generate_state(1)[0]
    )


def window_indices(
    length: int,
    episode: int,
    epoch: int,
    seed: int,
    stride: int = 8,
    maximum: int = 128,
    horizon: int = 40,
    terminal_window_probability: float = 0.0,
) -> np.ndarray:
    if not 0.0 <= terminal_window_probability <= 1.0:
        raise ValueError("terminal_window_probability must be between 0 and 1")
    valid = min(maximum, (length - horizon) // stride + 1)
    if valid < 1:
        raise ValueError(
            f"Episode {episode} has {length} frames, shorter than horizon {horizon}"
        )
    last_start = length - horizon - (valid - 1) * stride
    start = np.random.default_rng(sample_seed(seed, epoch, episode)).integers(
        last_start + 1
    )
    # A separate stream preserves random-window and augmentation seeds.
    if terminal_window_probability > 0.0:
        terminal_draw = np.random.default_rng(
            sample_seed(seed, epoch, episode, 3)
        ).random()
        if terminal_draw < terminal_window_probability:
            start = last_start
    return start + np.arange(valid, dtype=np.int64) * stride


class EpisodeSampler(Sampler):
    """One shared permutation, exact rank sharding; no implicit duplicate padding."""

    def __init__(
        self,
        size: int,
        seed: int,
        epoch: int,
        rank: int,
        world_size: int,
        skip_global: int = 0,
    ):
        if size % world_size or skip_global % world_size:
            raise ValueError("Episode count and resume offset must divide world size")
        self.size, self.seed, self.rank, self.world_size = size, seed, rank, world_size
        self.skip_global = skip_global
        self.set_epoch(epoch)

    def set_epoch(self, epoch: int):
        self.epoch = epoch
        order = np.random.default_rng(sample_seed(self.seed, epoch, 0, 1)).permutation(
            self.size
        )
        self.indices = [
            (epoch, int(i))
            for i in order[self.skip_global :][self.rank :: self.world_size]
        ]

    def state_dict(self):
        # The sampler owns epoch/order; its iterator separately owns the cursor.
        # StatefulDataLoader snapshots both at its consumed-batch boundary.
        return {"epoch": self.epoch, "skip_global": self.skip_global}

    def load_state_dict(self, state):
        self.skip_global = state["skip_global"]
        self.set_epoch(state["epoch"])

    def __len__(self):
        return len(self.indices)

    def __iter__(self):
        return _EpisodeIterator(self.indices)


class _EpisodeIterator:
    """Checkpoint a cursor without making a fresh epoch inherit an old cursor."""

    def __init__(self, indices: list[tuple[int, int]]):
        self.indices = tuple(indices)
        self.cursor = 0

    def __iter__(self):
        return self

    def __next__(self) -> tuple[int, int]:
        if self.cursor == len(self.indices):
            raise StopIteration
        index = self.indices[self.cursor]
        self.cursor += 1
        return index

    def state_dict(self) -> dict:
        return {"cursor": self.cursor}

    def load_state_dict(self, state: dict) -> None:
        cursor = state["cursor"]
        if not isinstance(cursor, int) or not 0 <= cursor <= len(self.indices):
            raise ValueError("Invalid episode iterator cursor")
        self.cursor = cursor


@contextmanager
def deterministic_augmentation(seed: int, processor):
    """An item's augmentation is independent of worker count and prefetch history."""
    py_state, np_state = random.getstate(), np.random.get_state()
    with torch.random.fork_rng(devices=[]):
        random.seed(seed)
        np.random.seed(seed)
        torch.random.default_generator.manual_seed(seed)
        if hasattr(processor.train_image_transform, "set_random_seed"):
            processor.train_image_transform.set_random_seed(seed)
        try:
            yield
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)


def build_processor(config: dict, bundle_path: str | None = None):
    """Build the dataset processor or restore its portable checkpoint bundle."""
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.types import ModalityConfig
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor

    loader = None
    if bundle_path:
        kwargs = json.loads(Path(bundle_path).read_text())
    else:
        base = Path(config["model"]["base_path"])
        if (base / "processor").is_dir():
            base /= "processor"
        kwargs = json.loads((base / "processor_config.json").read_text())[
            "processor_kwargs"
        ]
        modality = modality_dict(config["data"]["action_horizon"])
        loader = LeRobotEpisodeLoader(
            config["data"]["path"],
            {k: ModalityConfig(**v) for k, v in modality.items()},
            video_backend=config["data"]["video_backend"],
        )
        kwargs["modality_configs"] = {"new_embodiment": modality}
        kwargs["statistics"] = {"new_embodiment": loader.get_dataset_statistics()}
        kwargs["embodiment_id_mapping"] = {"new_embodiment": 10}
    kwargs["model_name"] = config["model"]["backbone_path"]
    kwargs["transformers_loading_kwargs"] = {"local_files_only": True}
    for name, parameter in inspect.signature(
        Gr00tN1d7Processor.__init__
    ).parameters.items():
        if name != "self" and parameter.default is not inspect.Parameter.empty:
            kwargs.setdefault(name, parameter.default)
    from .action_processing import (
        ACTION_CLIP_KEY,
        build_action_processor,
        configure_action_clipping,
    )

    kwargs = configure_action_clipping(
        kwargs, config.get("data", {}), restoring=bool(bundle_path)
    )
    processor_kwargs = {
        key: value for key, value in kwargs.items() if key != ACTION_CLIP_KEY
    }
    processor = Gr00tN1d7Processor(**processor_kwargs)
    if ACTION_CLIP_KEY in kwargs:
        processor.state_action_processor = build_action_processor(kwargs)
    return processor, loader, kwargs


def validate_action_supervision(step: dict, horizon: int) -> None:
    """Require real targets only within the selected horizon and dimensions."""
    action, mask = step["action"], step["action_mask"]
    if (
        not 1 <= horizon <= 40
        or tuple(action.shape) != (40, 132)
        or tuple(mask.shape) != (40, 132)
    ):
        raise ValueError("Expected a 40 x 132 padded action and a valid horizon")
    expected = torch.zeros_like(mask)
    expected[:horizon, :12] = 1
    if not torch.equal(mask, expected):
        raise ValueError("Action mask must supervise exactly the real action horizon")


class Gr00tSequenceDataset(Dataset):
    def __init__(self, config: dict, processor, loader):
        self.config = config
        self.processor = processor
        self.loader = loader
        self.episode_ids = [r["episode_index"] for r in loader.episodes_metadata]

    def __len__(self):
        return len(self.episode_ids)

    def describe(self, index: tuple[int, int]) -> dict:
        epoch, row = index
        cfg = self.config["data"]
        episode = self.episode_ids[row]
        anchors = window_indices(
            self.loader.episode_lengths[row],
            episode,
            epoch,
            self.config["seed"],
            cfg["stride"],
            cfg["max_anchors"],
            cfg["action_horizon"],
            terminal_window_probability=cfg.get("terminal_window_probability", 0.0),
        )
        return {
            "epoch": epoch,
            "row": row,
            "episode": episode,
            "anchors": anchors.tolist(),
            "valid": len(anchors),
            "terminal_aligned": bool(
                anchors[-1] + cfg["action_horizon"] == self.loader.episode_lengths[row]
            ),
            "augmentation_seed": sample_seed(self.config["seed"], epoch, episode, 2),
        }

    def __getitem__(self, index: tuple[int, int] | int) -> dict:
        from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
        from gr00t.data.embodiment_tags import EmbodimentTag

        if isinstance(index, int):
            index = (0, index)
        description = self.describe(index)
        modality = self.processor.modality_configs["new_embodiment"]
        maximum = self.config["data"]["max_anchors"]
        with deterministic_augmentation(
            description["augmentation_seed"], self.processor
        ):
            row = description["row"]
            episode = self.loader[row]
            if len(episode) != self.loader.episode_lengths[row]:
                raise ValueError("Metadata and decoded episode length differ")
            steps = []
            for anchor in description["anchors"]:
                content = extract_step_data(
                    episode,
                    anchor,
                    modality,
                    EmbodimentTag.NEW_EMBODIMENT,
                    allow_padding=False,
                )
                step = self.processor([{"content": content}])
                validate_action_supervision(step, self.config["data"]["action_horizon"])
                steps.append(step)
        n = len(steps)
        # Duplicate processed payload only to keep collective shapes identical.
        # Separate masks prevent this payload from affecting loss/state/position.
        steps.extend([steps[-1]] * (maximum - n))
        valid = torch.arange(maximum) < n
        return {
            "steps": steps,
            "anchor_valid": valid,
            "supervision": valid.clone(),
            "description": description,
        }


class Gr00tSequenceCollator:
    def __init__(self, processor):
        self.collator = processor.collator

    def __call__(self, samples: list[dict]) -> dict:
        b, t = len(samples), len(samples[0]["steps"])
        output = dict(
            self.collator([s for sample in samples for s in sample["steps"]])["inputs"]
        )
        # Make flattened Qwen image patches sliceable along the anchor dimension.
        for key in ("pixel_values", "image_grid_thw"):
            tensor = output[key]
            if tensor.shape[0] % (b * t):
                raise ValueError(f"{key} cannot be divided into aligned observations")
            output[key] = tensor.reshape(b * t, -1, *tensor.shape[1:])
        output["anchor_valid"] = torch.stack([x["anchor_valid"] for x in samples])
        output["supervision"] = torch.stack([x["supervision"] for x in samples])
        output["denominator"] = (
            (output["anchor_valid"] & output["supervision"]).sum(1).float()
        )
        output["descriptions"] = [x["description"] for x in samples]
        return output


def slice_sequence_segment(
    batch: dict, start: int, end: int, device: torch.device
) -> dict:
    b, t = batch["anchor_valid"].shape
    output = {}
    for key, value in batch.items():
        if not isinstance(value, torch.Tensor):
            continue
        if key in {"anchor_valid", "supervision"}:
            value = value[:, start:end]
        elif key != "denominator":
            value = value.reshape(b, t, *value.shape[1:])[:, start:end].flatten(0, 1)
            if key in {"pixel_values", "image_grid_thw"}:
                value = value.flatten(0, 1)
        output[key] = value.to(device, non_blocking=True)
    return output


def data_metadata(config: dict) -> dict:
    root = Path(config["data"]["path"]) / "meta"
    files = [
        "info.json",
        "episodes.jsonl",
        "tasks.jsonl",
        "stats.json",
        "modality.json",
        "embodiment.json",
    ]
    hashes = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files
    }
    rows = [json.loads(x) for x in (root / "episodes.jsonl").read_text().splitlines()]
    return {
        "sha256": hashes,
        "episodes": rows,
        "camera_order": CAMERAS,
        "state_order": STATE_KEYS,
        "action_order": ACTION_KEYS,
        "modality": modality_dict(config["data"]["action_horizon"]),
    }


class PackedEpisodeSampler(Sampler):
    """Infinite exact rank shards; microbatches may cross episode epochs."""

    def __init__(self, size: int, seed: int, rank: int, world_size: int):
        if size <= 0 or world_size <= 0 or size % world_size:
            raise ValueError("Positive episode count must divide positive world size")
        if not 0 <= rank < world_size:
            raise ValueError("Rank must be in [0, world_size)")
        self.size, self.seed, self.rank, self.world_size = size, seed, rank, world_size

    def __iter__(self):
        return _PackedEpisodeIterator(self)

    def state_dict(self) -> dict:
        return {
            "size": self.size,
            "seed": self.seed,
            "rank": self.rank,
            "world_size": self.world_size,
        }

    def load_state_dict(self, state: dict) -> None:
        if state != self.state_dict():
            raise ValueError("Packed sampler identity changed on resume")


class _PackedEpisodeIterator:
    def __init__(self, sampler: PackedEpisodeSampler):
        self.sampler = sampler
        self.cursor = 0
        self.cached_epoch = -1
        self.indices = []

    def __iter__(self):
        return self

    def __next__(self) -> tuple[int, int]:
        count = self.sampler.size // self.sampler.world_size
        epoch, offset = divmod(self.cursor, count)
        if epoch != self.cached_epoch:
            self.indices = list(
                EpisodeSampler(
                    self.sampler.size,
                    self.sampler.seed,
                    epoch,
                    self.sampler.rank,
                    self.sampler.world_size,
                )
            )
            self.cached_epoch = epoch
        item = self.indices[offset]
        self.cursor += 1
        return item

    def state_dict(self) -> dict:
        return {"cursor": self.cursor}

    def load_state_dict(self, state: dict) -> None:
        cursor = state["cursor"]
        if type(cursor) is not int or cursor < 0:
            raise ValueError("Packed sampler cursor must be a nonnegative integer")
        self.cursor = cursor
        self.cached_epoch = -1


def dataset_settings(cfg) -> dict:
    """Resolve sequence data fields without importing a model implementation."""
    from omegaconf import OmegaConf

    return {
        "seed": cfg.actor.seed,
        "model": {
            "base_path": cfg.actor.model.model_path,
            "backbone_path": cfg.actor.model.backbone_model_path,
        },
        "data": {
            **OmegaConf.to_container(cfg.data.robottt, resolve=True),
            "path": cfg.data.train_data_paths,
            "video_backend": cfg.data.video_backend,
        },
    }


def build_gr00t_sequence_dataloader(cfg, world_size: int, rank: int):
    """Build full microbatches while checkpointing the consumed sample cursor."""
    from torchdata.stateful_dataloader import StatefulDataLoader

    mode = cfg.data.robottt.get("sampling_mode", "episode_sequence")
    if mode == "independent_h40":
        from .dataloader import build_gr00t_window_dataloader

        return build_gr00t_window_dataloader(cfg, world_size, rank)
    if mode == "sequence_windows":
        return build_gr00t_sequence_window_dataloader(cfg, world_size, rank)
    if mode != "episode_sequence":
        raise ValueError(f"Unknown sampling_mode: {mode}")

    settings = dataset_settings(cfg)
    processor, episode_loader, bundle = build_processor(settings)
    processor.train()
    dataset = Gr00tSequenceDataset(settings, processor, episode_loader)
    if len(dataset) != cfg.data.expected_episodes:
        raise ValueError(
            f"Expected {cfg.data.expected_episodes} episodes, found {len(dataset)}"
        )
    workers = cfg.data.num_workers
    kwargs = {"prefetch_factor": cfg.data.prefetch_factor} if workers else {}
    generator = torch.Generator().manual_seed(cfg.actor.seed + rank)
    loader = StatefulDataLoader(
        dataset,
        batch_size=cfg.actor.micro_batch_size,
        sampler=PackedEpisodeSampler(len(dataset), cfg.actor.seed, rank, world_size),
        collate_fn=Gr00tSequenceCollator(processor),
        num_workers=workers,
        generator=generator,
        drop_last=False,
        **kwargs,
    )
    return loader, {"data": data_metadata(settings), "processor": bundle}


# Copyright 2026 The RLinf Authors. SPDX-License-Identifier: Apache-2.0


class Gr00tSequenceWindowDataset(Gr00tSequenceDataset):
    """Index every complete sequence by its source episode row and start frame."""

    def __init__(self, config: dict, processor, loader):
        super().__init__(config, processor, loader)
        data = config["data"]
        if data.get("terminal_window_probability", 0.0) != 0.0:
            raise ValueError("sequence_windows requires terminal_window_probability=0")
        self.stride = data["stride"]
        self.max_anchors = data["max_anchors"]
        self.horizon = data["action_horizon"]
        if self.stride < 1 or self.max_anchors < 1 or not 1 <= self.horizon <= 40:
            raise ValueError(
                "Expected positive stride and anchor count and horizon in [1, 40], "
                f"found stride={self.stride}, max_anchors={self.max_anchors}, "
                f"action_horizon={self.horizon}"
            )
        self.span = (self.max_anchors - 1) * self.stride + self.horizon
        lengths = loader.episode_lengths
        for episode, length in zip(self.episode_ids, lengths, strict=True):
            if length < self.span:
                raise ValueError(
                    f"Episode {episode} has {length} frames, shorter than the complete "
                    f"sequence window span of {self.span}"
                )
        self.index = WindowIndex(lengths, self.span)
        self._parquet_cache = {}

    def __len__(self) -> int:
        return len(self.index)

    def describe(self, index: tuple[int, int]) -> dict:
        """Return the window identity, chronological anchors and augmentation seed."""
        epoch, flat = index
        row, start = self.index.locate(flat)
        start = int(start)
        stop = start + self.max_anchors * self.stride
        anchors = list(range(start, stop, self.stride))
        return {
            "epoch": epoch,
            "row": row,
            "episode": self.episode_ids[row],
            "window_index": flat,
            "start": start,
            "anchors": anchors,
            "valid": len(anchors),
            "terminal_aligned": bool(
                start + self.span == self.loader.episode_lengths[row]
            ),
            "augmentation_seed": sample_seed(self.config["seed"], epoch, flat, 2),
        }

    def __getitem__(self, index: tuple[int, int] | int) -> dict:
        """Read a complete window while decoding only its observation anchors."""
        from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
        from gr00t.data.embodiment_tags import EmbodimentTag

        if isinstance(index, int):
            index = (0, index)
        description = self.describe(index)
        row, episode_id = description["row"], description["episode"]
        start = description["start"]
        anchors = np.asarray(description["anchors"], dtype=np.int64)
        offsets = anchors - start
        modality = self.processor.modality_configs["new_embodiment"]
        with deterministic_augmentation(
            description["augmentation_seed"], self.processor
        ):
            if episode_id not in self._parquet_cache:
                length = self.loader.episode_lengths[row]
                episode = self.loader._load_parquet_data(episode_id).iloc[:length]
                if len(episode) != length:
                    raise ValueError("Metadata and parquet episode length differ")
                self._parquet_cache[episode_id] = episode
            window = (
                self._parquet_cache[episode_id]
                .iloc[start : start + self.span]
                .reset_index(drop=True)
                .copy()
            )
            videos = self.loader._load_video_data(episode_id, anchors)
            for camera, frames in videos.items():
                column = [None] * self.span
                for offset, frame in zip(offsets, frames, strict=True):
                    column[int(offset)] = frame
                window[f"video.{camera}"] = column

            steps = []
            for offset in offsets:
                content = extract_step_data(
                    window,
                    int(offset),
                    modality,
                    EmbodimentTag.NEW_EMBODIMENT,
                    allow_padding=False,
                )
                step = self.processor([{"content": content}])
                validate_action_supervision(step, self.horizon)
                steps.append(step)
        valid = torch.ones(self.max_anchors, dtype=torch.bool)
        return {
            "steps": steps,
            "anchor_valid": valid,
            "supervision": valid.clone(),
            "description": description,
        }


def build_gr00t_sequence_window_dataloader(cfg, world_size: int, rank: int):
    """Build full microbatches from the checkpointable global sequence stream."""
    from torchdata.stateful_dataloader import StatefulDataLoader

    settings = dataset_settings(cfg)
    processor, episode_loader, bundle = build_processor(settings)
    processor.train()
    episodes = len(episode_loader.episodes_metadata)
    if episodes != cfg.data.expected_episodes:
        raise ValueError(
            f"Expected {cfg.data.expected_episodes} episodes, found {episodes}"
        )
    dataset = Gr00tSequenceWindowDataset(settings, processor, episode_loader)
    workers = cfg.data.num_workers
    loader = StatefulDataLoader(
        dataset,
        batch_size=cfg.actor.micro_batch_size,
        sampler=WindowSampler(len(dataset), cfg.actor.seed, rank, world_size),
        collate_fn=Gr00tSequenceCollator(processor),
        num_workers=workers,
        generator=torch.Generator().manual_seed(cfg.actor.seed + rank),
        drop_last=False,
        **({"prefetch_factor": cfg.data.prefetch_factor} if workers else {}),
    )
    metadata = data_metadata(settings)
    metadata.update(
        sample_count=len(dataset),
        sample_unit="sequence_window",
        sampling_protocol={
            "mode": "sequence_windows",
            "version": 1,
            "span": dataset.span,
            "stride": dataset.stride,
            "max_anchors": dataset.max_anchors,
            "action_horizon": dataset.horizon,
            "shuffle": "global_window_permutation_per_epoch",
            "rank_sharding": "global_position_mod_world_size",
            "epoch_tail": "carry_into_next_microbatch",
            "augmentation_seed": ["seed", "epoch", "window_index", 2],
        },
    )
    return loader, {"data": metadata, "processor": bundle}


EpisodeDataset = Gr00tSequenceDataset
SequenceWindowDataset = Gr00tSequenceWindowDataset
SequenceCollator = Gr00tSequenceCollator
segment_batch = slice_sequence_segment
