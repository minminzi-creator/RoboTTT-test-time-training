# Copyright 2026 The RLinf Authors. SPDX-License-Identifier: Apache-2.0
"""Globally shuffled complete sequences with real action targets."""

import numpy as np
import torch

from . import sequence_dataset
from .window_sampling import WindowIndex, WindowSampler


class SequenceWindowDataset(sequence_dataset.EpisodeDataset):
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
            "augmentation_seed": sequence_dataset.sample_seed(
                self.config["seed"], epoch, flat, 2
            ),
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
        with sequence_dataset.deterministic_augmentation(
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
                sequence_dataset.validate_action_supervision(step, self.horizon)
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

    settings = sequence_dataset.dataset_settings(cfg)
    processor, episode_loader, bundle = sequence_dataset.build_processor(settings)
    processor.train()
    episodes = len(episode_loader.episodes_metadata)
    if episodes != cfg.data.expected_episodes:
        raise ValueError(
            f"Expected {cfg.data.expected_episodes} episodes, found {episodes}"
        )
    dataset = SequenceWindowDataset(settings, processor, episode_loader)
    workers = cfg.data.num_workers
    loader = StatefulDataLoader(
        dataset,
        batch_size=cfg.actor.micro_batch_size,
        sampler=WindowSampler(len(dataset), cfg.actor.seed, rank, world_size),
        collate_fn=sequence_dataset.SequenceCollator(processor),
        num_workers=workers,
        generator=torch.Generator().manual_seed(cfg.actor.seed + rank),
        drop_last=False,
        **({"prefetch_factor": cfg.data.prefetch_factor} if workers else {}),
    )
    metadata = sequence_dataset.data_metadata(settings)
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
