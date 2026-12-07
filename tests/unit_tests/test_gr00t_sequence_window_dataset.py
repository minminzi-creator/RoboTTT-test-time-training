# Copyright 2026 The RLinf Authors. SPDX-License-Identifier: Apache-2.0
"""CPU coverage for shuffled complete GR00T sequence windows."""

import json
import random
import sys
from collections import Counter
from itertools import islice
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rlinf.data.datasets.gr00t_n1d7 import sequence_dataset
from rlinf.data.datasets.gr00t_n1d7.window_sampling import WindowSampler


def _settings(**overrides):
    return {
        "seed": 42,
        "data": {
            "sampling_mode": "sequence_windows",
            "stride": 16,
            "max_anchors": 32,
            "action_horizon": 16,
            **overrides,
        },
    }


def _source(lengths):
    return SimpleNamespace(
        episode_lengths=lengths,
        episodes_metadata=[
            {"episode_index": episode, "length": length}
            for episode, length in zip((101, 203, 307), lengths, strict=False)
        ],
    )


def _sequence_windows(lengths, **overrides):
    from rlinf.data.datasets.gr00t_n1d7.sequence_window_dataset import (
        SequenceWindowDataset,
    )

    return SequenceWindowDataset(_settings(**overrides), None, _source(lengths))


def test_sequence_windows_builder_enumerates_complete_windows(monkeypatch, tmp_path):
    pytest.importorskip("torchdata.stateful_dataloader")
    omegaconf = pytest.importorskip("omegaconf")
    source = _source([512, 516])
    meta = tmp_path / "meta"
    meta.mkdir()
    for name in ("info", "stats", "modality", "embodiment"):
        (meta / f"{name}.json").write_text("{}")
    (meta / "tasks.jsonl").write_text("{}\n")
    (meta / "episodes.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in source.episodes_metadata)
    )
    processor = _SyntheticProcessor()
    monkeypatch.setattr(
        sequence_dataset, "build_processor", lambda _: (processor, source, {})
    )
    cfg = omegaconf.OmegaConf.create(
        {
            "data": {
                "robottt": _settings()["data"],
                "train_data_paths": str(tmp_path),
                "video_backend": "torchcodec",
                "expected_episodes": 2,
                "num_workers": 0,
            },
            "actor": {
                "seed": 42,
                "micro_batch_size": 16,
                "model": {"model_path": "", "backbone_model_path": ""},
            },
        }
    )
    loader, metadata = sequence_dataset.build_gr00t_sequence_dataloader(cfg, 8, 0)
    data = metadata["data"]
    assert data["sample_count"] == len(loader.dataset) == 6
    assert data["sample_unit"] == "sequence_window"
    assert data["sampling_protocol"]["mode"] == "sequence_windows"
    assert data["sampling_protocol"]["span"] == 512

    descriptions = [loader.dataset.describe((3, flat)) for flat in range(6)]
    assert [(d["row"], d["episode"], d["anchors"][0]) for d in descriptions] == [
        (0, 101, 0),
        (1, 203, 0),
        (1, 203, 1),
        (1, 203, 2),
        (1, 203, 3),
        (1, 203, 4),
    ]
    assert [d["terminal_aligned"] for d in descriptions] == [
        True,
        False,
        False,
        False,
        False,
        True,
    ]
    for flat, description in enumerate(descriptions):
        start = description["anchors"][0]
        assert description["anchors"] == list(range(start, start + 512, 16))
        assert description["start"] == start
        assert description["valid"] == 32
        assert description["epoch"] == 3
        assert description["window_index"] == flat
        assert description["augmentation_seed"] == sequence_dataset.sample_seed(
            42, 3, flat, 2
        )


@pytest.mark.parametrize(
    ("lengths", "overrides", "message"),
    [
        ([512, 511], {}, "512"),
        ([512], {"terminal_window_probability": 0.25}, "terminal_window_probability"),
    ],
)
def test_sequence_windows_reject_invalid_source(lengths, overrides, message):
    with pytest.raises(ValueError, match=message):
        _sequence_windows(lengths, **overrides)


def test_sequence_windows_cover_full_epochs_across_eight_ranks():
    dataset = _sequence_windows([512, 513, 639])
    assert len(dataset) == 131
    streams = [iter(WindowSampler(len(dataset), 42, rank, 8)) for rank in range(8)]
    global_stream = [
        dataset.describe(next(stream)) for _ in range(32 + 16) for stream in streams
    ]
    orders = []
    for epoch in range(2):
        descriptions = [d for d in global_stream if d["epoch"] == epoch]
        orders.append([d["window_index"] for d in descriptions])
        assert Counter(orders[-1]) == Counter(range(131))
        assert Counter((d["row"], d["anchors"][0]) for d in descriptions) == Counter(
            [(0, 0), (1, 0), (1, 1)] + [(2, start) for start in range(128)]
        )
    assert orders[0] != orders[1]


class _SyntheticProcessor:
    def train(self):
        pass

    @staticmethod
    def collator(steps):
        return {
            "inputs": {
                "anchor": torch.tensor(steps),
                "pixel_values": torch.zeros(len(steps), 1),
                "image_grid_thw": torch.ones(len(steps), 3, dtype=torch.long),
            }
        }


class _ArrayEpisodeSource:
    """Small native-shaped SDK boundary fixture with visible frame identities."""

    def __init__(self):
        import pandas as pd
        from gr00t.data.types import ModalityConfig

        self.episode_lengths = [512, 516]
        self.episodes_metadata = _source(self.episode_lengths).episodes_metadata
        self.modality_configs = {
            "video": ModalityConfig(delta_indices=[0], modality_keys=["left", "right"]),
            "state": ModalityConfig(delta_indices=[0], modality_keys=["position"]),
            "action": ModalityConfig(
                delta_indices=list(range(16)), modality_keys=["command"]
            ),
            "language": ModalityConfig(delta_indices=[0], modality_keys=["task"]),
        }
        self.tables = {}
        for meta in self.episodes_metadata:
            episode, length = meta["episode_index"], meta["length"]
            self.tables[episode] = pd.DataFrame(
                {
                    "state.position": [
                        np.array([episode, frame], dtype=np.float32)
                        for frame in range(length)
                    ],
                    "action.command": [
                        np.full(12, episode * 1000 + frame, dtype=np.float32)
                        for frame in range(length)
                    ],
                    "language.task": [f"episode {episode}"] * length,
                }
            )
        self.parquet_requests = []
        self.video_requests = []
        self.full_reads = 0

    def _load_parquet_data(self, episode):
        self.parquet_requests.append(episode)
        return self.tables[episode]

    def _load_video_data(self, episode, indices):
        self.video_requests.append((episode, indices.tolist()))
        return {
            camera: np.stack(
                [
                    np.full(
                        (2, 3, 3),
                        (episode + int(frame) + camera_index) % 256,
                        dtype=np.uint8,
                    )
                    for frame in indices
                ]
            )
            for camera_index, camera in enumerate(("left", "right"))
        }

    def __getitem__(self, row):
        self.full_reads += 1
        episode = self.episodes_metadata[row]["episode_index"]
        data = self._load_parquet_data(episode).copy()
        for camera, frames in self._load_video_data(
            episode, np.arange(len(data))
        ).items():
            data[f"video.{camera}"] = list(frames)
        return data


class _ArrayProcessor:
    train_image_transform = None

    def __init__(self, modality_configs):
        self.modality_configs = {"new_embodiment": modality_configs}

    def __call__(self, messages):
        content = messages[0]["content"]
        action = torch.zeros(40, 132)
        action[:16, :12] = torch.from_numpy(content.actions["command"])
        mask = torch.zeros_like(action, dtype=torch.bool)
        mask[:16, :12] = True
        return {
            "action": action,
            "action_mask": mask,
            "state": torch.from_numpy(content.states["position"]),
            "images": torch.from_numpy(
                np.stack([content.images[c][0] for c in ("left", "right")])
            ),
            "augmentation": torch.tensor(
                [random.random(), np.random.random(), torch.rand(()).item()]
            ),
            "text": content.text,
            "pixel_values": torch.zeros(1),
            "image_grid_thw": torch.ones(3, dtype=torch.long),
        }

    @staticmethod
    def collator(steps):
        return {
            "inputs": {
                key: torch.stack([step[key] for step in steps])
                for key, value in steps[0].items()
                if isinstance(value, torch.Tensor)
            }
        }


def _array_dataset():
    pytest.importorskip("gr00t.data.dataset.sharded_single_step_dataset")
    from rlinf.data.datasets.gr00t_n1d7.sequence_window_dataset import (
        SequenceWindowDataset,
    )

    source = _ArrayEpisodeSource()
    return SequenceWindowDataset(
        _settings(), _ArrayProcessor(source.modality_configs), source
    )


def _assert_samples_equal(actual, reference):
    assert actual["description"] == reference["description"]
    assert torch.equal(actual["anchor_valid"], reference["anchor_valid"])
    assert torch.equal(actual["supervision"], reference["supervision"])
    for actual_step, reference_step in zip(
        actual["steps"], reference["steps"], strict=True
    ):
        assert actual_step.keys() == reference_step.keys()
        for key, value in actual_step.items():
            if isinstance(value, torch.Tensor):
                assert torch.equal(value, reference_step[key]), key
            else:
                assert value == reference_step[key], key


def test_sequence_windows_decode_the_resolved_episode_row():
    dataset = _array_dataset()
    source = dataset.loader
    sample = dataset[(0, 5)]
    assert source.full_reads == 0
    assert source.parquet_requests == [203]
    assert source.video_requests == [(203, list(range(4, 516, 16)))]
    assert sample["steps"][0]["state"].tolist() == [[203, 4]]
    assert sample["steps"][-1]["state"].tolist() == [[203, 500]]
    assert sample["steps"][0]["action"][0, :12].tolist() == [203004] * 12
    assert sample["steps"][-1]["action"][15, :12].tolist() == [203515] * 12
    assert sample["anchor_valid"].tolist() == [True] * 32
    assert sample["supervision"].tolist() == [True] * 32


@pytest.mark.parametrize("flat", [0, 2, 5])
def test_sparse_sequence_matches_full_episode_on_cold_and_warm_cache(flat):
    dataset = _array_dataset()
    reference = sequence_dataset.EpisodeDataset.__getitem__(dataset, (3, flat))
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    first = dataset[(3, flat)]
    second = dataset[(3, flat)]
    _assert_samples_equal(first, reference)
    _assert_samples_equal(second, reference)
    assert random.getstate() == python_state
    assert np.array_equal(np.random.get_state()[1], numpy_state[1])
    assert np.random.get_state()[2:] == numpy_state[2:]
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert not torch.equal(
        first["steps"][0]["augmentation"], first["steps"][1]["augmentation"]
    )


def test_sparse_sequence_reuses_parquet_without_mutating_cached_frames():
    dataset = _array_dataset()
    source = dataset.loader
    original_columns = source.tables[203].columns.tolist()
    original_actions = np.stack(source.tables[203]["action.command"]).copy()
    dataset[(0, 1)]
    dataset[(0, 5)]
    dataset[(1, 2)]
    assert source.parquet_requests == [203]
    assert source.full_reads == 0
    assert source.tables[203].columns.tolist() == original_columns
    assert np.array_equal(
        np.stack(source.tables[203]["action.command"]), original_actions
    )
    assert source.video_requests == [
        (203, list(range(0, 512, 16))),
        (203, list(range(4, 516, 16))),
        (203, list(range(1, 513, 16))),
    ]


def test_sparse_sequence_rejects_truncated_parquet():
    dataset = _array_dataset()
    dataset.loader.tables[203] = dataset.loader.tables[203].iloc[:-1]
    with pytest.raises(ValueError, match="[Ll]ength"):
        dataset[(0, 5)]


@pytest.mark.parametrize("workers", [0, 2])
def test_sparse_sequence_processed_batches_resume_with_prefetch(workers):
    torchdata = pytest.importorskip("torchdata.stateful_dataloader")

    def build_loader():
        dataset = _array_dataset()
        return torchdata.StatefulDataLoader(
            dataset,
            batch_size=1,
            sampler=WindowSampler(len(dataset), 42, 0, 16),
            collate_fn=sequence_dataset.SequenceCollator(dataset.processor),
            num_workers=workers,
            generator=torch.Generator().manual_seed(42),
            **({"prefetch_factor": 1} if workers else {}),
        )

    loader = build_loader()
    stream = iter(loader)
    next(stream)
    state = loader.state_dict()
    expected = list(islice(stream, 2))
    resumed = build_loader()
    resumed.load_state_dict(state)
    for actual, reference in zip(islice(iter(resumed), 2), expected, strict=True):
        assert actual.keys() == reference.keys()
        for key, value in actual.items():
            if isinstance(value, torch.Tensor):
                assert torch.equal(value, reference[key]), key
            else:
                assert value == reference[key], key


def test_sparse_sequence_prefetch_preserves_processed_batches():
    torchdata = pytest.importorskip("torchdata.stateful_dataloader")

    def batches(workers):
        dataset = _array_dataset()
        loader = torchdata.StatefulDataLoader(
            dataset,
            batch_size=2,
            sampler=WindowSampler(len(dataset), 42, 0, 8),
            collate_fn=sequence_dataset.SequenceCollator(dataset.processor),
            num_workers=workers,
            generator=torch.Generator().manual_seed(42),
            **({"prefetch_factor": 1} if workers else {}),
        )
        return list(islice(iter(loader), 2))

    for actual, reference in zip(batches(2), batches(0), strict=True):
        assert actual["descriptions"] == reference["descriptions"]
        for key, value in actual.items():
            if isinstance(value, torch.Tensor):
                assert torch.equal(value, reference[key]), key


def test_sparse_sequence_reads_only_anchors_without_optional_sdk(monkeypatch):
    from rlinf.data.datasets.gr00t_n1d7.sequence_window_dataset import (
        SequenceWindowDataset,
    )

    def extract_step_data(frame, anchor, modality, tag, *, allow_padding):
        assert not allow_padding
        return SimpleNamespace(
            actions={
                "command": np.stack(frame["action.command"].iloc[anchor : anchor + 16])
            },
            states={"position": np.stack([frame["state.position"].iloc[anchor]])},
            images={
                camera: [frame[f"video.{camera}"].iloc[anchor]]
                for camera in ("left", "right")
            },
            text=frame["language.task"].iloc[anchor],
        )

    monkeypatch.setitem(
        sys.modules,
        "gr00t.data.types",
        SimpleNamespace(ModalityConfig=lambda **kwargs: SimpleNamespace(**kwargs)),
    )
    monkeypatch.setitem(
        sys.modules,
        "gr00t.data.dataset.sharded_single_step_dataset",
        SimpleNamespace(extract_step_data=extract_step_data),
    )
    monkeypatch.setitem(
        sys.modules,
        "gr00t.data.embodiment_tags",
        SimpleNamespace(EmbodimentTag=SimpleNamespace(NEW_EMBODIMENT="new_embodiment")),
    )
    source = _ArrayEpisodeSource()
    dataset = SequenceWindowDataset(
        _settings(), _ArrayProcessor(source.modality_configs), source
    )
    terminal = dataset[(0, 5)]
    shifted = dataset[(0, 2)]
    repeated = dataset[(0, 5)]
    assert source.full_reads == 0
    assert source.parquet_requests == [203]
    assert source.video_requests == [
        (203, list(range(4, 516, 16))),
        (203, list(range(1, 513, 16))),
        (203, list(range(4, 516, 16))),
    ]
    assert terminal["steps"][0]["state"].tolist() == [[203, 4]]
    assert terminal["steps"][-1]["action"][15, :12].tolist() == [203515] * 12
    assert shifted["steps"][0]["action"][0, :12].tolist() == [203001] * 12
    assert not any(column.startswith("video.") for column in source.tables[203])
    _assert_samples_equal(terminal, repeated)


class _SyntheticPayloadDataset(torch.utils.data.Dataset):
    """Use production window identities with a processor-free payload."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        description = self.dataset.describe(index)
        valid = torch.ones(description["valid"], dtype=torch.bool)
        return {
            "steps": description["anchors"],
            "anchor_valid": valid,
            "supervision": valid.clone(),
            "description": description,
        }


def test_sequence_windows_restore_consumed_microbatch_with_prefetch():
    torchdata = pytest.importorskip("torchdata.stateful_dataloader")
    dataset = _SyntheticPayloadDataset(_sequence_windows([512, 513, 639]))

    def build_loader():
        return torchdata.StatefulDataLoader(
            dataset,
            batch_size=16,
            sampler=WindowSampler(len(dataset), 42, 0, 8),
            collate_fn=sequence_dataset.SequenceCollator(_SyntheticProcessor()),
            num_workers=2,
            prefetch_factor=1,
        )

    loader = build_loader()
    stream = iter(loader)
    assert {d["epoch"] for d in next(stream)["descriptions"]} == {0}
    state = loader.state_dict()
    expected = list(islice(stream, 2))
    assert {d["epoch"] for d in expected[0]["descriptions"]} == {0, 1}

    resumed = build_loader()
    resumed.load_state_dict(state)
    for actual, reference in zip(islice(iter(resumed), 2), expected, strict=True):
        assert len(actual["descriptions"]) == 16
        assert actual["descriptions"] == reference["descriptions"]
        assert torch.equal(actual["anchor"], reference["anchor"])
        assert actual["anchor_valid"].all()
        assert actual["supervision"].all()
        assert actual["denominator"].tolist() == [32] * 16
