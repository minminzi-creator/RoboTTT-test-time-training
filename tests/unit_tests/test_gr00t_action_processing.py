# Copyright 2026 The RLinf Authors. SPDX-License-Identifier: Apache-2.0
"""Action-only clipping contracts using the real GR00T processor."""

import copy
import json

import numpy as np
import pytest

pytest.importorskip("gr00t.data.state_action.state_action_processor")
from gr00t.data.state_action.state_action_processor import StateActionProcessor

TAG = "new_embodiment"


def bundle():
    stats = {
        "min": [-2.0],
        "max": [2.0],
        "q01": [-0.5],
        "q99": [0.5],
        "mean": [0.0],
        "std": [1.0],
    }
    return {
        "modality_configs": {
            TAG: {
                "state": {"delta_indices": [0], "modality_keys": ["arm"]},
                "action": {"delta_indices": [0, 1], "modality_keys": ["arm"]},
            }
        },
        "statistics": {
            TAG: {
                "state": {"arm": copy.deepcopy(stats)},
                "action": {"arm": copy.deepcopy(stats)},
            }
        },
        "use_percentiles": True,
        "clip_outliers": True,
        "apply_sincos_state_encoding": False,
        "use_relative_action": False,
    }


def test_unclipped_actions_roundtrip_outside_percentiles_and_keep_state_clipping():
    from rlinf.data.datasets.gr00t_n1d7.action_processing import build_action_processor

    config = bundle()
    config["action_clip_outliers"] = False
    processor = build_action_processor(config)
    actions = {"arm": np.array([[-1.5], [1.5]], dtype=np.float32)}
    norm = processor.apply_action(actions, TAG)
    np.testing.assert_array_equal(norm["arm"], [[-3.0], [3.0]])
    np.testing.assert_allclose(
        processor.unapply_action(norm, TAG)["arm"], actions["arm"], rtol=0, atol=1e-6
    )
    np.testing.assert_array_equal(
        processor.apply_state({"arm": np.array([[3.0]], dtype=np.float32)}, TAG)["arm"],
        [[1.0]],
    )
    assert processor.clip_outliers is True


def test_legacy_bundle_keeps_exact_official_processor_behavior():
    from rlinf.data.datasets.gr00t_n1d7.action_processing import build_action_processor

    config = bundle()
    actual = build_action_processor(config)
    expected = StateActionProcessor(**config)
    assert type(actual) is StateActionProcessor
    actions = {"arm": np.array([[-1.5], [1.5]], dtype=np.float32)}
    for method in ("apply_action", "unapply_action"):
        np.testing.assert_array_equal(
            getattr(actual, method)(actions, TAG)["arm"],
            getattr(expected, method)(actions, TAG)["arm"],
        )
    assert "action_clip_outliers" not in config


def test_action_clipping_override_does_not_change_state_setting():
    from rlinf.data.datasets.gr00t_n1d7.action_processing import build_action_processor

    config = bundle()
    config.update(clip_outliers=False, action_clip_outliers=True)
    processor = build_action_processor(config)
    value = {"arm": np.array([[1.5]], dtype=np.float32)}
    np.testing.assert_array_equal(processor.apply_action(value, TAG)["arm"], [[1.0]])
    np.testing.assert_array_equal(processor.apply_state(value, TAG)["arm"], [[3.0]])


def test_bundle_restore_preserves_action_policy_and_rejects_override():
    from rlinf.data.datasets.gr00t_n1d7.action_processing import (
        build_action_processor,
        configure_action_clipping,
    )

    original = bundle()
    saved = configure_action_clipping(original, {"action_clip_outliers": False})
    assert "action_clip_outliers" not in original
    restored = configure_action_clipping(
        json.loads(json.dumps(saved)), {}, restoring=True
    )
    assert restored == saved
    processor = build_action_processor(restored)
    actions = {"arm": np.array([[-1.5], [1.5]], dtype=np.float32)}
    np.testing.assert_allclose(
        processor.unapply_action(processor.apply_action(actions, TAG), TAG)["arm"],
        actions["arm"],
        rtol=0,
        atol=1e-6,
    )
    with pytest.raises(ValueError, match="checkpoint"):
        configure_action_clipping(saved, {"action_clip_outliers": True}, restoring=True)
    with pytest.raises(ValueError, match="checkpoint"):
        configure_action_clipping(
            original, {"action_clip_outliers": False}, restoring=True
        )


@pytest.mark.parametrize("value", [None, 0, 1, "false"])
def test_action_clip_flag_requires_boolean(value):
    from rlinf.data.datasets.gr00t_n1d7.action_processing import build_action_processor

    config = bundle()
    config["action_clip_outliers"] = value
    with pytest.raises(TypeError, match="boolean"):
        build_action_processor(config)


def test_unclipped_mean_std_actions_preserve_outlying_values():
    from rlinf.data.datasets.gr00t_n1d7.action_processing import build_action_processor

    config = bundle()
    config["action_clip_outliers"] = False
    config["modality_configs"][TAG]["action"]["mean_std_embedding_keys"] = ["arm"]
    processor = build_action_processor(config)
    values = {"arm": np.array([[-4.0], [3.0]], dtype=np.float32)}
    np.testing.assert_allclose(
        processor.unapply_action(processor.apply_action(values, TAG), TAG)["arm"],
        values["arm"],
        atol=1e-6,
    )


@pytest.mark.parametrize("batched", [False, True])
def test_unclipped_relative_actions_decode_from_last_reference_state(batched):
    from rlinf.data.datasets.gr00t_n1d7.action_processing import build_action_processor

    config = bundle()
    config.update(action_clip_outliers=False, use_relative_action=True)
    config["modality_configs"][TAG]["action"]["action_configs"] = [
        {
            "rep": "RELATIVE",
            "type": "NON_EEF",
            "format": "DEFAULT",
            "state_key": "arm",
        }
    ]
    config["statistics"][TAG]["relative_action"] = copy.deepcopy(
        config["statistics"][TAG]["action"]
    )
    processor = build_action_processor(config)
    values = np.array([[-3.0], [3.0]], dtype=np.float32)
    state = np.array([[8.0], [10.0]], dtype=np.float32)
    expected = np.array([[4.0], [16.0]], dtype=np.float32)
    if batched:
        values = np.stack([values, values])
        state = np.stack([state, state + 10])
        expected = np.stack([expected, expected + 10])
    np.testing.assert_allclose(
        processor.unapply_action({"arm": values}, TAG, state={"arm": state})["arm"],
        expected,
        atol=1e-6,
    )


def test_common_processor_builder_restores_saved_policy(tmp_path, monkeypatch):
    import gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 as vendor

    from rlinf.data.datasets.gr00t_n1d7.sequence_dataset import build_processor

    class VendorProcessor:
        def __init__(self, **kwargs):
            assert "action_clip_outliers" not in kwargs
            self.received = kwargs

    monkeypatch.setattr(vendor, "Gr00tN1d7Processor", VendorProcessor)
    config = bundle()
    config["action_clip_outliers"] = False
    path = tmp_path / "processor_bundle.json"
    path.write_text(json.dumps(config))
    restored, loader, saved = build_processor(
        {"model": {"backbone_path": "/local/backbone"}}, str(path)
    )
    assert loader is None
    assert saved["action_clip_outliers"] is False
    assert restored.received["clip_outliers"] is True
    values = {"arm": np.array([[-1.5], [1.5]], dtype=np.float32)}
    actual = restored.state_action_processor
    np.testing.assert_allclose(
        actual.unapply_action(actual.apply_action(values, TAG), TAG)["arm"],
        values["arm"],
        rtol=0,
        atol=1e-6,
    )
    with pytest.raises(ValueError, match="checkpoint"):
        build_processor(
            {
                "model": {"backbone_path": "/local/backbone"},
                "data": {"action_clip_outliers": True},
            },
            str(path),
        )
