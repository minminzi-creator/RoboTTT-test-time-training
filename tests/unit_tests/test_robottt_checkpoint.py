# Copyright 2026 The RLinf Authors. SPDX-License-Identifier: Apache-2.0
"""Source-identity compatibility for structural migrations."""

import hashlib
import importlib.util
import json
from copy import deepcopy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / "rlinf/models/embodiment/gr00t/gr00t_n1d7/checkpoint_compat.py"


def module():
    assert MODULE.is_file(), "Missing structural checkpoint compatibility module"
    spec = importlib.util.spec_from_file_location("checkpoint_compat_test", MODULE)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def fixture(tmp_path):
    api = module()
    (tmp_path / "new.py").write_text("unchanged algorithm")
    digest = hashlib.sha256((tmp_path / "new.py").read_bytes()).hexdigest()
    old = {
        "rlinf_commit": "old",
        "source_sha256": {"old.py": "oldhash"},
        "assets": {"a": 1},
    }
    manifest = {
        "format": "robottt_structure_migration_v1",
        "legacy_commit": "old",
        "legacy_source_sha256": old["source_sha256"],
        "prepared_from_commit": "new",
        "canonical_sources": ["new.py"],
        "guard_sha256": {"new.py": digest},
    }
    target = tmp_path / api.MANIFEST_PATH
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(manifest))
    current = deepcopy(old)
    current["rlinf_commit"] = "new"
    current["source_sha256"] = {
        "new.py": digest,
        api.MANIFEST_PATH: hashlib.sha256(target.read_bytes()).hexdigest(),
    }
    return api, old, current


def test_known_migration_preserves_nonstructural_metadata(tmp_path):
    api, old, new = fixture(tmp_path)
    previous = {
        "source": old,
        "protocol": {
            "effective_model": {
                "native_config": {"no_split_modules": ["NativeTTTBlock"]}
            }
        },
    }
    current = deepcopy(previous)
    current["source"] = new
    actual = api.normalize_resume_metadata(previous, current, tmp_path)
    assert actual["source"] == new
    assert actual["protocol"]["effective_model"]["native_config"][
        "no_split_modules"
    ] == ["TTTTransformerBlock"]
    assert previous["source"] == old
    new["assets"] = {"a": 999}
    actual = api.normalize_resume_metadata(previous, current, tmp_path)
    assert actual["source"]["assets"] == {"a": 1}


def test_changed_target_code_is_rejected(tmp_path):
    api, old, _ = fixture(tmp_path)
    (tmp_path / "new.py").write_text("changed algorithm")
    with pytest.raises(ValueError):
        api.validate_source_identity(old, tmp_path)


def test_unknown_legacy_hash_is_rejected(tmp_path):
    api, old, _ = fixture(tmp_path)
    old["source_sha256"]["old.py"] = "other"
    with pytest.raises(ValueError):
        api.validate_source_identity(old, tmp_path)


def test_target_metadata_cannot_hide_untracked_implementation(tmp_path):
    api, old, new = fixture(tmp_path)
    new["source_sha256"] = {}
    with pytest.raises(ValueError):
        api.normalize_resume_metadata({"source": old}, {"source": new}, tmp_path)


def test_source_path_escape_is_rejected(tmp_path):
    api = module()
    with pytest.raises(ValueError):
        api.validate_source_identity(
            {"source_sha256": {"../escape.py": "hash"}}, tmp_path
        )


def test_memory_report_binds_migrated_implementation(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "memory_report_test", ROOT / "evaluations/check_gr00t_native_memory.py"
    )
    reports = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reports)
    api, old, _ = fixture(tmp_path)
    (tmp_path / "old.py").write_text("legacy alias")
    for name in reports.EVAL_SOURCES:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("source")
    actor = tmp_path / "checkpoint/actor"
    weights = actor / "model_state_dict/full_weights.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"weights")
    (actor / "sequence_metadata.json").write_text(json.dumps({"source": old}))
    (actor / "processor_bundle.json").write_text("{}")
    (actor.parent / "_SUCCESS").write_text("{}")
    dependency = tmp_path / "dependency"
    (dependency / "gr00t").mkdir(parents=True)
    (dependency / "gr00t/model.py").write_text("dependency")
    config = {"dependency_path": str(dependency)}
    before = reports.report_identity(weights, config, tmp_path)
    (tmp_path / "new.py").write_text("different active algorithm")
    after = reports.report_identity(weights, config, tmp_path)
    assert before != after
    assert api.MANIFEST_PATH in before["source_sha256"]


def test_legacy_sequence_factory_is_the_canonical_native_factory():
    from rlinf.models.embodiment.gr00t.gr00t_n1d7 import build_sequence_model
    from rlinf.models.embodiment.gr00t.gr00t_n1d7.sft import build_model

    assert build_model is build_sequence_model


def test_reviewed_code_can_resume_after_a_new_git_commit(tmp_path):
    api, old, new = fixture(tmp_path)
    new["rlinf_commit"] = "published_commit_with_identical_guarded_sources"
    actual = api.normalize_resume_metadata({"source": old}, {"source": new}, tmp_path)
    assert actual["source"] == new


def test_legacy_commit_must_match_even_with_identical_hashes(tmp_path):
    api, old, _ = fixture(tmp_path)
    old["rlinf_commit"] = "unknown_commit"
    with pytest.raises(ValueError):
        api.validate_source_identity(old, tmp_path)


def test_changed_guard_only_implementation_is_rejected(tmp_path):
    api, old, _ = fixture(tmp_path)
    guarded = tmp_path / "entry.py"
    guarded.write_text("reviewed entry")
    path = tmp_path / api.MANIFEST_PATH
    manifest = json.loads(path.read_text())
    manifest["guard_sha256"]["entry.py"] = hashlib.sha256(
        guarded.read_bytes()
    ).hexdigest()
    path.write_text(json.dumps(manifest))
    guarded.write_text("changed entry")
    with pytest.raises(ValueError):
        api.validate_source_identity(old, tmp_path)
