# Copyright 2026 The RLinf Authors. SPDX-License-Identifier: Apache-2.0
"""Validate explicitly reviewed source-identity migrations."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

MANIFEST_PATH = "rlinf/models/embodiment/gr00t/gr00t_n1d7/refactor_manifest.json"


def _hashes_match(hashes: dict, repo: Path) -> bool:
    repo = repo.resolve()
    for name, expected in hashes.items():
        path = (repo / name).resolve()
        if Path(name).is_absolute() or not path.is_relative_to(repo):
            raise ValueError(f"Invalid training source: {name}")
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected
        ):
            return False
    return True


def _migration(source: dict, repo: Path) -> dict | None:
    path = repo / MANIFEST_PATH
    if not path.is_file():
        return None
    manifest = json.loads(path.read_text())
    if (
        manifest.get("format") != "robottt_structure_migration_v1"
        or source.get("rlinf_commit") != manifest.get("legacy_commit")
        or source.get("source_sha256") != manifest.get("legacy_source_sha256")
    ):
        return None
    if not _hashes_match(manifest["guard_sha256"], repo):
        raise ValueError("Refactor implementation differs from the reviewed migration")
    return manifest


def validate_source_identity(source: dict, repo: Path) -> bool:
    """Validate exact saved sources or one reviewed structural migration.

    Returns True only when the legacy structural migration was used.
    """
    repo = Path(repo)
    if _hashes_match(source["source_sha256"], repo):
        return False
    if _migration(source, repo) is not None:
        return True
    raise ValueError("Training source changed and has no reviewed structural migration")


def normalize_resume_metadata(previous: dict, current: dict, repo: Path) -> dict:
    """Normalize only reviewed source locations and renamed FSDP class labels."""
    repo = Path(repo)
    result = deepcopy(previous)
    if previous["source"] == current["source"]:
        return result
    manifest = _migration(previous["source"], repo)
    if manifest is None:
        return result
    expected = {}
    for name in manifest["canonical_sources"]:
        if name not in manifest["guard_sha256"]:
            raise ValueError(f"Canonical source is not guarded: {name}")
        expected[name] = manifest["guard_sha256"][name]
    expected[MANIFEST_PATH] = hashlib.sha256(
        (repo / MANIFEST_PATH).read_bytes()
    ).hexdigest()
    source = current["source"]
    # Publishing changes the Git commit, not the reviewed implementation hashes.
    if source["source_sha256"] != expected:
        raise ValueError("Current source metadata does not match reviewed refactor")
    result["source"]["source_sha256"] = deepcopy(expected)
    result["source"]["rlinf_commit"] = source["rlinf_commit"]
    native = (
        result.get("protocol", {}).get("effective_model", {}).get("native_config", {})
    )
    for key in ("no_split_modules", "_no_split_modules"):
        if key in native:
            native[key] = [
                "TTTTransformerBlock" if item == "NativeTTTBlock" else item
                for item in native[key]
            ]
    return result
