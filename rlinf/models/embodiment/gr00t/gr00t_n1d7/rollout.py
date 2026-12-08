# Copyright 2026 The RLinf Authors. SPDX-License-Identifier: Apache-2.0
"""Compatibility alias for the canonical RoboTTT module."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module(
    "rlinf.models.embodiment.gr00t.gr00t_n1d7.ttt_rollout"
)
