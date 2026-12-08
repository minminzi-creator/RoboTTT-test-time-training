# Copyright 2026 The RLinf Authors. SPDX-License-Identifier: Apache-2.0
"""Portable action clipping policy with independent state normalization."""

import inspect
from copy import copy, deepcopy

import numpy as np
from gr00t.configs.data.embodiment_configs import ActionRepresentation
from gr00t.data.state_action.state_action_processor import StateActionProcessor
from gr00t.data.utils import unnormalize_values_meanstd

ACTION_CLIP_KEY = "action_clip_outliers"


def configure_action_clipping(
    bundle: dict, data_config: dict, *, restoring: bool = False
) -> dict:
    """Resolve a new policy or require the checkpoint's saved policy."""
    result = deepcopy(bundle)
    for values in (result, data_config):
        if ACTION_CLIP_KEY in values and type(values[ACTION_CLIP_KEY]) is not bool:
            raise TypeError("action_clip_outliers must be a boolean")
    if ACTION_CLIP_KEY in data_config:
        requested = data_config[ACTION_CLIP_KEY]
        if restoring and (
            ACTION_CLIP_KEY not in result or result[ACTION_CLIP_KEY] != requested
        ):
            raise ValueError(
                "action_clip_outliers conflicts with the checkpoint policy"
            )
        result[ACTION_CLIP_KEY] = requested
    return result


def build_action_processor(bundle: dict) -> StateActionProcessor:
    """Build state/action processing without loading images or a backbone.

    Missing action_clip_outliers retains the upstream processor exactly.
    Explicit values govern only action normalization and decoding.
    """
    bundle = configure_action_clipping(bundle, {})
    kwargs = {
        name: bundle[name]
        for name in inspect.signature(StateActionProcessor.__init__).parameters
        if name != "self" and name in bundle
    }
    if ACTION_CLIP_KEY not in bundle:
        return StateActionProcessor(**kwargs)
    return ActionClippingProcessor(
        **kwargs, action_clip_outliers=bundle[ACTION_CLIP_KEY]
    )


class ActionClippingProcessor(StateActionProcessor):
    """Keep the saved state policy while selecting action clipping separately."""

    def __init__(self, *, action_clip_outliers: bool, **kwargs):
        if type(action_clip_outliers) is not bool:
            raise TypeError("action_clip_outliers must be a boolean")
        self.action_clip_outliers = action_clip_outliers
        super().__init__(**kwargs)

    def apply_action(
        self, action: dict, embodiment_tag: str, state: dict | None = None
    ) -> dict:
        # A shallow view avoids mutating state normalization or concurrent calls.
        action_view = copy(self)
        action_view.clip_outliers = self.action_clip_outliers
        return StateActionProcessor.apply_action(
            action_view, action, embodiment_tag, state=state
        )

    def unapply_action(
        self, action: dict, embodiment_tag: str, state: dict | None = None
    ) -> dict:
        if self.action_clip_outliers:
            return super().unapply_action(action, embodiment_tag, state=state)

        config = self.modality_configs[embodiment_tag]["action"]
        outputs = {}
        mean_std_keys = config.mean_std_embedding_keys or ()
        for key in config.modality_keys:
            if key not in action:
                raise KeyError(f"Missing action group {key!r} for {embodiment_tag!r}")
            params = self.norm_params[embodiment_tag]["action"][key]
            if key in mean_std_keys:
                outputs[key] = unnormalize_values_meanstd(action[key], params)
            else:
                outputs[key] = (action[key] + 1.0) / 2.0 * (
                    params["max"] - params["min"]
                ) + params["min"]

        if config.action_configs is not None:
            for key, action_config in zip(
                config.modality_keys, config.action_configs, strict=True
            ):
                if (
                    action_config.rep != ActionRepresentation.RELATIVE
                    or not self.use_relative_action
                ):
                    continue
                state_key = action_config.state_key or key
                if state is None or state_key not in state:
                    raise ValueError(
                        f"Expected reference state {state_key!r} for relative action {key!r}"
                    )
                values = outputs[key]
                batched = values.ndim == 3
                if values.ndim not in (2, 3):
                    raise ValueError(
                        "Expected relative actions with shape [T,D] or [B,T,D]"
                    )
                references = state[state_key]
                if references.ndim == 2:
                    references = references[None, :]
                if not batched:
                    values = values[None, :]
                converted = [
                    self._convert_to_absolute_action(
                        action=value,
                        reference_state=reference[-1],
                        action_type=action_config.type,
                        action_format=action_config.format,
                    )
                    for reference, value in zip(references, values, strict=True)
                ]
                outputs[key] = np.stack(converted, axis=0) if batched else converted[0]
        return outputs
