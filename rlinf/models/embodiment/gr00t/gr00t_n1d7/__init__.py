# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf

from rlinf.utils.logging import get_logger


def get_model(cfg: DictConfig, torch_dtype=torch.bfloat16):
    if cfg.get("sequence_training", False):
        return build_sequence_model(cfg, torch_dtype)

    from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
    from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7
    from transformers import AutoConfig, AutoModel

    AutoConfig.register("Gr00tN1d7", Gr00tN1d7Config)
    AutoModel.register(Gr00tN1d7Config, Gr00tN1d7)

    logger = get_logger()
    logger.info(
        "Successfully registered custom architecture Gr00tN1d7, authentication passed!"
    )

    from rlinf.utils.patcher import Patcher

    Patcher.clear()
    Patcher.add_patch(
        "gr00t.data.embodiment_tags.EmbodimentTag",
        "rlinf.models.embodiment.gr00t.embodiment_tags.EmbodimentTag",
    )
    Patcher.apply()

    from gr00t.data.embodiment_tags import EmbodimentTag

    from rlinf.models.embodiment.gr00t.gr00t_n1d7.gr00t_action_model import (
        GR00T_N1_7_ForRLActionPrediction,
    )
    from rlinf.models.embodiment.gr00t.utils import replace_dropout_with_identity

    embodiment_tag_by_cfg = {
        "libero_sim": EmbodimentTag.LIBERO_SIM,  # N1.7 specific change
        "libero_panda": EmbodimentTag.LIBERO_PANDA,
        "libero_franka": EmbodimentTag.LIBERO_FRANKA,
        "isaaclab_franka": EmbodimentTag.ISAACLAB_FRANKA,
        "maniskill_widowx": EmbodimentTag.MANISKILL_WIDOWX,
        "robocasa_panda_omron": EmbodimentTag.ROBOCASA_PANDA_OMRON,
        "gr1": EmbodimentTag.GR1,
        "behavior_r1_pro": EmbodimentTag.BEHAVIOR_R1_PRO,
        "new_embodiment": EmbodimentTag.NEW_EMBODIMENT,
        "so101": EmbodimentTag.NEW_EMBODIMENT,
        "so100": EmbodimentTag.NEW_EMBODIMENT,
    }
    emb_tag = embodiment_tag_by_cfg.get(cfg.embodiment_tag)
    if emb_tag is None:
        raise ValueError(
            f"Invalid or unsupported embodiment tag: {cfg.embodiment_tag}. "
            f"Supported tags are: {list(embodiment_tag_by_cfg.keys())}."
        )

    model_path = Path(cfg.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model path does not exist: {model_path}")

    config = Gr00tN1d7Config.from_pretrained(str(model_path))
    _action_dim = cfg.get("action_dim")
    if _action_dim is not None:
        config.action_dim = _action_dim

    backbone_model_path = OmegaConf.select(cfg, "backbone_model_path", default=None)

    model = GR00T_N1_7_ForRLActionPrediction.from_pretrained(
        config=config,
        local_model_path=str(model_path),
        pretrained_model_name_or_path=str(model_path),
        backbone_model_path=backbone_model_path,
        torch_dtype=torch_dtype,
        embodiment_tag=emb_tag,
        denoising_steps=cfg.denoising_steps,
        output_action_chunks=cfg.num_action_chunks,
        obs_converter_type=cfg.obs_converter_type,
        rl_head_config=cfg.rl_head_config,
    )

    model.to(torch_dtype)
    if cfg.rl_head_config.add_value_head and hasattr(model.action_head, "value_head"):
        model.action_head.value_head._init_weights()

    if cfg.rl_head_config.disable_dropout:
        replace_dropout_with_identity(model)

    return model


def build_sequence_model(cfg, torch_dtype=torch.float32):
    """Load native GR00T weights strictly; keep original parameter names."""
    import json
    import subprocess
    from pathlib import Path

    import gr00t
    from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
    from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7
    from safetensors.torch import load_file

    from rlinf.models.embodiment.base_policy import ForwardType
    from rlinf.models.embodiment.gr00t.gr00t_n1d7.gr00t_action_model import (
        redirect_qwen3_backbone_to_local,
    )

    from .ttt_dit import native_sequence_forward, sequence_no_split_modules

    if torch_dtype != torch.float32:
        raise ValueError("Native sequence SFT requires FP32 master parameters")
    dependency = Path(gr00t.__file__).resolve().parent.parent
    if dependency != Path(cfg.dependency_path).resolve():
        raise ValueError(
            f"Expected GR00T dependency at {cfg.dependency_path}, loaded {dependency}"
        )
    commit = subprocess.check_output(
        ["git", "-C", str(dependency), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != cfg.dependency_commit:
        raise ValueError(f"Expected GR00T commit {cfg.dependency_commit}, got {commit}")
    subprocess.run(
        ["git", "-C", str(dependency), "diff", "--quiet", "HEAD"], check=True
    )

    class NativeSequencePolicy(Gr00tN1d7):
        _no_split_modules = sequence_no_split_modules(
            cfg.gradient_checkpointing, cfg.rl_head_config.use_ttt
        )

        def forward(
            self, forward_type=ForwardType.SFT, data=None, memory=None, **kwargs
        ):
            return native_sequence_forward(self, forward_type, data, memory)

        def predict_with_memory(self, data, memory=None, **kwargs):
            from .ttt_dit import ttt_predict_actions

            return ttt_predict_actions(self, data, memory, **kwargs)

    root = Path(cfg.model_path)
    config = Gr00tN1d7Config.from_pretrained(root, local_files_only=True)
    if config.action_horizon != 40 or config.max_action_dim != 132:
        raise ValueError("Expected native H40, 132-dimensional padded action head")
    config.load_bf16 = False
    config.backbone_trainable_params_fp32 = True
    config.no_split_modules = NativeSequencePolicy._no_split_modules
    config._no_split_modules = NativeSequencePolicy._no_split_modules
    # Eager construction leaves the native Beta sampler on real CPU tensors.
    with redirect_qwen3_backbone_to_local(config.model_name, cfg.backbone_model_path):
        model = NativeSequencePolicy(
            config, transformers_loading_kwargs={"local_files_only": True}
        )
    index = json.loads((root / "model.safetensors.index.json").read_text())
    weights = {}
    for name in sorted(set(index["weight_map"].values())):
        shard = load_file(str(root / name), device="cpu")
        if weights.keys() & shard.keys():
            raise ValueError("Duplicate tensor names in base checkpoint shards")
        weights.update(shard)
    model.load_state_dict(weights, strict=True)
    del weights
    model.float()
    if cfg.rl_head_config.use_ttt or cfg.rl_head_config.ttt.num_register_tokens:
        from .ttt_dit import install_ttt

        # New CPU parameter initialization must not consume native training RNG.
        with torch.random.fork_rng(devices=[]):
            install_ttt(model, cfg)
    if cfg.rl_head_config.disable_dropout:
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
    if cfg.gradient_checkpointing:
        from functools import partial

        from gr00t.model.modules.dit import BasicTransformerBlock
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
            CheckpointImpl,
            apply_activation_checkpointing,
            checkpoint_wrapper,
        )

        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        apply_activation_checkpointing(
            model.action_head,
            checkpoint_wrapper_fn=partial(
                checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT
            ),
            check_fn=lambda module: isinstance(module, BasicTransformerBlock),
        )
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise TypeError("Native sequence SFT master parameters must all be FP32")
    return model
