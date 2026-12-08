RoboTTT 结构迁移
================

本工作区整理已经验证的原生 GR00T N1.7 RoboTTT 实现。采样、归一化、
记忆更新、loss 权重、优化器调度和配置数值均保留原行为。

模块
----

* rlinf/data/datasets/gr00t/sequence.py：数据集、可恢复采样、processor、
  批次整理与序列分段。
* rlinf/data/datasets/gr00t/dataloader.py：独立窗口 SFT 数据加载。
* rlinf/data/datasets/gr00t/action_processing.py：动作裁剪策略。
* rlinf/models/embodiment/gr00t/gr00t_n1d7/ttt.py：快权重更新内核。
* 同模型包的 ttt_dit.py：DiT 集成、序列前向与 loss。
* ttt_rollout.py：推理调用间的记忆管理。
* rlinf/workers/sft/fsdp_robottt_sft_worker.py：FSDP 与分段反向传播。

配置与兼容
----------

规范训练配置为 examples/sft/config/robocasa365_bowlandcup_robottt_sft.yaml；
原生评测为 evaluations/robocasa365/robocasa365_bowlandcup_robottt_eval.yaml。
旧配置文件名继续可用。sequence_training 保持原路由语义。
复制的配置保留原路径和数值，新运行前须显式指定新的 results 目录。

旧 Python 导入路径指向同一份规范实现，参数成员名称和优化器顺序不变。
checkpoint_compat.py 与 refactor_manifest.json 只接受经过核验的原源码身份，
并校验迁移后的实现哈希。数据、processor、依赖、模型资产和训练协议的
严格检查保留。已有 checkpoint 不改写；未知源码或实现变化时拒绝迁移。

验证
----

CPU 测试覆盖采样和预取恢复、动作处理、推理状态与结构迁移。
独立进程对照检查前后向、Adam、RNG、快权重与原生 DiT 集成。
本次重构尚未运行分布式 GPU/FSDP 续训。
