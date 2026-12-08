RoboTTT structure migration
===========================

This workspace reorganizes the validated native GR00T N1.7 RoboTTT implementation.
Sampling, normalization, memory updates, loss weighting, optimizer schedules and
configuration values retain the original behavior.

Modules
-------

* rlinf/data/datasets/gr00t/sequence.py: datasets, resumable sampling, processor,
  collation and segmentation.
* rlinf/data/datasets/gr00t/dataloader.py: independent-window SFT loading.
* rlinf/data/datasets/gr00t/action_processing.py: action-only clipping policy.
* rlinf/models/embodiment/gr00t/gr00t_n1d7/ttt.py: fast-weight update kernels.
* ttt_dit.py in that model package: DiT integration, sequence forward and loss.
* ttt_rollout.py: inference memory ownership.
* rlinf/workers/sft/fsdp_robottt_sft_worker.py: FSDP and segmented backward.

Configuration and compatibility
-------------------------------

The canonical training config is
examples/sft/config/robocasa365_bowlandcup_robottt_sft.yaml.
The canonical native evaluation config is
evaluations/robocasa365/robocasa365_bowlandcup_robottt_eval.yaml.
Old filenames remain available. The sequence_training routing is unchanged.
Copied configs retain original values and paths; explicitly select a new results
directory before a new run.

Legacy Python module paths resolve to the canonical implementation. Parameter
attribute names and optimizer ordering are unchanged. checkpoint_compat.py and
refactor_manifest.json accept only the exact reviewed old source identity and
verify new implementation hashes. Data, processor, dependency, asset and training
protocol checks remain strict. Existing checkpoints are not rewritten. Unknown
source identities or changed guarded implementations are rejected.

Verification
------------

CPU tests cover sampling and prefetch restoration, action processing, inference
state, and structural checkpoint migration. Independent processes compare
forward/backward, Adam, RNG, fast memory and native DiT integration.
Distributed GPU/FSDP resume has not been exercised as part of this refactor.
