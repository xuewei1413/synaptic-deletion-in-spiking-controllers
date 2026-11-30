# Synaptic deletion in recurrent spiking controllers

Research code for *When Does Synaptic Deletion Change Behavior in Recurrent Spiking Controllers?*

## Source map

- `code/experiments_v2/`: shared controller, input encoder, and topology operations.
- `snn_mechanism_study/experiments/`: experimental implementations, including checkpoint comparisons, pathway interventions, state-difference prediction, and scoring.
- `snn_mechanism_study/tools/`: study utilities and checks.
- `snn_mechanism_study/docs/paper/`: figure scripts and read-only analyses of archived experiment outputs, including the sample A hidden-potential omission audit.

This release contains source code, not the manuscript, frozen protocol documents, trained network files, checkpoints, or raw simulation trajectories. Scripts that read those inputs require the corresponding study archive; cloning this repository alone does not regenerate the published numbers. Paths retain the layout of the experiment workspace.
