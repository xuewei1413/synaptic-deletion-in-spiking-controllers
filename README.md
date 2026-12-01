# Synaptic deletion in recurrent spiking controllers

Research code for *When Does Synaptic Deletion Change Behavior in Recurrent Spiking Controllers?*

## Source map

- `code/experiments_v2/`: shared controller, input encoder, and topology operations.
- `snn_mechanism_study/experiments/`: experimental implementations, including checkpoint comparisons, pathway interventions, state-difference prediction, and scoring.
- `snn_mechanism_study/tools/`: study utilities and checks.
- `snn_mechanism_study/docs/paper/`: figure scripts and read-only analyses of archived experiment outputs, including the sample A hidden-potential omission audit.

## Reproduce the results

Use Python 3.12. From the repository root, install the numerical environment with `python -m pip install numpy==1.26.4 gymnasium==1.2.2 matplotlib==3.10.8`. Do not run Python with assertions disabled: the replay commands compare simulated results with archived observations.

| Command | What it checks |
| --- | --- |
| `python reproduce.py history107` | Re-simulates all four Figure 2 branches from the saved neural and physical checkpoint; checks the first extra spike, actions, counts and environment trajectory. |
| `python reproduce.py histories` | Re-simulates 64 held-out pairs and checks all output counts and action sequences against archived truth. Add `--predict` to use the state-difference predictor instead of full-state dynamics. |
| `python reproduce.py early --full` | Re-simulates paired trajectories at the original checkpoints and tests the counts of unchanged successful, changed successful, and changed failed sequences. |
| `python reproduce.py scores` | Quick replay of both scoring tests. Add `--full` for all networks and initial conditions in samples A and B; compares termination step and outcome for each branch. |
| `python snn_mechanism_study/docs/paper/figures_python_en/render_all.py` | Renders five figures from their archived plotting inputs and panel specifications. Rendering is not an independent replay of every panel. |

`replay_inputs/networks.json` identifies the source of each of the 28 frozen networks. Each NPZ contains the signed weight matrix (row = target, column = source), adjacency, neuron types, and module labels. Each cohort has a full-precision encoder. Frozen protocols and selected experiment inputs, edit sets and reference records are under `snn_mechanism_study/`.

This is a replay release, not the full raw study archive. It does not yet provide a portable end-to-end rebuild of training, every intervention and predictor ablation, or the archived per-step omission audit. Do not interpret figure regeneration or the quick scoring test as verification of those results.
