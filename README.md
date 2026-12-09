# A Relational Code for Objects in Primate Frontal Cortex

This repository contains the code and points to the data behind the paper
["A Relational Code for Objects in Primate Frontal Cortex"](https://doi.org/10.64898/2026.10.17.759839)
(Watters et al., 2026, bioRxiv). The paper uses neurophysiology data
recorded in the frontal cortex (DMFC and FEF) of two monkeys, Monkey P (`Perle`)
and Monkey E (`Elgar`), while they performed a multi-object working memory task.
It also tests computational models against that data.

Use this repository to reproduce the paper's figures, or as a starting point for
working with the data yourself.

![Trials of the task, replayed from the recorded data](data_exploration/task_visualization/gifs/Perle_2022-06-11_trials_251_401_349_1156_402_465.gif)

*Six trials, replayed from the recorded data (Monkey P, 2022-06-11, trials 251, 401,
349, 1156, 402 and 465). Each trial: fixation, two objects shown, a delay with the objects hidden, a cue identifying
one object, then the monkey's saccade to where it remembers that object. The
green cross is the monkey's gaze.*

**See and hear the neurons:** [this video](https://www.youtube.com/shorts/UOXXZGnV6HQ)
replays the same trials with three neurons recorded during them (Monkey P, neurons 105,
119 and 142). Each neuron's spikes are drawn on screen and played as clicks, so turn the
sound on.

## Repository layout

| Directory | Contents |
|---|---|
| `figures/` | One directory per figure, with Jupyter notebooks that make each panel |
| `behavior_processing/` | Builds the trial table `ring.csv` from the DANDI behavior files |
| `phys_processing/` | Bins spikes per trial from the DANDI spike-sorting files |
| `data_exploration/` | Trial replays, PSTHs and unit summary plots for exploring the data |
| `cache/` | Data and intermediate results. Not in git; see below |
| `download_dandi_data.py` | Downloads the data from DANDI |

## Documentation

| File | What it documents |
|---|---|
| `README.md` (this file) | System requirements, installation, demo, data download, cache building, and how to reproduce each figure |
| `requirements.txt` | Python dependencies with minimum versions |
| `requirements_tested.txt` | The exact dependency versions the installation and demo were tested with |
| `LICENSE` | MIT License |
| `behavior_processing/README.md` | How the trial table `ring.csv` is built, and its columns |
| `phys_processing/README.md` | How spikes are binned per trial (`spike_counts.py`) |
| `data_exploration/README.md` | The data exploration tools: trial replays, PSTHs, unit summary plots |
| `data_exploration/task_visualization/README.md` | Rendering trials as images, gifs and videos |
| `figures/FORMATTING.md` | Formatting conventions shared by all figure notebooks |
| `figures/figure_3/efficient_coding/README.md` | The titration analysis in Figure 3 |
| `figures/supp_figure_2/README.md` | Supplementary Figure 2, results split by task phase |
| `figures/supp_figure_9/README.md` | Supplementary Figure 9, results over single units only |
| `figures/supp_figure_10/README.md` | Supplementary Figure 10, the trials behind the PSTH prototypes |

Scripts and library modules also have docstrings, and every notebook describes
its steps in its own cells.

## 1. System requirements

- **Operating system:** tested on macOS 15.7 (Sequoia). The code is pure Python
  with no compiled components of its own, so it should also run on Linux and
  Windows, but we have not tested those.
- **Programming language:** Python. Tested with Python 3.12.
- **Software dependencies:** listed in `requirements.txt` (minimum versions) and
  `requirements_tested.txt` (the exact versions we tested): numpy, pandas,
  scipy, matplotlib, seaborn, scikit-learn, joblib, PyTorch, dandi, pynwb,
  Jupyter, and, only for rendering task frames, moog-games, pillow, imageio and
  moviepy.
- **Hardware:** no non-standard hardware. Everything runs on CPU; no GPU is
  needed. We used a laptop with a 14-core Apple M4 Max CPU and 36 GB of RAM.
  8 GB of RAM is enough for the demo. Rebuilding every cache from scratch
  (see "Generating the caches") is the only step that benefits from many cores.
- **Disk space:** about 300 MB for the demo, about 8 GB for all the spike-sorting
  and behavior data, and about 200 MB for the precomputed caches.

## 2. Installation guide

1. Clone the repository:
   ```
   git clone https://github.com/jazlab/relational_coding_2026.git
   cd relational_coding_2026
   ```
2. Create an environment with Python 3.12 (the version we tested), for example
   with conda:
   ```
   conda create -n relational_coding python=3.12
   conda activate relational_coding
   ```
3. Install the dependencies:
   ```
   pip install -r requirements.txt
   ```
   `requirements.txt` groups the packages by what needs them. `moog-games` is
   needed only to render task frames. To install the exact versions we tested
   instead, run `pip install -r requirements_tested.txt`.

**Typical install time:** about 1 minute. A fresh clone and install into a new
environment took 48 seconds on our laptop (see "System requirements") with a fast
internet connection. Most of that time is spent downloading PyTorch, so a slower
connection takes longer.

Every location in the repository (the data, the caches, the code directories)
is defined once, in `paths.py`, relative to that file. Scripts can be run from any
directory. Notebooks find `paths.py` by looking upward from their own folder, which
is where Jupyter (and VS Code) runs them, and save their figures there.

## 3. Demo

This short demo checks that the installation works. It takes about 1 minute,
including the download. It downloads one recording session (~300 MB) from DANDI,
builds its trial table, and plots the PSTH of one neuron.

**Demo dataset:** one real recording session (Monkey P, 2022-06-11): its
spike-sorting file and its behavior file from
[dandiset 000620](https://dandiarchive.org/dandiset/000620). The first two commands
below download it, and no DANDI account is needed. The run times are what we
measured in a fresh clone and environment on the laptop described under "System
requirements". From the repository root:
```
python download_dandi_data.py --modality=spikesorting --subject=Perle --session=2022-06-11
python download_dandi_data.py --modality=behavior --subject=Perle --session=2022-06-11
python behavior_processing/run_cache_data.py
jupyter nbconvert --to notebook --execute --inplace data_exploration/psths/demo.ipynb
```
Each step's time on our laptop:

| Step | Time |
|---|---|
| Download | ~10 s on a fast connection |
| Build the trial table | ~7 s |
| Run the notebook | ~12 s |

Expected output: `cache/behavior_processing/ring.csv`, with one row per trial
(1,474 trials for this session), and, in the notebook, the PSTH of unit 126 (one
of the example neurons in Figure 2). The figure is titled "Unit 126, s0/good" and has three rows
(1-object trials, 2-object trials, all trials). Each row has a full-trial panel
with firing rate (Hz) against time after stimulus onset, and a post-cue panel.
There is one colored line per combination of object locations. This
neuron fires most, up to ~35–40 Hz, late in the delay on 2-object trials with
objects at locations (1, 2).

## 4. Instructions for use

The full analysis runs in three stages, each described below:

1. **Download the data** from DANDI.
2. **Fill the caches**, either by downloading the precomputed caches (minutes) or by
   rebuilding them from the spike-sorting data (about 4–5 hours on our laptop).
3. **Run the figure notebooks**, which reproduce every figure and quantitative
   result in the paper.

"Exploring the data" describes optional tools for looking at individual trials
and neurons.

**Running on your own data.** The pipeline does not depend on a fixed list of
sessions. `behavior_processing/run_cache_data.py` processes every behavior file
under `cache/dandi_data/behavior/`, and `phys_processing/spike_counts.py` reads
every spike-sorting file under `cache/dandi_data/spikesorting/`. To analyze other
recordings of this task, save them as NWB files with the same structure as the
dandiset's files (the same trial table and units table), using the same file names
(`sub-<subject>/sub-<subject>_ses-<session>_behavior+task.nwb` and
`..._spikesorting.nwb`). Then follow the steps below. The neuron and trial
selection thresholds are set in `figures/config.py`.

### Downloading the data

All of the data are on DANDI as
[dandiset 000620](https://dandiarchive.org/dandiset/000620). The scripts expect
the files under `cache/dandi_data/`, and `download_dandi_data.py` puts them
there. It downloads only the 23 ring-task sessions this paper uses (the
dandiset also holds sessions of another task).

1. The dandiset is public, so no DANDI account or API key is needed. If you
   want to use one anyway, set the `DANDI_API_KEY` environment variable or save
   the key in `DANDI_API_KEY.txt` in the repository root (`.gitignore` excludes
   it).
2. From the repository root, run:
   ```
   python download_dandi_data.py --modality=spikesorting   # ~1.8 GB
   python download_dandi_data.py --modality=behavior       # ~5.8 GB
   ```
   To get a single session, add `--subject` and `--session`, e.g.
   `--subject=Perle --session=2022-06-11`.

Which files you need:
- **Spike-sorting files** are needed for every figure with neural data.
- **Behavior/task files** are needed to rebuild `ring.csv` and to render task
  frames (`figure_1/trial_structure`, `supp_figure_7/binding_capacity/stimulus_frame`,
  and `data_exploration/`).

The raw electrophysiology files are also on DANDI but are several terabytes. You
need them only to redo the spike sorting, which this repository does not cover.

### Exploring the data

Each of the following needs only one session. Download it with
`python download_dandi_data.py --subject=Perle --session=2022-06-11`, and build
`ring.csv` (step 1 under "Generating the caches") for the PSTHs.

- **Replay trials**: `data_exploration/task_visualization/demo_replay_trial.ipynb`
  writes the gif above to `data_exploration/task_visualization/gifs/`.
  `demo_replay_trials_with_neurons.ipynb` makes a video of several trials with
  spikes from a few neurons played as clicks (the
  [video above](https://www.youtube.com/shorts/UOXXZGnV6HQ)).
- **Plot a neuron's PSTH**: `data_exploration/psths/demo.ipynb`. To plot every
  single unit, run `python run_ring.py` in that directory; the PDFs go to
  `cache/data_exploration/psths/`.
- **Plot a unit summary** (waveform, ISI distribution, raster, PSTH):
  `data_exploration/unit_summary_plots/demo.ipynb`.

To work with spike counts directly, use `phys_processing/spike_counts.py` (see
`phys_processing/README.md`).

### Generating the caches

The figures read intermediate results from `cache/`. There are two ways to fill it.

#### Option A: download the precomputed caches

Download `relational_coding_2026_cache.zip` (about 200 MB) from OSF at
https://osf.io/8vmqg and unzip it in the repository root. It unpacks into
`cache/behavior_processing/` and `cache/figures/`.
After this you can skip straight to "Reproducing the figures". The
figures that use neural data still need the DANDI spike-sorting files.

#### Option B: rebuild from the DANDI data

With the DANDI behavior and spike-sorting files downloaded, one command builds
every cache the figures need:
```
cd figures
python build_caches.py
```
This uses 12 parallel workers (set fewer with `--n-jobs`) and takes about 4–5 hours
on a 14-core laptop. Every step checkpoints its work, so if it is
interrupted, run it again (or resume from a step with `--from <step>`).
`python build_caches.py --dry-run` prints the individual commands, which you can
also run yourself, in this order:

1. **Trial table** (seconds): `behavior_processing/run_cache_data.py` writes
   `cache/behavior_processing/ring.csv`, with one row per trial.
2. **Per-trial firing rates** (~2 min): `figures/firing_rates.py` writes
   `cache/figures/shared_inputs/firing_rates/`, the per-trial rates that
   figures 3 and 4 both start from.
3. **Neuron selection** (~6 min): `figures/figure_3/model_comparison/run_modulation_cache.py`
   writes `cache/figures/shared_inputs/modulation.csv`, the statistic that
   decides which neurons enter every population figure.
4. **Figure 3** (a few minutes each): `run_comparison_cache.py` and
   `run_phase_cache.py`, in `figures/figure_3/model_comparison/`, then the
   titration fit (~25 min), `figures/figure_3/efficient_coding/regenerate.py`.
5. **Figure 4 model fits** (~1 hour): `figures/figure_4/run_cache.py`.
6. **Supplementary figure 2** (task-phase split, ~2.5 hours):
   `figures/supp_figure_2/build_cache.py`.

Scripts can be run from any directory. They all take `--n-jobs`, and `--help`
lists their other options. Every other cache (decoders, response profiles, the
single-unit table, ...) is built automatically the first time a notebook needs
it, and reused after that.

### Reproducing the figures (reproduction instructions)

Open the notebooks in Jupyter (`jupyter lab` from the repository root) and run
them top to bottom. Most save their panels as PDFs in their own directory.

| Figure | Notebooks (in `figures/`) | Needs |
|---|---|---|
| 1 | `figure_1/`: `trial_structure`, `stimulus_sampling`, `responses_aligned`, `swap_errors`, `repulsion_bias` | `ring.csv`; `trial_structure` also needs a behavior file and `moog-games` |
| 2 | `figure_2/`: `psth`, `rf_per_anchor` | `ring.csv`, spike-sorting files |
| 3 | `figure_3/model_comparison/`: `model_comparison`, `rf_orientation`, `ideal_neurons`<br>`figure_3/efficient_coding/`: `titration`<br>`figure_3/efficient_coding_schematic/`: `decoding`<br>`figure_3/motor_decoding/`: `decoder`<br>`figure_3/motor_decoding_schematic/`: `rf_response_map` | Steps 2–4 |
| 4 | `figure_4/`: `computational_model`, `future_field_proof`, `figure_example_neurons`, `figure_example_model_neurons`, `figure_model_comparison`, `figure_relationality`, `figure_ks_stats` | Steps 2, 3 and 5, spike-sorting files |
| S1 | `supp_figure_1/`: `model_wins_and_probability`, `figure_model_comparison`, `figure_relationality`, `figure_ks_stats` | Steps 2–5 |
| S2 | `supp_figure_2/`: the same four notebooks | Steps 2, 3 and 6 |
| S3 | `supp_figure_3/`: `gradients`, `gradients_ideal` | Steps 2–4 |
| S4 | `supp_figure_4/`: `decoder_1obj_error` | Steps 2–4 |
| S5 | `supp_figure_5/`: `relationality_examples` | Steps 2 and 5 |
| S6 | `supp_figure_6/`: `distance_future_field` | Steps 2 and 5 |
| S7 | `supp_figure_7/binding_capacity/`: `synthetic`, `stimulus_frame` | `synthetic` needs nothing; `stimulus_frame` needs a behavior file and `moog-games` |
| S9 | `supp_figure_9/`: the same four notebooks as S1, single units only | Steps 2–5 |
| S10 | `supp_figure_10/`: `prototype_means` | `ring.csv`, spike-sorting files |

Every threshold that decides which neurons and trials enter an analysis is set
in `figures/config.py`. Changing a value there changes every figure that uses
it; the comments in that file say which changes need a cache rebuilt.

## Spike sorting

We spike-sorted the raw data by correcting for drift, running Kilosort 2.5,
applying a custom automated quality-labeling pipeline, and curating the results
by hand. That pipeline is not part of this repository. To spike-sort the raw
data yourself, we recommend the
[SpikeInterface](https://spikeinterface.readthedocs.io/en/stable/) toolkit.

## Code availability, version and license

- **Repository:** https://github.com/jazlab/relational_coding_2026
- **Version:** 1.0.0 (git tag `v1.0.0`), the version that accompanies the paper.
- **License:** MIT (see `LICENSE`), an Open Source Initiative-approved license.

## Contact and Support

Please email Nick Watters at [nwatters@mit.edu](mailto:nwatters@mit.edu) with
questions and feedback. If you plan to use our data for your own research, we
encourage you to email Nick Watters ([nwatters@mit.edu](mailto:nwatters@mit.edu))
or Mehrdad Jazayeri ([mjaz@mit.edu](mailto:mjaz@mit.edu)), so we can help you
determine whether our data is useful for your scientific goals and discuss any
limitations or challenges that might arise.

## Reference

If you use our data or code (or a derivative of our data or code) in your work,
please cite the paper:

Watters, N., Gabel, J., Tenenbaum, J. B., & Jazayeri, M. (2026). A Relational Code
for Objects in Primate Frontal Cortex. *bioRxiv*.
https://doi.org/10.64898/2026.10.17.759839

```bibtex
@article{watters2026relational,
  title   = {A Relational Code for Objects in Primate Frontal Cortex},
  author  = {Watters, Nicholas and Gabel, Jack and Tenenbaum, Joshua B. and Jazayeri, Mehrdad},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.10.17.759839},
  url     = {https://www.biorxiv.org/content/10.64898/2026.10.17.759839}
}
```
