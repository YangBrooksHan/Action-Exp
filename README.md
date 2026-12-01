# Action-Exp

Research code for an ICML 2027 project on Action DiTs. The question is where action compression creates errors and whether keeping event-sensitive channels at the original control rate preserves timing for a given compute budget.

The initial implementation provides a weighted trajectory projection, a decoded-error decomposition, and a synthetic representation oracle. Paired intervention and window-overlap diagnostics measure temporal spillover and disagreement in physical units. See [the experiment plan](docs/experiment-plan.md) for the native Praxis integration and [the mathematical protocol](docs/mathematical-protocol.md) for assumptions, baselines, and decision rules.

## Run locally

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python -m action_exp.oracle
```

The oracle compares fully observed dense, truncated DCT, cubic B-spline, and spline-motion/dense-gripper representations on a 40-sample example. Its output measures reconstruction under exact coefficient fitting. Native dense sampler measurements are available below. Training a coefficient-space tower is a separate experiment.

## Recorded next-tick pilot

Install `.[recorded]` on a machine with read access to a canonical export.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m action_exp.recorded_oracle "$EXPORT_ROOT"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m action_exp.recorded_oracle "$EXPORT_ROOT" --start 12
```

The reader uses a fixed prefix of the first metadata shard, one segment per original recording, nonoverlapping 40-row windows and the first 400 frames. It reads the action targets and their target clock. [Anonymous pilot aggregates](results/recorded-action-oracle.json) cover Kai, HiFi–UMI and Franka Panda. The rank-matched cosine basis is evaluated at normalized physical timestamps. Decimation retains every second or fourth source timestamp plus the endpoint. The event analysis scores binary target-label changes with one crossing per window. It measures the uncertainty of a reconstructed label transition; measured contact requires separate instrumentation.

The manuscript lives in the separate local Action-Latex directory.

## Matched playback experiments

Use the same export as the recorded oracle to replay additional source ordinals 25–72.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m action_exp.tracking_replay "$EXPORT_ROOT" --start 24 --count 48
```

The first-order servo integrates a piecewise linear Cartesian command exactly, initializes all arms from the recorded initial wrist pose, and evaluates the delivered position at the same demonstration phase. [Recording-level oracle measurements](results/kai-oracle-replication.json) and [servo responses](results/kai-tracking-replay.json) preserve the recording as the unit of analysis. The two bandwidths are experimental parameters.

For dense model replay use the Praxis environment with Praxis-Exp importable and its Kai dataset and pretrained paths configured. Each panel is a Kai manifest with a `replacement_pairs` mapping containing `earliest.fixed_windows`. One call uses the last index of each listed pair. The original language and observations from the packer are used.

```bash
python -m action_exp.native_speed --checkpoint "$CHECKPOINT" --kai-yaml "$KAI_YAML" --panel "$PANEL"
```

The sampler timer includes native batch preparation from an already GPU-resident batch, Euler updates and native postprocessing. It excludes dataset I/O, host-to-device transfer, offline projection and the robot controller. Per-step-count comparisons within a window share the initial seed.

At double speed, the controller-aware label minimizes the sum of delivered-path squared error under a 5 Hz design servo and squared command error. Running the same command at 2 Hz tests bandwidth mismatch. The comparison includes a dense compensator and reports the maximum interval speed of the commands per window. [Per-recording results](results/kai-servo-projection.json).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m action_exp.servo_projection "$EXPORT_ROOT" --start 24 --count 48
```

The nominal servo is also replayed at 10, 20 and 40 Hz. These model bandwidths change the response to an identical input. For the native four-seed follow-up add `--seed-decomposition` to compare one and eight field evaluations and decompose normalized demonstration MSE into the deviation of the four-seed mean and within-seed dispersion.

[Paired native sampler measurements](results/native-speed-panel.json) cover 34k and 36k at one, two, four and eight evaluations over eight recordings. [Four-seed decomposition](results/native-seed-decomposition.json) revisits the four-recording second panel at 36k. The windows come from the checkpoint-compatible canonical human loader. The independent physical-unit controller study uses Kai-v3.

## Forecasting from observed commands

The history control assigns recordings to training, validation and test before screening windows. It uses the first 20 commands of a 40-row window to forecast the next 20. The small conditional Action DiT uses the same splits as ridge. Its two factors are the output basis (dense or eight cubic spline coordinates) and the label (plain or fitted to a 5 Hz modeled servo). The following example prepares one source on the compute node.

```bash
python -m action_exp.history_forecast "$EXPORT_ROOT"
python -m action_exp.forecast_flow /dev/shm/wrist-panel.npz --prepare "$EXPORT_ROOT"
python -m action_exp.forecast_flow /dev/shm/wrist-panel.npz --arm spline-aware --seed 41
```

Repeat the last command for each combination of dense-plain, dense-aware, spline-plain, spline-aware and seeds 41, 73, 107, separately on Kai and Panda. Training requires PyTorch with CUDA. Score the selected weights by recording, with one Euler evaluation, four evaluations, and the mean of eight independent four-evaluation commands. The servo tracks the projected commands at double playback speed. These fits use historical wrist commands as their only conditioning input.

[History and servo-error decomposition](results/history-forecast.json) · [Four-arm learned heads](results/forecast-flow-factorial.json) · [Decoding controls on identical weights](results/forecast-flow-decoding.json)

## Frozen versus trained compensation

For each ordinary head, add `--compare-postfit` to the training command above. The replay preserves the measured initial wrist pose when fitting the generated reference and records the frozen-comparison RMSE and the squared-error decomposition. The aware head keeps its ordinary evaluation command. To reproduce the extension panel, append `--development /path/to/original-panel.npz` to the preparation command, writing to a **different output file**. This preserves training and validation and reads the next 64 distinct source ordinals (177–240). For each source, basis, label and seed, save the JSON as `SOURCE-BASIS-LABEL-SEED.json`.

```bash
python -m action_exp.postfit_panel "$RUN_DIR" results/forecast-flow-factorial.json --fresh
python -m action_exp.compensation_geometry
```

[Original panel](results/forecast-postfit.json) · [Extension panel and signed squared-error decomposition](results/forecast-postfit-extension.json) · [Label operator and Gaussian noise diagnostics](results/compensation-geometry.json)

## Transformer attention inside the spline flow

Prepare a further test panel with `--development ORIGINAL.npz --test-start 240`. For each source and seed (41, 73, 107), use `--arm spline-plain --architecture KIND`, where KIND is `coefficient`, `grid`, `sites`, `polar`, `paired-sites`, or `servo-sites`. Add `--row-only` for the diagonal-attention ablation. Each fit uses the same splits for development; the new panel consists of previously unused source ordinals 241–304. The physical response frame uses a fixed nominal 30 Hz grid and a 5 Hz modeled servo at double playback speed. An orthogonal chart change at fixed weights and paired noise tests the decoded command, including a canonical-conversion control on the coefficient baseline.

[Attention-frame runs](results/spline-attention-frames.json) · [Frame definitions](action_exp/spline_frame.py) · [Trained action head](action_exp/forecast_flow.py)

For the spline graph comparison run the eight-site model with `--overlap support`, `--overlap weighted` or `--overlap shuffled`. The last variant permutes the weighted graph while keeping the physical sites fixed. The diagonal and graph runs use the same three seeds on the same panel. Restricting queries to their own sites gave a lower mean modeled tracking error than full attention on Panda. For an independent test of whether noisy sites carry useful information about one another, run `python -m action_exp.site_information PANEL.npz`. It integrates over flow noise exactly and reports normalized velocity MSE by recording and clock. [Linear velocity diagnostic](results/spline-site-information.json)

## Spectral velocity, bridge paths and held-out action distributions

Prepare the next panel with `--development ORIGINAL.npz --test-start 304` on the preparation command. Development recordings stay fixed. Use the following commands for each source. The fitted spectrum uses only training histories and targets. For the two learned controls repeat with `--skip zero` and `--skip gaussian`, with and without `--row-only`, at seeds 41, 73 and 107. The frozen comparator has a zero output projection and receives no gradient steps.

```bash
python -m action_exp.forecast_flow panel.npz --arm spline-plain --architecture sites --skip gaussian --seed 41 --ensemble
python -m action_exp.forecast_flow panel.npz --arm spline-plain --architecture sites --skip frozen --ensemble
python -m action_exp.spectral_panel panel.npz
```

The ensemble output includes marginal command CRPS, joint trajectory energy score and sampled delivered RMSE in mm. The analytic path panel integrates over noise before taking the root for the tracking metric. The linear McKean–Vlasov control is an independent synthetic ensemble experiment, available as `mean_field_control` in [spectral_field.py](action_exp/spectral_field.py). [Learned heads](results/spectral-residual-heads.json) · [Matched ensemble scores](results/spectral-ensemble-scores.json) · [Gaussian paths and ranks](results/spectral-path-laws.json) · [Finite particle moments](results/spectral-mean-field.json)

## Local cubic action tokens and physical joins

Five spans have twenty Bernstein coefficients per wrist axis. Matching position, velocity and acceleration at the four joins leaves eight independent coordinates. [Jet operators and subdivision](action_exp/jet_spline.py) implement the physical derivative constraints and extraction from the global B-spline basis. [Diffusion head experiment](action_exp/jet_flow.py) compares raw flow, terminal position/velocity/acceleration projections, exact normal-velocity correction and tangent sampling.

Prepare a fresh panel with `--prepare SOURCE_ROOT --development ORIGINAL.npz --test-start 368` using the `forecast_flow` preparation command. Run each source at seeds 41, 73 and 107. Cross ambient and intrinsic training with global and segment graphs. For the compact control use `--training compact --graph global`.

```bash
python -m action_exp.jet_flow panel.npz --training ambient --graph global --seed 41
```

Outputs include marginal CRPS, joint trajectory energy and modeled tracking error (mm), plus jump magnitudes in mm, mm/s and mm/s². [Recording-level results and matched contrasts](results/jet-spline-flow.json) cover 57 Kai and 64 Panda held-out recordings. The frozen analytic comparator uses the existing `forecast_flow --architecture sites --arm spline-plain --skip frozen --ensemble` path.

### Wrist rotation and segment joins

[Rotation jets and frame-transported attention](action_exp/rotation_jets.py) define a second-order boundary target in physical time. [Recorded rotation audit](results/rotation-jet-panel.json) measures the angular cost of adding two log increments versus composing them in order, on matched starts at four recording scales. Reproduce either source with `python -m action_exp.rotation_panel /path/to/canonical/dataset` in the recorded-data environment. The unit tests check change of anchor/tool axes, time rescaling, join idempotence and masked Q/K/V transport. The audit uses demonstration targets.

### Posttraining wrist commands

[GR1 and RoboDojo analysis](results/posttrain-wrist-panel.json) uses issued commands from the base conversion snapshot. Both wrists are analyzed at matched physical horizons. The public results include selected counts, file exclusions, anonymous per-recording metrics and accepted window counts. [Analysis code](action_exp/posttrain_wrist.py) runs on the medium base layout.

```bash
python -m action_exp.posttrain_wrist "$GR1_BASE_SHARD_A" "$GR1_BASE_SHARD_B"
python -m action_exp.posttrain_wrist "$ROBODOJO_BASE"
```

For exact replay, use a locally retained analysis manifest and pass a JSON object with a `selected` array of eligible source UIDs to `--replay`. The recording means weight all accepted, nonoverlapping windows within that recording equally.

### Looped wrist Action DiT

[Experimental protocol](docs/loop-wrist-protocol.md) and [recording-paired pilot results](results/loop-wrist.json) compare recurrent residual substeps, additional flow solver evaluations and temporal routing interventions on GR1 and RoboDojo. [Panel preparation](action_exp/loop_panel.py) separates source episodes; [training and inference](action_exp/loop_flow.py) report rotation and displacement endpoints separately. Each source has its own conditional flow head. These experiments use past issued commands and synthetic sampling noise. The scripts use the existing PyTorch environment for the model and PyArrow for the base datasets.

[Independent follow-up](results/loop-wrist-confirmation.json) compares two-draw endpoint pooling to internal looping and solver refinement at 16 block calls. [Paired analysis](action_exp/loop_compare.py) bootstraps whole recordings after averaging seeds. The public results include split sizes, source-specific metrics and per-seed summaries. Raw UIDs, exclusion hashes and original recording manifests belong with the local experiment data.
