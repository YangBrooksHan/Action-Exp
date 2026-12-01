# Recurrent depth in a wrist Action DiT

Freeze this pilot comparison before reading test scores. Train separate conditional flow heads on GR1 and RoboDojo. Input is two past 0.2 s wrist increments (anchor displacement and body rotation log) plus hand identity. Output is four future 0.2 s six-dimensional increments. Count the last fully available command as the time origin. This tests logged-command continuation; the data do not enter a robot controller.

Split distinct recordings by deterministic eligibility and hashed order into 96 training, 24 validation and 32 test recordings per source. Exclude the previous wrist audit panel. Select 200 or 400 updates on validation endpoint angular error. Use seeds 41, 43, 47, paired training draws and six common test noises. Average per recording before comparing models. Primary outcome is expected geodesic endpoint error in degrees; translation endpoint error in mm and batch-one sampler latency are secondary. Score exact ordered rotation composition; also decode the same increments additively to isolate the geometric effect. Report constant pose and last-increment continuation controls.

Compare two ordinary blocks at four solver steps, two half residual updates of each frozen block at four steps, and the ordinary head at eight solver steps (the latter two both use 16 block evaluations). Full residual repetition checks step scaling. Mask keys to the query site on the second inner pass as a frozen routing intervention. Train an additional two-half-step model with the same initialization, updates and number of parameters to test the cost of imposing loops only after training. Its training compute is larger. No intermediate loop observes new sensor data.

Advance frozen looping if it beats both ordinary controls in both sources across seeds, with paired recording-bootstrap upper 95% bounds below zero for the primary contrasts. Bootstrap records after averaging seeds; also report each seed's direction. Compare to simple controls before claiming predictive utility. Source-specific or imprecise effects warrant reporting the interaction or uncertainty. These tests do not measure cross-window memory, policy success, or a native Praxis checkpoint.

As a secondary distributional check, report the paired-draw energy score on the endpoint rotation embedded as a matrix divided by the square root of two, using three independent draw pairs. Its Euclidean chord distance is bounded by two. This checks whether an improved single-draw endpoint metric merely rewarded collapse. No thresholds are tuned on test scores.

After the initial panel, specify a decision-level follow-up on 32 additional disjoint recordings per source. Reuse original training, validation, schedules and seeds. Primary contrast at 16 block calls is the geodesic midpoint of two independent ordinary four-step endpoint draws versus one frozen half-step loop draw; also compare to a trained-loop draw and ordinary eight-step solver. Position uses the arithmetic midpoint. Compare against holding still separately; improvement over the neural baselines alone is insufficient for a claim of better angular point prediction than hold. Do not interpret the pooled point decision as a sample from the original distribution or as a complete trajectory.

## Reproduce the panels

Use a machine with access to the base exports, PyArrow and CUDA-enabled PyTorch. Prepare a local exclusion JSON from the previous wrist audit manifest. Use the source keys `robocasa_gr1` and `robodojo`. For each source, set `uids_sha256` to the SHA-256 hex digests of the previous `selected` UIDs and `episodes_sha256` to the digests of the previous readable `records[].episode` strings.

```bash
python -m action_exp.loop_panel robocasa_gr1 "$EXCLUSIONS" gr1.npz "$GR1_BASE_SHARD_A" "$GR1_BASE_SHARD_B"
python -m action_exp.loop_panel robodojo "$EXCLUSIONS" dojo.npz "$ROBODOJO_BASE"
python -m action_exp.loop_flow gr1.npz 41 once
```

Run both `once` and `damped` training at seeds 41, 43 and 47 per source. Save the original run JSON to a local directory under names such as `gr1-once-41.json` or `dojo-damped-47.json`. Then run `python -m action_exp.loop_compare "$RUN_DIR"`. For the independent follow-up, prepare the new panel with `--extension-of` pointed at the original source panel, then supply the new panel's path to `loop_flow --extension`. The comparison command expects one test cohort per run directory.
