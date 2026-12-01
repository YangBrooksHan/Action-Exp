"""Measure the error of merging recorded rotation increments by vector addition."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .recorded_oracle import episode_rows
from .rotation_jets import ordered_error, rotation6d_columns


def panel(root, start, limit, cap, hop):
    import pyarrow.parquet as pq

    field = json.loads((root / "meta/medium_schema.json").read_text())["fields"]["left_wrist_rot"]
    if (field["unit"]["action"], field["frame"]["action"], field["association_id"]) != (
            "rotation6d", "anchor", "next_tick"):
        raise ValueError("unexpected left wrist action semantics")
    slots = field["action_slots"]
    suffix = "source_time.target.next_tick."
    cols = ["frame_index", suffix+"target_time", suffix+"valid", "filter.keep",
            "filter.break_before", "action", "action_mask"]
    counts = Counter()
    hops = sorted({h for h in (1, 2, 4, hop) if h <= hop})
    scale_means = {h: [] for h in hops}
    episode_errors, durations, largest = [], [], None
    for ordinal, row in enumerate(episode_rows(root, start, limit), start+1):
        counts["recordings_read"] += 1
        path = root / "data" / f"chunk-{row['data/chunk_index']:03d}" / f"file-{row['data/file_index']:03d}.parquet"
        table = pq.read_table(path, columns=cols, use_threads=False, filters=[
            ("episode_index", "=", row["episode_index"]), ("frame_index", "<", cap)]).sort_by("frame_index")
        frames, times, tick, keep, gap, actions, mask = (np.array(table[col].to_pylist()) for col in cols)
        gaps, clock = [], []
        scales = {h: [] for h in hops}
        for i in range(0, len(times)-2*hop, 2*hop+1):
            end = i+2*hop
            cut = slice(i, end+1)
            counts["candidate_triplets"] += 1
            dt = np.diff(times[cut].astype(float))
            if not (np.all((dt > 0) & (dt <= 0.25)) and tick[cut].all() and keep[cut].all()
                    and not gap[i+1:end+1].any() and np.all(np.diff(frames[cut]) == 1)
                    and mask[cut][:, slots].all()):
                counts["masked_or_clock_rejected"] += 1
                continue
            try:
                poses = rotation6d_columns(actions[cut][:, slots])
                readings = {h: ordered_error(poses[0], poses[h], poses[2*h]) for h in hops}
                error, bracket = readings[hop]
            except ValueError:
                counts["invalid_rotation_or_cut"] += 1
                continue
            degrees = float(np.degrees(error))
            for h, (observed, cross) in readings.items():
                scales[h].append(np.degrees([observed, abs(observed-cross/2)]))
            gaps.append(degrees)
            clock.append(float(dt.sum()))
            if largest is None or degrees > largest["gap_deg"]:
                largest = dict(ordinal=ordinal, frame=int(frames[i]), seconds=float(dt.sum()),
                               gap_deg=degrees, bracket_norm=bracket)
        if gaps:
            for h in hops:
                scale_means[h].append(np.mean(scales[h], axis=0))
            episode_errors.append(np.mean(gaps))
            durations.append(np.mean(clock))
            counts["accepted_triplets"] += len(gaps)
    scaling = {h: dict(zip(("gap_deg", "half_bracket_absolute_error_deg"),
                           map(float, np.mean(rows, axis=0)))) for h, rows in scale_means.items() if rows}
    return dict(matched_hop_frames=scaling, counts=dict(counts), recordings_with_support=len(episode_errors),
                mean_recording_mean_deg=float(np.mean(episode_errors)) if episode_errors else None,
                median_recording_mean_deg=float(np.median(episode_errors)) if episode_errors else None,
                mean_recording_duration_s=float(np.mean(durations)) if durations else None,
                largest_triplet=largest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--start", type=int, default=432)
    p.add_argument("--limit", type=int, default=32)
    p.add_argument("--cap", type=int, default=128)
    p.add_argument("--hop", type=int, default=8)
    args = p.parse_args()
    if min(args.limit, args.hop) < 1 or args.start < 0 or args.cap < 2*args.hop+1:
        p.error("invalid recording range or window length")
    print(json.dumps(dict(protocol={k: v for k, v in vars(args).items() if k != "root"}, **panel(**vars(args))), indent=2))
