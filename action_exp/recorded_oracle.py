"""Read-only projection and rate pilot on canonical next-tick action exports."""
import argparse
import json
from pathlib import Path

import numpy as np

from .basis import MetricBasis, clamped_bspline


def episode_rows(root, start, limit):
    import pyarrow.parquet as pq

    shard = sorted((root / "meta/episodes").glob("chunk-*/file-*.parquet"))[0]
    columns = ["source_uid", "episode_index", "data/chunk_index", "data/file_index"]
    seen = set()
    for batch in pq.ParquetFile(shard).iter_batches(columns=columns, batch_size=64, use_threads=False):
        for row in batch.to_pylist():
            uid = row["source_uid"]
            if not uid or uid in seen:
                continue
            seen.add(uid)
            if len(seen) > start:
                yield row
            if len(seen) == start + limit:
                return


def quadrature(times):
    dt = np.diff(times)
    weights = np.r_[dt[0], dt[:-1] + dt[1:], dt[-1]] / 2
    return weights / weights.sum()


def derivatives(times, values, order):
    for _ in range(order):
        values = np.diff(values, axis=0) / np.diff(times)[:, None]
        times = (times[:-1] + times[1:]) / 2
    return values


def crossings(values):
    return np.diff((values >= 0.5).astype(int))


def event_bracket(times, labels, kept):
    """Return feasible native event times given one observed binary transition."""
    observed = np.flatnonzero(crossings(labels[kept]))
    if len(observed) != 1:
        raise ValueError("expected one transition in the retained observations")
    left, = observed
    return float(times[kept[left] + 1]), float(times[kept[left + 1]])


def run(root, start, limit, cap, *, observe_motion=None):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    schema = json.loads((root / "meta/medium_schema.json").read_text())["fields"]
    wrist = schema["left_wrist_xyz"]
    if (wrist["unit"]["action"], wrist["frame"]["action"], wrist["association_id"]) != (
            "m", "anchor", "next_tick"):
        raise ValueError("expected next-tick wrist positions in anchor-frame meters")
    gripper = schema["left_gripper"]
    suffix = "source_time.target.next_tick."
    cols = ["frame_index", suffix + "target_time", suffix + "valid", "filter.keep",
            "filter.break_before", "action", "action_mask"]
    arms = [(factor, rank, base) for factor in (1, 2, 4)
            for rank in (4, 8) for base in ("spline", "cosine")]
    metrics = {arm: [] for arm in arms}
    brackets = {stride: [] for stride in (1, 2, 4)}
    examples = {}
    counts = np.zeros(6, dtype=int)
    native_hz = []
    wrist_recordings = set()
    event_recordings = set()
    binary_gripper = gripper.get("gripper", {}).get("action_encoding") == "binary"
    for ordinal, record in enumerate(episode_rows(root, start, limit), start=start + 1):
        path = root / "data" / f"chunk-{record['data/chunk_index']:03d}" / f"file-{record['data/file_index']:03d}.parquet"
        rows = pq.read_table(path, columns=cols, use_threads=False,
                             filters=[("episode_index", "=", record["episode_index"]), ("frame_index", "<", cap)]
                             ).sort_by("frame_index")
        frame, clock, tick, keep, gap, action, mask = (np.asarray(rows[col].to_pylist()) for col in cols)
        if len(frame) < 40:
            continue
        wrist_slots = wrist["action_slots"]
        gripper_slot, = gripper["action_slots"]
        for offset in range(0, len(frame) - 39, 40):
            cut = slice(offset, offset + 40)
            counts[0] += 1
            time = clock[cut].astype(float)
            dt = np.diff(time)
            continuous = (np.all(np.diff(frame[cut]) == 1) and np.all(np.isfinite(time))
                          and np.all((dt > 0) & (dt <= 0.25)) and not gap[offset+1:offset+40].any()
                          and (tick[cut] & keep[cut]).all())
            if not continuous:
                continue
            counts[1] += 1
            t = time - time[0]
            native_hz.append(1 / float(np.median(dt)))
            weights = quadrature(t)
            wrist_values = action[cut][:, wrist_slots]
            valid_wrist = bool(mask[cut][:, wrist_slots].all() and np.isfinite(wrist_values).all())
            has_wrist = valid_wrist and float(np.max(np.ptp(wrist_values, axis=0))) > 1e-5
            grip = action[cut, gripper_slot]
            has_grip = bool(binary_gripper and mask[cut, gripper_slot].all()
                            and np.isin(grip, (0, 1)).all())
            counts[2] += valid_wrist
            counts[3] += has_wrist
            counts[4] += has_grip
            event = crossings(grip) if has_grip else None
            single = has_grip and np.count_nonzero(event) == 1
            counts[5] += single
            if has_wrist:
                wrist_recordings.add(ordinal)
                if observe_motion is not None:
                    observe_motion(ordinal, t, wrist_values)
            if single:
                event_recordings.add(ordinal)
                actual, = np.flatnonzero(event)
                for stride in brackets:
                    kept = np.r_[np.arange(0, 39, stride), 39]
                    lo, hi = event_bracket(t, grip, kept)
                    brackets[stride].append((500 * (hi - lo),
                                             1e3 * abs((lo + hi) / 2 - t[actual + 1])))
            speed = speed_p95(t, wrist_values) if has_wrist else None
            for arm in arms:
                factor, rank, base = arm
                chosen = np.unique(np.r_[np.arange(0, 40, factor), 39])
                u = t / t[-1]
                design = (clamped_bspline(u, rank) if base == "spline"
                          else np.cos(np.pi * u[:, None] * np.arange(rank)))
                if np.linalg.matrix_rank(design[chosen]) < rank:
                    continue
                metric = MetricBasis(design[chosen], quadrature(t[chosen]))

                def reconstruct(values):
                    return design @ metric.coefficients(metric.encode(values[chosen]))

                wrist_rmse = None
                change = None
                if has_wrist:
                    estimated = reconstruct(wrist_values)
                    wrist_rmse = float(np.sqrt(weights @ (np.sum((estimated - wrist_values)**2, axis=1)))) * 1e3
                    change = speed_p95(t, estimated)
                if single:
                    actual, = np.flatnonzero(event)
                    fitted = reconstruct(grip[:, None])[:, 0]
                    signs = crossings(fitted)
                    same = np.flatnonzero(signs == event[actual])
                    matched = len(same) > 0
                    nearest = int(same[np.argmin(abs(t[same+1] - t[actual+1]))]) if matched else None
                    lag = (float(t[nearest+1] - t[actual+1]) * 1e3) if matched else None
                    extra = int(np.count_nonzero(signs) - int(matched))
                    if arm == (1, 4, "spline") and "event" not in examples:
                        examples["event"] = dict(record_ordinal=ordinal, first_frame=int(frame[offset]),
                                        duration_s=float(t[-1]), recorded_event_s=float(t[actual+1]),
                                        fitted_event_s=float(t[nearest+1]) if matched else None,
                                        wrist_rmse_mm=wrist_rmse, wrist_speed_p95_m_s=speed,
                                        fitted_wrist_speed_p95_m_s=change, extra_crossings=extra)
                else:
                    matched = lag = extra = None
                if has_wrist and not examples.get("wrist") and arm == (1, 8, "spline"):
                    examples["wrist"] = dict(record_ordinal=ordinal, first_frame=int(frame[offset]),
                                             duration_s=float(t[-1]), wrist_rmse_mm=wrist_rmse,
                                             wrist_speed_p95_m_s=speed, fitted_wrist_speed_p95_m_s=change)
                metrics[arm].append((wrist_rmse, speed, change, matched, lag, extra))
    summaries = {}
    for arm, rows in metrics.items():
        wrist = [row for row in rows if row[0] is not None]
        events = [row for row in rows if row[3] is not None]
        lags = [abs(row[4]) for row in events if row[4] is not None]
        summaries[f"{arm[2]}-k{arm[1]}-stride{arm[0]}"] = {
            "wrist_count": len(wrist), "wrist_rmse_mm": average([row[0] for row in wrist]),
            "speed_p95_error_m_s": average([abs(row[1] - row[2]) for row in wrist]),
            "event_count": len(events), "event_misses": sum(not row[3] for row in events),
            "extra_crossings": sum(row[5] for row in events), "event_absolute_lag_ms": average(lags),
        }
    return dict(counts=dict(zip(("candidate", "continuous", "valid_wrist", "moving_wrist",
                                 "binary_gripper", "single_crossing"), map(int, counts))),
                wrist_recordings=len(wrist_recordings), event_recordings=len(event_recordings),
                typical_target_hz=float(np.median(native_hz)) if native_hz else None,
                event_brackets={stride: dict(minimax_ms=average([r[0] for r in entries]),
                                             midpoint_error_ms=average([r[1] for r in entries]))
                                for stride, entries in brackets.items()},
                example=examples, arms=summaries)


def speed_p95(times, values):
    return float(np.quantile(np.linalg.norm(derivatives(times, values, 1), axis=1), 0.95))


def average(values):
    return float(np.mean(values)) if values else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--recordings", type=int, default=12)
    parser.add_argument("--cap", type=int, default=400)
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.start, args.recordings, args.cap), allow_nan=False))
