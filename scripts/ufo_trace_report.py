"""One action source and controller per invocation. Times in seconds internally."""
import argparse
from collections import Counter, defaultdict
import json
import math
import numpy as np


def describe(values):
    return dict(n=len(values), **dict(zip(("p50", "p95", "p99"),
                                         np.percentile(values, [50, 95, 99]).tolist())))


def report(rows, threshold=0.01):
    groups = defaultdict(list)
    for r in rows:
        groups[r["event"]].append(r)
    for group in groups.values():
        group.sort(key=lambda r: r["t"])
    counts = Counter({k: len(v) for k, v in groups.items()})
    metrics = defaultdict(list)

    def elapsed(name, end, start):
        if start is None or not math.isfinite(end-start) or end < start:
            counts["invalid_" + name] += 1
            return
        metrics[name + "_ms"].append((end-start)*1000)

    def key(r):
        return r["session"], r["seq"], r["frame"]

    sent = set()
    for r in groups["send"]:
        if not r["eof"]:
            sent.add(key(r))
            elapsed("capture_send", r["t"], r["capture"])
    sent_times = {key(r): r["t"] for r in groups["send"] if not r["eof"]}
    seen = {}
    for r in groups["receive"]:
        if r["eof"]:
            continue
        k = key(r)
        if k in seen:
            counts["duplicate_receive"] += 1
        seen.setdefault(k, r)
        if k in sent_times and r["transport"] == "local":
            elapsed("send_return_receive", r["t"], sent_times[k])
        if r["transport"] == "tcp":
            metrics["tcp_clock_error_ms"].append(1000*r["error"])
    counts["sent_without_receive"] = len(sent - seen.keys())
    counts["received_without_send"] = len(seen.keys() - sent)
    counts["lost_person"] = sum(r["lost"] for r in seen.values())
    starts = {(r["frame"], r["capture"]): r["t"] for r in groups["vision"]}
    for r in groups["vision"]:
        elapsed("capture_vision_start", r["t"], r["capture"])
    for r in groups["feature_return"]:
        elapsed("feature_host", r["t"], starts.get((r["frame"], r["capture"])))
    for r in groups["teacher"]:
        for name in ("tcam_host", "decode_host", "state_b"):
            metrics[name + "_ms"].append(1000 * r[name + "_s"])
    for r in groups["ready"]:
        if not (r["held"] or r["lost"] or r["eof"]):
            elapsed("vision_ready", r["t"], starts.get((r["frame"], r["capture"])))

    used = set()
    previous = {}
    consumes = {}
    for r in groups["consume"]:
        k = key(r)
        used.add(k)
        consumes[r["step"]] = r
        if k in seen:
            elapsed("receive_consume", r["t"], seen[k]["t"])
        else:
            counts["unmatched_consume"] += 1
        counts["held"] += int(r["held"])
        prev = previous.get(r["session"])
        if prev:
            for field in ("frame", "seq"):
                delta = r[field] - prev[field]
                counts["repeat_" + field] += int(delta == 0)
                counts["skip_" + field] += max(0, delta-1)
                counts["reverse_" + field] += int(delta < 0)
        previous[r["session"]] = r
    counts["received_unused"] = len(seen.keys() - used)
    cycles = groups["cycle"]
    for r in cycles:
        elapsed("control", r["t"], r["start"])
        counts["overrun"] += int(r["t"] - r["start"] > .020000001)
    for a, b in zip(cycles, cycles[1:]):
        elapsed("cycle_period", b["start"], a["start"])
    feedback = {r["step"]: r for r in groups["feedback"]}
    commands = groups["command"]
    for i, r in enumerate(commands):
        step = r["step"]
        first = consumes.get(step)
        if first and key(first) == key(r):
            elapsed("consume_command", r["t"], first["t"])
        else:
            counts["unmatched_command"] += 1
        rx = seen.get(key(r))
        domain = rx["transport"] if rx else "unknown"
        if domain == "tcp":
            domain = "tcp_upper"
        elapsed(domain + "_capture_command", r["t"], r["capture"])
        elapsed(domain + "_produce_command", r["t"], r["produced"])
        if i and commands[i-1]["step"] == step-1:
            metrics["command_delta_max_rad"].append(float(np.max(np.abs(
                np.subtract(r["q"], commands[i-1]["q"])))))
        # Censor at the next control tick to avoid attribution across commands.
        if step not in feedback or step+1 not in feedback:
            counts["missing_feedback"] += 1
            continue
        before, after = feedback[step], feedback[step+1]
        observed_at = after["t"]
        if r.get("real"):
            observed_at = after.get("received_at")
            tick = after.get("tick")
            prev = before.get("tick")
            if (observed_at is None or tick is None or prev is None
                    or not 0 < ((tick-prev) & 0xffffffff) < 0x80000000
                    or not r["t"] < observed_at <= after["t"]):
                counts["stale_feedback"] += 1
                continue
        if not before["t"] <= r["t"] <= after["t"]:
            counts["invalid_feedback"] += 1
            continue
        direction = np.subtract(r["q"], before["q"])
        moved = np.subtract(after["q"], before["q"])
        if np.any((abs(direction) >= threshold) & (moved*np.sign(direction) >= threshold)):
            elapsed("command_first_observed_motion", observed_at, r["t"])
            elapsed(domain + "_capture_motion", observed_at, r["capture"])
        else:
            counts["motion_censored"] += 1
    return dict(counts=dict(counts), overrun_rate=counts["overrun"]/len(cycles) if cycles else None,
                threshold_rad=threshold, metrics={k: describe(v) for k,v in metrics.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()
    rows = []
    overwritten = 0
    for path in args.paths:
        with open(path) as f:
            part = [json.loads(line) for line in f]
        if not part:
            parser.error(f"empty trace: {path}")
        overwritten += max(r["index"] for r in part)+1-len(part)
        rows.extend(part)
    print(json.dumps(dict(overwritten=overwritten, **report(rows)), indent=2, allow_nan=False))
