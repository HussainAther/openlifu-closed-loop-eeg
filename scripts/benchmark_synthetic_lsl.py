"""Benchmark local LSL delivery using the synthetic EEG fixture.

This measures local synthetic-sample generation plus LSL outlet-to-inlet
delivery. It is not the documented end-to-end trigger latency because the
artifact-gating, Z-score, trigger, logging, and Slicer paths are not currently
implemented end to end in this repository.
"""

from __future__ import annotations

import argparse
import statistics
from uuid import uuid4

from pylsl import StreamInfo, StreamInlet, StreamOutlet, local_clock, resolve_byprop

from fixtures.synthetic_theta import synthetic_sample


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * p
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def report(name: str, values: list[float]) -> None:
    print(name)
    print(f"  samples: {len(values):,}")
    print(f"  median:  {statistics.median(values):.3f} us")
    print(f"  mean:    {statistics.fmean(values):.3f} us")
    print(f"  p95:     {percentile(values, 0.95):.3f} us")
    print(f"  p99:     {percentile(values, 0.99):.3f} us")
    print(f"  min:     {min(values):.3f} us")
    print(f"  max:     {max(values):.3f} us")


def benchmark(iterations: int) -> tuple[list[float], list[float]]:
    stream_name = f"SyntheticLatency-{uuid4()}"
    source_id = f"synthetic-latency-{uuid4()}"

    info = StreamInfo(
        stream_name,
        "EEG",
        1,
        250.0,
        "float32",
        source_id,
    )
    outlet = StreamOutlet(info)

    streams = resolve_byprop("name", stream_name, timeout=5.0)
    if not streams:
        raise RuntimeError("failed to resolve benchmark LSL stream")

    inlet = StreamInlet(streams[0])
    inlet.open_stream(timeout=2.0)

    if not outlet.wait_for_consumers(2.0):
        raise RuntimeError("LSL consumer did not connect")

    generation_times: list[float] = []
    delivery_times: list[float] = []

    fs = 250.0
    theta_hz = 6.0

    for n in range(iterations):
        t = n / fs
        burst = (int(t) % 20) < 3

        generation_start = local_clock()
        value = synthetic_sample(t, theta_hz, burst)
        generation_end = local_clock()

        sent_at = local_clock()
        outlet.push_sample([value], sent_at)

        sample, received_timestamp = inlet.pull_sample(timeout=2.0)
        received_at = local_clock()

        if sample is None or received_timestamp is None:
            raise RuntimeError(f"sample {n} was not received")

        generation_times.append((generation_end - generation_start) * 1_000_000.0)
        delivery_times.append((received_at - sent_at) * 1_000_000.0)

    return generation_times, delivery_times


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=10_000)
    args = parser.parse_args()

    if args.iterations <= 0:
        parser.error("--iterations must be greater than zero")

    generation_times, delivery_times = benchmark(args.iterations)

    report("synthetic_sample generation", generation_times)
    report("local LSL delivery", delivery_times)


if __name__ == "__main__":
    main()
