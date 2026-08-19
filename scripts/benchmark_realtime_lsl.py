"""Benchmark asynchronous LSL delivery at a realistic EEG sample rate.

A producer thread emits synthetic EEG at 250 Hz while the main thread receives
samples independently. This measures transport/scheduling behavior more
realistically than synchronous push-then-pull microbenchmarks.

This is not the documented end-to-end trigger latency.
"""

from __future__ import annotations

import argparse
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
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


def report(values: list[float]) -> None:
    print("asynchronous local LSL delivery")
    print(f"  samples: {len(values):,}")
    print(f"  median:  {statistics.median(values):.3f} us")
    print(f"  mean:    {statistics.fmean(values):.3f} us")
    print(f"  p95:     {percentile(values, 0.95):.3f} us")
    print(f"  p99:     {percentile(values, 0.99):.3f} us")
    print(f"  min:     {min(values):.3f} us")
    print(f"  max:     {max(values):.3f} us")


def benchmark(
    iterations: int,
    sample_rate: float,
) -> list[float]:
    stream_name = f"RealtimeLatency-{uuid4()}"
    source_id = f"realtime-latency-{uuid4()}"

    info = StreamInfo(
        stream_name,
        "EEG",
        2,
        sample_rate,
        "double64",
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

    interval = 1.0 / sample_rate

    def produce() -> None:
        start = local_clock()

        for n in range(iterations):
            target = start + n * interval

            while True:
                remaining = target - local_clock()
                if remaining <= 0:
                    break

                if remaining > 0.001:
                    time.sleep(remaining - 0.0005)

            t = n / sample_rate
            burst = (int(t) % 20) < 3
            value = synthetic_sample(t, 6.0, burst)
            sent_at = local_clock()

            # Carry sent_at in the payload as well as using it as the
            # LSL sample timestamp, making the measurement explicit.
            outlet.push_sample([value, sent_at], sent_at)

    latencies: list[float] = []

    with ThreadPoolExecutor(max_workers=1) as executor:
        producer = executor.submit(produce)

        for n in range(iterations):
            sample, _lsl_timestamp = inlet.pull_sample(timeout=2.0)

            if sample is None:
                raise RuntimeError(f"timed out waiting for sample {n}")

            received_at = local_clock()
            sent_at = sample[1]

            latencies.append((received_at - sent_at) * 1_000_000.0)

        # Re-raises any exception from the producer thread.
        producer.result()

    return latencies


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=5_000)
    parser.add_argument("--sample-rate", type=float, default=250.0)
    args = parser.parse_args()

    if args.iterations <= 0:
        parser.error("--iterations must be greater than zero")

    if args.sample_rate <= 0:
        parser.error("--sample-rate must be greater than zero")

    latencies = benchmark(
        iterations=args.iterations,
        sample_rate=args.sample_rate,
    )

    report(latencies)


if __name__ == "__main__":
    main()
