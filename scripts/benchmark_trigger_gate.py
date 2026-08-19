"""Microbenchmark the pure six-condition trigger gate.

This measures only ``may_sonicate`` / ``blocking_conditions`` evaluation cost.
It does NOT reproduce the documented end-to-end ~170 ms direct-Python latency,
which also includes upstream processing, event transport, and logging.
"""

from __future__ import annotations

import argparse
import statistics
import time

from openlifu_closed_loop.triggers.conditions import (
    LoopState,
    blocking_conditions,
    may_sonicate,
)


def benchmark(
    iterations: int,
    warmup: int,
) -> tuple[list[float], list[float]]:
    """Return per-call timings in microseconds for both trigger APIs."""
    state = LoopState(
        baseline_seconds_collected=100.0,
        task_active=True,
        theta_z=2.0,
        seconds_since_last_sonication=15.0,
        sonication_count=0,
    )

    for _ in range(warmup):
        may_sonicate(state)
        blocking_conditions(state)

    may_times: list[float] = []
    blocking_times: list[float] = []

    for _ in range(iterations):
        start = time.perf_counter_ns()
        decision = may_sonicate(state)
        stop = time.perf_counter_ns()

        if not decision:
            raise RuntimeError("benchmark state unexpectedly blocked sonication")

        may_times.append((stop - start) / 1_000.0)

        start = time.perf_counter_ns()
        blockers = blocking_conditions(state)
        stop = time.perf_counter_ns()

        if blockers:
            raise RuntimeError(f"benchmark state unexpectedly had blockers: {blockers}")

        blocking_times.append((stop - start) / 1_000.0)

    return may_times, blocking_times


def percentile(values: list[float], p: float) -> float:
    """Return an interpolated percentile for an already-collected sample."""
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=100_000)
    parser.add_argument("--warmup", type=int, default=10_000)
    args = parser.parse_args()

    if args.iterations <= 0:
        parser.error("--iterations must be greater than zero")

    if args.warmup < 0:
        parser.error("--warmup must be non-negative")

    may_times, blocking_times = benchmark(
        iterations=args.iterations,
        warmup=args.warmup,
    )

    report("may_sonicate", may_times)
    report("blocking_conditions", blocking_times)


if __name__ == "__main__":
    main()
