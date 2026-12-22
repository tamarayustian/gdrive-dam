#!/usr/bin/env python3
"""Sample benchmark extrapolation and budget gate for the indexing pilot.

This tool is deliberately offline: it consumes synthetic/measured sample
aggregates from CLI arguments or a JSON metrics file (never calls Google Drive,
a GPU provider, or any external service) and extrapolates a full-library
estimate. Output is explicitly an estimate, not measured production GPU
evidence. The hard gate refuses "GO" when the extrapolated one-time burst cost
exceeds the HKD 12,000 cap or the estimated monthly cost exceeds the configured
monthly threshold (default HKD 300).

Example:
    python3 scripts/benchmark_sample.py --sample 500 \
      --metrics-file sample-metrics.json --output evidence.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

BYTES_PER_GB = 1024**3
HARD_ONE_TIME_CAP_HKD = 12000.0
DEFAULT_MONTHLY_BUDGET_HKD = 300.0
DEFAULT_GPU_HOURLY_HKD = 25.0
DEFAULT_VPS_MONTHLY_HKD = 120.0
DEFAULT_BACKUP_MONTHLY_HKD = 15.0
DEFAULT_STORAGE_HKD_PER_GB_MONTH = 0.6

ESTIMATE_NOTE = (
    "Estimate only: extrapolated from the supplied sample metrics/assumptions. "
    "Not measured production GPU or storage evidence; run a real pilot sample "
    "and record its evidence before approving full backfill."
)


class BenchmarkInputError(ValueError):
    """Invalid or incomplete benchmark input."""


def _number(
    metrics: dict[str, Any],
    key: str,
    *,
    default: float | None = None,
    minimum: float | None = 0.0,
    integer: bool = False,
) -> float | int:
    value = metrics.get(key)
    if value is None:
        if default is None:
            raise BenchmarkInputError(f"missing required metric: {key}")
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BenchmarkInputError(f"{key} must be a number")
    try:
        numeric = float(value)
    except (OverflowError, ValueError):
        raise BenchmarkInputError(f"{key} must be finite") from None
    if not math.isfinite(numeric):
        raise BenchmarkInputError(f"{key} must be finite")
    if minimum is not None and numeric < minimum:
        raise BenchmarkInputError(f"{key} must be >= {minimum}")
    if integer:
        if numeric != int(numeric):
            raise BenchmarkInputError(f"{key} must be an integer")
        return int(numeric)
    return numeric


def evaluate(
    metrics: dict[str, Any],
    *,
    sample_files: int,
) -> dict[str, Any]:
    """Compute extrapolated cost/storage/time and the budget gate decision."""
    if isinstance(sample_files, bool) or not isinstance(sample_files, int) or sample_files <= 0:
        raise BenchmarkInputError("--sample must be a positive integer")
    if not isinstance(metrics, dict):
        raise BenchmarkInputError("metrics must be a JSON object")

    declared_sample = metrics.get("sample_files")
    if declared_sample is not None:
        if (
            isinstance(declared_sample, bool)
            or not isinstance(declared_sample, int)
            or declared_sample != sample_files
        ):
            raise BenchmarkInputError(
                "metrics sample_files does not match --sample"
            )

    sample_seconds = float(
        _number(metrics, "sample_seconds", minimum=0.0)
    )
    if sample_seconds <= 0:
        raise BenchmarkInputError("sample_seconds must be positive")
    sample_original_bytes = int(
        _number(metrics, "sample_original_bytes", minimum=1.0, integer=True)
    )
    sample_derived_bytes = int(
        _number(
            metrics,
            "sample_derived_bytes",
            default=0,
            minimum=0.0,
            integer=True,
        )
    )
    sample_index_bytes = int(
        _number(
            metrics,
            "sample_index_bytes",
            default=0,
            minimum=0.0,
            integer=True,
        )
    )

    total_files_raw = metrics.get("total_files")
    total_bytes_raw = metrics.get("total_original_bytes")
    total_gb_raw = metrics.get("total_original_gb")
    if total_files_raw is None and total_bytes_raw is None and total_gb_raw is None:
        total_files: int | None = None
        total_original_bytes: int | None = None
        extrapolation_scope = "sample_only"
    else:
        extrapolation_scope = "library"
        if total_files_raw is None:
            total_files = None
        elif (
            isinstance(total_files_raw, bool)
            or not isinstance(total_files_raw, int)
            or total_files_raw <= 0
        ):
            raise BenchmarkInputError("total_files must be a positive integer")
        else:
            total_files = total_files_raw
        if total_bytes_raw is not None and total_gb_raw is not None:
            raise BenchmarkInputError(
                "provide only one of total_original_bytes or total_original_gb"
            )
        if total_bytes_raw is not None:
            if (
                isinstance(total_bytes_raw, bool)
                or not isinstance(total_bytes_raw, int)
                or total_bytes_raw <= 0
            ):
                raise BenchmarkInputError(
                    "total_original_bytes must be a positive integer"
                )
            total_original_bytes = total_bytes_raw
        elif total_gb_raw is not None:
            gb_value = float(
                _number(metrics, "total_original_gb", minimum=0.000001)
            )
            scaled = gb_value * BYTES_PER_GB
            if not math.isfinite(scaled):
                raise BenchmarkInputError("total_original_gb is too large")
            total_original_bytes = int(round(scaled))
        else:
            total_original_bytes = None

        average_sample_bytes = sample_original_bytes / sample_files
        if total_original_bytes is None and total_files is not None:
            total_original_bytes = int(
                round(total_files * average_sample_bytes)
            )
        elif total_files is None and total_original_bytes is not None:
            total_files = max(
                1, int(round(total_original_bytes / average_sample_bytes))
            )

    if total_files is None:
        total_files = sample_files
    if total_original_bytes is None:
        total_original_bytes = sample_original_bytes

    gpu_hourly_hkd = float(
        _number(
            metrics,
            "gpu_hourly_hkd",
            default=DEFAULT_GPU_HOURLY_HKD,
            minimum=0.0,
        )
    )
    burst_overhead_hkd = float(
        _number(metrics, "burst_overhead_hkd", default=0.0, minimum=0.0)
    )
    vps_monthly_hkd = float(
        _number(
            metrics,
            "vps_monthly_hkd",
            default=DEFAULT_VPS_MONTHLY_HKD,
            minimum=0.0,
        )
    )
    backup_monthly_hkd = float(
        _number(
            metrics,
            "backup_monthly_hkd",
            default=DEFAULT_BACKUP_MONTHLY_HKD,
            minimum=0.0,
        )
    )
    storage_hkd_per_gb_month = float(
        _number(
            metrics,
            "storage_hkd_per_gb_month",
            default=DEFAULT_STORAGE_HKD_PER_GB_MONTH,
            minimum=0.0,
        )
    )
    one_time_cap_hkd = float(
        _number(
            metrics,
            "one_time_cap_hkd",
            default=HARD_ONE_TIME_CAP_HKD,
            minimum=0.0,
        )
    )
    if one_time_cap_hkd > HARD_ONE_TIME_CAP_HKD:
        raise BenchmarkInputError(
            f"one-time cap cannot exceed the hard HKD {int(HARD_ONE_TIME_CAP_HKD)} cap"
        )
    if one_time_cap_hkd <= 0:
        raise BenchmarkInputError("one_time_cap_hkd must be positive")
    monthly_budget_hkd = float(
        _number(
            metrics,
            "monthly_budget_hkd",
            default=DEFAULT_MONTHLY_BUDGET_HKD,
            minimum=0.0,
        )
    )
    if monthly_budget_hkd <= 0:
        raise BenchmarkInputError("monthly_budget_hkd must be positive")

    seconds_per_file = sample_seconds / sample_files
    estimated_total_seconds = seconds_per_file * total_files
    estimated_total_hours = estimated_total_seconds / 3600.0
    estimated_burst_cost_hkd = (
        estimated_total_hours * gpu_hourly_hkd + burst_overhead_hkd
    )

    derived_ratio = sample_derived_bytes / sample_original_bytes
    try:
        total_original_float = float(total_original_bytes)
    except (OverflowError, ValueError):
        raise BenchmarkInputError("library byte size is too large") from None
    if not math.isfinite(total_original_float):
        raise BenchmarkInputError("library byte size is too large")
    derived_total_bytes = total_original_float * derived_ratio
    index_total_bytes = (sample_index_bytes / sample_files) * total_files
    storage_bytes = derived_total_bytes + index_total_bytes
    estimated_storage_gb = storage_bytes / BYTES_PER_GB
    monthly_cost_hkd = (
        vps_monthly_hkd
        + backup_monthly_hkd
        + estimated_storage_gb * storage_hkd_per_gb_month
    )

    refusal_reasons: list[str] = []
    if estimated_burst_cost_hkd > one_time_cap_hkd:
        refusal_reasons.append("one_time_cost_exceeds_cap")
    if monthly_cost_hkd > monthly_budget_hkd:
        refusal_reasons.append("monthly_cost_exceeds_budget")
    passed = not refusal_reasons
    gate = "GO" if passed else "REFUSE"
    status = "PASS" if passed else "REFUSE"
    return {
        "mode": "estimate",
        "measured": False,
        "note": ESTIMATE_NOTE,
        "sample_files": sample_files,
        "extrapolation_scope": extrapolation_scope,
        "inputs": {
            "sample_files": sample_files,
            "sample_seconds": sample_seconds,
            "sample_original_bytes": sample_original_bytes,
            "sample_derived_bytes": sample_derived_bytes,
            "sample_index_bytes": sample_index_bytes,
            "total_files": total_files,
            "total_original_bytes": total_original_bytes,
            "gpu_hourly_hkd": gpu_hourly_hkd,
            "burst_overhead_hkd": burst_overhead_hkd,
            "vps_monthly_hkd": vps_monthly_hkd,
            "backup_monthly_hkd": backup_monthly_hkd,
            "storage_hkd_per_gb_month": storage_hkd_per_gb_month,
            "one_time_cap_hkd": one_time_cap_hkd,
            "monthly_budget_hkd": monthly_budget_hkd,
        },
        "metrics": {
            "seconds_per_file": seconds_per_file,
            "derived_to_original_ratio": derived_ratio,
            "index_bytes_per_file": sample_index_bytes / sample_files,
            "derived_total_bytes": derived_total_bytes,
            "index_total_bytes": index_total_bytes,
        },
        "estimated_total_hours": estimated_total_hours,
        "estimated_burst_cost_hkd": estimated_burst_cost_hkd,
        "estimated_storage_gb": estimated_storage_gb,
        "monthly_cost_hkd": monthly_cost_hkd,
        "one_time_budget_cap_hkd": one_time_cap_hkd,
        "monthly_budget_threshold_hkd": monthly_budget_hkd,
        "gate": gate,
        "status": status,
        "pass": passed,
        "refusal_reasons": refusal_reasons,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Offline sample benchmark extrapolation and HKD budget gate "
            "(estimates only; never calls Drive or a provider)."
        )
    )
    parser.add_argument(
        "--sample",
        type=int,
        required=True,
        help="Number of files in the sample (positive integer)",
    )
    parser.add_argument(
        "--metrics-json",
        default=None,
        help="Inline JSON object of sample metrics/assumptions",
    )
    parser.add_argument(
        "--metrics-file",
        default=None,
        help="Path to a JSON file of sample metrics/assumptions",
    )
    parser.add_argument("--sample-seconds", type=float, default=None)
    parser.add_argument("--sample-original-bytes", type=int, default=None)
    parser.add_argument("--sample-derived-bytes", type=int, default=None)
    parser.add_argument("--sample-index-bytes", type=int, default=None)
    parser.add_argument(
        "--total-files",
        "--library-files",
        dest="total_files",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--total-original-bytes",
        "--library-original-bytes",
        dest="total_original_bytes",
        type=int,
        default=None,
    )
    parser.add_argument("--total-original-gb", type=float, default=None)
    parser.add_argument("--gpu-hourly-hkd", type=float, default=None)
    parser.add_argument("--burst-overhead-hkd", type=float, default=None)
    parser.add_argument("--vps-monthly-hkd", type=float, default=None)
    parser.add_argument("--backup-monthly-hkd", type=float, default=None)
    parser.add_argument("--storage-hkd-per-gb-month", type=float, default=None)
    parser.add_argument(
        "--one-time-cap-hkd",
        type=float,
        default=None,
        help="One-time cap (hard maximum HKD 12000)",
    )
    parser.add_argument(
        "--monthly-budget-hkd",
        type=float,
        default=None,
        help="Monthly budget threshold (default HKD 300)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to also write the JSON evidence",
    )
    return parser


def _merge_metrics(args: argparse.Namespace) -> dict[str, Any]:
    if args.metrics_json is not None and args.metrics_file is not None:
        raise BenchmarkInputError(
            "provide only one of --metrics-json or --metrics-file"
        )
    loaded: dict[str, Any] = {}
    if args.metrics_json is not None:
        try:
            parsed = json.loads(args.metrics_json)
        except ValueError as exc:
            raise BenchmarkInputError(f"invalid --metrics-json: {exc}") from None
        if not isinstance(parsed, dict):
            raise BenchmarkInputError("--metrics-json must be a JSON object")
        loaded = parsed
    elif args.metrics_file is not None:
        path = Path(args.metrics_file)
        try:
            parsed = json.loads(path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise BenchmarkInputError(f"unable to read metrics file: {exc}") from None
        except ValueError as exc:
            raise BenchmarkInputError(f"invalid metrics file JSON: {exc}") from None
        if not isinstance(parsed, dict):
            raise BenchmarkInputError("metrics file must contain a JSON object")
        loaded = parsed

    merged: dict[str, Any] = dict(loaded)
    for key in (
        "sample_seconds",
        "sample_original_bytes",
        "sample_derived_bytes",
        "sample_index_bytes",
        "total_files",
        "total_original_bytes",
        "total_original_gb",
        "gpu_hourly_hkd",
        "burst_overhead_hkd",
        "vps_monthly_hkd",
        "backup_monthly_hkd",
        "storage_hkd_per_gb_month",
        "one_time_cap_hkd",
        "monthly_budget_hkd",
    ):
        value = getattr(args, key, None)
        if value is not None:
            merged[key] = value
    return merged


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.sample <= 0:
            raise BenchmarkInputError("--sample must be a positive integer")
        if args.one_time_cap_hkd is not None and args.one_time_cap_hkd > HARD_ONE_TIME_CAP_HKD:
            raise BenchmarkInputError(
                f"--one-time-cap-hkd cannot exceed the hard HKD "
                f"{int(HARD_ONE_TIME_CAP_HKD)} cap"
            )
        metrics = _merge_metrics(args)
        result = evaluate(metrics, sample_files=args.sample)
    except BenchmarkInputError as exc:
        print(f"benchmark error: {exc}", file=sys.stderr)
        return 2

    output_text = json.dumps(result, indent=2, sort_keys=True)
    print(output_text)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output_text + "\n", encoding="utf-8")
    if result["pass"]:
        print(
            "Benchmark gate: PASS (GO) — estimate only; not measured GPU evidence",
            file=sys.stderr,
        )
        return 0
    reasons = ", ".join(result["refusal_reasons"])
    print(
        f"Benchmark gate: REFUSE ({reasons}) — do not start full backfill",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
