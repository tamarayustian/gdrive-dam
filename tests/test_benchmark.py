"""Offline tests for the sample benchmark budget gate and deploy scripts."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "benchmark_sample.py"
BACKUP_SCRIPT = ROOT / "scripts" / "backup.sh"
RESTORE_SCRIPT = ROOT / "scripts" / "restore_smoke.sh"


def run_benchmark(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )


def write_metrics(tmp_path: Path, metrics: dict) -> Path:
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(metrics), encoding="utf-8")
    return path


def base_metrics(**overrides):
    metrics = {
        "sample_files": 10,
        "sample_seconds": 100.0,
        "sample_original_bytes": 1000 * 1024 * 1024,
        "sample_derived_bytes": 100 * 1024 * 1024,
        "sample_index_bytes": 10 * 1024 * 1024,
        "total_files": 100,
        "total_original_bytes": 10_000 * 1024 * 1024,
        "gpu_hourly_hkd": 20.0,
        "vps_monthly_hkd": 120.0,
        "backup_monthly_hkd": 15.0,
        "storage_hkd_per_gb_month": 0.6,
        "one_time_cap_hkd": 12000.0,
        "monthly_budget_hkd": 300.0,
    }
    metrics.update(overrides)
    return metrics


def test_benchmark_extrapolates_sample_metrics_and_outputs_evidence(tmp_path: Path):
    metrics = base_metrics()
    result = run_benchmark(
        "--sample",
        "10",
        "--metrics-file",
        str(write_metrics(tmp_path, metrics)),
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    # 10s/file * 100 files = 1000s = 0.277777... GPU-hours; * 20 HKD/hr.
    expected_hours = (100.0 / 10) * 100 / 3600
    expected_cost = expected_hours * 20.0
    # derived ratio 0.1 of 10 GiB = 1 GiB; index 1 MiB/file * 100 = 100 MiB.
    expected_storage_gb = (
        metrics["total_original_bytes"] * 0.1
        + (metrics["sample_index_bytes"] / 10) * 100
    ) / (1024**3)
    expected_monthly = (
        120.0 + 15.0 + expected_storage_gb * 0.6
    )
    assert payload["estimated_total_hours"] == pytest.approx(expected_hours)
    assert payload["estimated_burst_cost_hkd"] == pytest.approx(expected_cost)
    assert payload["estimated_storage_gb"] == pytest.approx(expected_storage_gb)
    assert payload["monthly_cost_hkd"] == pytest.approx(expected_monthly)
    assert payload["one_time_budget_cap_hkd"] == 12000.0
    assert payload["monthly_budget_threshold_hkd"] == 300.0
    assert payload["gate"] == "GO"
    assert payload["status"] == "PASS"
    assert payload["measured"] is False
    assert "estimate" in payload["note"].lower()
    assert "PASS" in result.stderr or "GO" in result.stderr


def test_benchmark_gate_boundaries_exact_cap_and_monthly_pass(tmp_path: Path):
    # Exactly HKD 12,000 one-time (1h * 12000/H) and exactly HKD 300/month.
    gb = 1024**3
    total_bytes = 300 * gb
    metrics = {
        "sample_files": 1,
        "sample_seconds": 3600.0,
        "sample_original_bytes": total_bytes,
        "sample_derived_bytes": total_bytes,
        "sample_index_bytes": 0,
        "total_files": 1,
        "total_original_bytes": total_bytes,
        "gpu_hourly_hkd": 12000.0,
        "vps_monthly_hkd": 0.0,
        "backup_monthly_hkd": 0.0,
        "storage_hkd_per_gb_month": 1.0,
        "one_time_cap_hkd": 12000.0,
        "monthly_budget_hkd": 300.0,
    }
    result = run_benchmark("--sample", "1", "--metrics-json", json.dumps(metrics))
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["estimated_burst_cost_hkd"] == pytest.approx(12000.0)
    assert payload["monthly_cost_hkd"] == pytest.approx(300.0)
    assert payload["estimated_storage_gb"] == pytest.approx(300.0)
    assert payload["gate"] == "GO"
    assert payload["status"] == "PASS"
    assert payload["refusal_reasons"] == []


def test_benchmark_refuses_over_cap_and_over_monthly_budget(tmp_path: Path):
    over_cap = base_metrics(
        sample_files=1,
        sample_seconds=3600.0,
        total_files=1,
        gpu_hourly_hkd=12000.01,
    )
    result = run_benchmark(
        "--sample",
        "1",
        "--metrics-json",
        json.dumps(over_cap),
    )
    assert result.returncode != 0
    payload = json.loads(result.stdout)
    assert payload["gate"] == "REFUSE"
    assert payload["status"] == "REFUSE"
    assert "one_time_cost_exceeds_cap" in payload["refusal_reasons"]
    assert payload["estimated_burst_cost_hkd"] > 12000.0

    # Monthly over threshold.
    gb = 1024**3
    over_month = {
        "sample_files": 1,
        "sample_seconds": 1.0,
        "sample_original_bytes": gb,
        "sample_derived_bytes": gb,
        "sample_index_bytes": 0,
        "total_files": 1,
        "total_original_bytes": gb,
        "gpu_hourly_hkd": 1.0,
        "vps_monthly_hkd": 0.0,
        "backup_monthly_hkd": 0.0,
        "storage_hkd_per_gb_month": 300.01,
        "one_time_cap_hkd": 12000.0,
        "monthly_budget_hkd": 300.0,
    }
    result = run_benchmark(
        "--sample", "1", "--metrics-json", json.dumps(over_month)
    )
    assert result.returncode != 0
    payload = json.loads(result.stdout)
    assert payload["gate"] == "REFUSE"
    assert "monthly_cost_exceeds_budget" in payload["refusal_reasons"]

    # Explicit lower monthly threshold.
    ok_month = dict(over_month)
    ok_month["storage_hkd_per_gb_month"] = 200.0
    result = run_benchmark(
        "--sample",
        "1",
        "--metrics-json",
        json.dumps(ok_month),
        "--monthly-budget-hkd",
        "150",
    )
    assert result.returncode != 0
    payload = json.loads(result.stdout)
    assert payload["monthly_budget_threshold_hkd"] == 150.0
    assert payload["monthly_cost_hkd"] == pytest.approx(200.0)
    assert payload["gate"] == "REFUSE"
    assert "monthly_cost_exceeds_budget" in payload["refusal_reasons"]


def test_benchmark_cap_is_hard_capped_at_12000_and_validates_inputs(tmp_path: Path):
    metrics = base_metrics()
    path = write_metrics(tmp_path, metrics)
    too_high = run_benchmark(
        "--sample", "10", "--metrics-file", str(path), "--one-time-cap-hkd", "13000"
    )
    assert too_high.returncode != 0
    assert "12000" in too_high.stderr

    bad_sample = run_benchmark("--sample", "0", "--metrics-file", str(path))
    assert bad_sample.returncode != 0
    assert "sample" in bad_sample.stderr.lower()

    missing_metrics = run_benchmark("--sample", "5")
    assert missing_metrics.returncode != 0
    assert "sample" in missing_metrics.stderr.lower()

    bad_json = run_benchmark("--sample", "5", "--metrics-json", "{not json")
    assert bad_json.returncode != 0

    # Huge integers must be rejected cleanly (no OverflowError traceback).
    huge_int_json = (
        '{"sample_seconds": 1, "sample_original_bytes": '
        + ("1" + "0" * 400)
        + ', "sample_derived_bytes": 0, "sample_index_bytes": 0}'
    )
    huge = run_benchmark("--sample", "1", "--metrics-json", huge_int_json)
    assert huge.returncode != 0
    assert "Traceback" not in huge.stderr
    assert "finite" in huge.stderr.lower() or "benchmark error" in huge.stderr.lower()


def test_benchmark_extrapolates_library_size_from_bytes_or_files(tmp_path: Path):
    metrics = base_metrics()
    metrics.pop("total_files")
    metrics.pop("total_original_bytes")
    # Average sample bytes/file = 100 MiB; 5000 files => explicit total files
    # extrapolates bytes automatically.
    metrics["total_files"] = 5000
    result = run_benchmark(
        "--sample", "10", "--metrics-json", json.dumps(metrics)
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["extrapolation_scope"] == "library"
    assert payload["inputs"]["total_files"] == 5000
    assert payload["inputs"]["total_original_bytes"] == pytest.approx(
        5000 * 100 * 1024 * 1024
    )

    # Sample-only when no library totals are given.
    sample_only = base_metrics()
    sample_only.pop("total_files")
    sample_only.pop("total_original_bytes")
    result = run_benchmark(
        "--sample", "10", "--metrics-json", json.dumps(sample_only)
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["extrapolation_scope"] == "sample_only"
    assert payload["inputs"]["total_files"] == 10


def test_benchmark_cli_metrics_args_and_estimate_label(tmp_path: Path):
    result = run_benchmark(
        "--sample",
        "4",
        "--sample-seconds",
        "40",
        "--sample-original-bytes",
        str(4 * 1024**3),
        "--sample-derived-bytes",
        str(1 * 1024**3),
        "--sample-index-bytes",
        "0",
        "--total-files",
        "4",
        "--total-original-bytes",
        str(4 * 1024**3),
        "--gpu-hourly-hkd",
        "10",
        "--vps-monthly-hkd",
        "50",
        "--backup-monthly-hkd",
        "10",
        "--storage-hkd-per-gb-month",
        "1",
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] == "PASS"
    assert payload["measured"] is False
    assert "estimate" in payload["note"].lower()
    assert payload["estimated_burst_cost_hkd"] == pytest.approx(40 / 3600 * 10)


def test_backup_and_restore_scripts_syntax_and_actionable_missing_tool_errors(
    tmp_path: Path,
):
    for script in (BACKUP_SCRIPT, RESTORE_SCRIPT):
        checked = subprocess.run(
            ["bash", "-n", str(script)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert checked.returncode == 0, checked.stderr
        assert SCRIPT.read_text(encoding="utf-8")

    env = {
        "PATH": str(tmp_path / "empty-bin"),
        "HOME": str(tmp_path),
        "DATABASE_URL": "postgresql+psycopg://user:pass@localhost:55432/google_drive_dam",
        "BACKUP_DIR": str(tmp_path / "backups"),
        "AGE_RECIPIENT": "age1exampleplaceholder",
    }
    (tmp_path / "empty-bin").mkdir()
    bash = "/bin/bash" if Path("/bin/bash").exists() else "/usr/bin/bash"
    result = subprocess.run(
        [bash, str(BACKUP_SCRIPT)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0
    assert "age" in (result.stderr + result.stdout).lower()

    # Restore smoke must refuse an explicit production database URL.
    restore_env = {
        **env,
        "BACKUP_FILE": str(tmp_path / "missing.age"),
        "AGE_IDENTITY_FILE": str(tmp_path / "identity.txt"),
        "RESTORE_DATABASE_URL": "postgresql://user:pass@localhost:5432/google_drive_dam",
    }
    refused = subprocess.run(
        [bash, str(RESTORE_SCRIPT)],
        env=restore_env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert refused.returncode != 0
    combined = (refused.stdout + refused.stderr).lower()
    assert "refus" in combined or "production" in combined or "prod" in combined

    # Unsafe admin target (not the postgres maintenance DB) is refused before
    # attempting to run missing tools.
    admin_env = {
        **env,
        "BACKUP_FILE": str(tmp_path / "missing.age"),
        "AGE_IDENTITY_FILE": str(tmp_path / "identity.txt"),
        "RESTORE_ADMIN_URL": "postgresql://user:pass@localhost:5432/google_drive_dam",
    }
    admin_refused = subprocess.run(
        [bash, str(RESTORE_SCRIPT)],
        env=admin_env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert admin_refused.returncode != 0
    admin_output = (admin_refused.stdout + admin_refused.stderr).lower()
    assert "postgres" in admin_output or "admin" in admin_output
    assert "traceback" not in admin_output


def test_config_enforces_budget_cap_and_positive_threshold():
    from app.config import Settings

    with pytest.raises(ValueError):
        Settings(_env_file=None, indexing_budget_cap_hkd=12000.01)
    with pytest.raises(ValueError):
        Settings(_env_file=None, indexing_budget_cap_hkd=0)
    with pytest.raises(ValueError):
        Settings(_env_file=None, monthly_budget_threshold_hkd=0)
    with pytest.raises(ValueError):
        Settings(_env_file=None, model_provider="external-ai")
    ok = Settings(
        _env_file=None,
        indexing_budget_cap_hkd=12000,
        monthly_budget_threshold_hkd=150,
    )
    assert ok.indexing_budget_cap_hkd == 12000
    assert ok.monthly_budget_threshold_hkd == 150
