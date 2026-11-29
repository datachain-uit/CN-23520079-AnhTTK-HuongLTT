"""Kiểm thử driver F1 và smoke test bf16 trên dữ liệu giả lập, chạy bằng CPU với mã CD3 thật."""
import ast
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import kaggle_bf16_smoke as smoke
import run_f1_kaggle as drv

CD3_ROOT = os.environ.get("CD3_ROOT", "/kaggle/working/cd3")
IDENTITY = {"task": "LO", "release_id": "LO_V3_1",
            "split_registry_id": "split_registry_v3_1_scored_signal_excluded_overlap_audit_v1",
            "split_version": "v3_1", "phase_version": "wide_prefix_v3_1",
            "feature_dictionary_version": "schema_from_phase_views_v3_1",
            "label_rule_version": "lo_final_score_catalog_normalized_v3_1",
            "label_threshold_set": "CATALOG_NORMALIZED_PRIMARY_V3_1__EXCLUDE_NO_SCORED_SIGNAL"}


def v1_like_frame(n, seed, *, max_phase=4, prefix="e"):
    """Khung giống đầu ra S1 của V1: giá trị đã điền và chuẩn hóa, có mặt nạ, cờ missing, context."""
    rng = np.random.default_rng(seed)
    y = rng.choice(["I/D", "G", "E"], size=n, p=[0.8, 0.12, 0.08])
    shift = pd.Series(y).map({"I/D": 0.0, "G": 1.0, "E": 2.0}).to_numpy()
    frame = pd.DataFrame({"enrollment_id": [f"{prefix}{i}" for i in range(n)], "LO_performance_label_3": y,
                          "ex_counts": rng.normal(size=n), "gender": rng.integers(0, 3, size=n).astype(float),
                          "resource_count": rng.normal(size=n), "window_duration_seconds": rng.normal(size=n),
                          "context__offering_id": rng.choice(["o1", "o2", "o3"], size=n),
                          "context__timeline_source": "course_specific_timeline", "context__course_id": "C_1",
                          "context__duration_days": 120, "context__long_offering_flag": 0,
                          "context__label_threshold_set": IDENTITY["label_threshold_set"]})
    for p in range(1, 5):
        live = p <= max_phase
        frame[f"context__temporal_strict_P{p}"] = 1
        for base in ("watch_count", "problem_score"):
            frame[f"{base}_P{p}"] = (rng.normal(size=n) + shift * p) * live
            frame[f"missing__{base}_P{p}"] = ((rng.random(n) < 0.1) & live).astype("int8")
        for mask in ("phase_available", "video_observed_mask", "problem_observed_mask", "comment_observed_mask"):
            frame[f"{mask}_P{p}"] = int(live)
    return frame


@pytest.fixture()
def release(tmp_path, monkeypatch):
    monkeypatch.setenv("LO_PREDICTION_SALT", "salt-for-tests-only")
    v1_like_frame(600, 0).to_parquet(tmp_path / "train.parquet")
    v1_like_frame(200, 1, prefix="v").to_parquet(tmp_path / "validation.parquet")
    for k in range(1, 5):
        v1_like_frame(200, 2, max_phase=k, prefix="t").to_parquet(tmp_path / f"test_P{k}.parquet")
    (tmp_path / "id.json").write_text(json.dumps(IDENTITY))
    return tmp_path


def run(release, out, **extra):
    argv = ["--cd3-root", CD3_ROOT, "--identity", str(release / "id.json"), "--train", str(release / "train.parquet"),
            "--validation", str(release / "validation.parquet"), "--test-root", str(release),
            "--pipeline-id", "V1", "--model-name", extra.get("model", "LSTM"), "--seed", "42",
            "--out", str(out), "--smoke"]
    assert drv.main(argv) == 0
    (run_dir,) = list(Path(out).iterdir())
    return run_dir


def test_smoke_run_writes_sealed_test_and_hashed_ids(release):
    run_dir = run(release, release / "runs")
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["run_status"] == "SMOKE" and manifest["test_metrics_computed"] is False
    assert all(manifest[k] == IDENTITY[k] for k in drv.IDENTITY_FIELDS)
    assert manifest["hidden_size"] == 128 and manifest["batch_size"] == 2048 and manifest["max_epochs"] == 2
    metrics = json.loads((run_dir / "validation_metrics.json").read_text())
    assert set(drv.PHASES) <= set(metrics) and metrics["best_epoch"] in (1, 2)
    val = pd.read_parquet(run_dir / "predictions" / "VALIDATION_P1.parquet")
    assert len(val) == 200 and "enrollment_id" not in val and val["enrollment_id_hash"].str.len().eq(64).all()
    expected = hashlib.sha256(b"salt-for-tests-only|v0").hexdigest()
    assert expected in set(val["enrollment_id_hash"])
    sealed = sorted(p.name for p in (run_dir / "sealed_test").iterdir())
    assert sealed == [f"TEST_P{k}.parquet" for k in range(1, 5)]
    test = pd.read_parquet(run_dir / "sealed_test" / "TEST_P2.parquet")
    assert np.allclose(test[["prob_c0", "prob_c1", "prob_c2"]].sum(axis=1), 1.0, atol=1e-5)


def test_same_inputs_give_same_run_id_and_predictions(release):
    a = run(release, release / "a")
    b = run(release, release / "b")
    assert a.name == b.name
    pa = pd.read_parquet(a / "predictions" / "VALIDATION_P4.parquet")
    pb = pd.read_parquet(b / "predictions" / "VALIDATION_P4.parquet")
    assert np.allclose(pa["prob_c1"], pb["prob_c1"])


def test_missing_salt_is_refused(release, monkeypatch):
    monkeypatch.delenv("LO_PREDICTION_SALT")
    with pytest.raises(RuntimeError):
        run(release, release / "nosalt")


def test_role_seed_matches_cd3_runner():
    source = Path(CD3_ROOT, "modal_jobs", "model_app.py").read_text(encoding="utf-8")
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "_role_seed")
    namespace = {"hashlib": hashlib}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "model_app", "exec"), namespace)
    for seed in (42, 43, 44):
        for role in ("model", "dataloader"):
            kwargs = dict(task="LO", window="W1", pipeline_id="V17", model_name="LSTM")
            assert drv.role_seed(seed, role, **kwargs) == namespace["_role_seed"](seed, role, **kwargs)


def test_parity_comparison():
    ref = {p: {"f1_macro": 0.50} for p in drv.PHASES} | {"best_epoch": 7}
    ok = {p: {"f1_macro": 0.503} for p in drv.PHASES} | {"best_epoch": 7}
    bad = {p: {"f1_macro": 0.51} for p in drv.PHASES} | {"best_epoch": 8}
    assert drv.compare_parity(ok, ref) == []
    assert len(drv.compare_parity(bad, ref)) == 5


def test_bf16_smoke_runs_and_reports_every_architecture(tmp_path):
    out = tmp_path / "smoke.json"
    code = smoke.main(["--cd3-root", CD3_ROOT, "--batch-size", "64", "--steps", "2", "--warmup", "1",
                       "--out", str(out)])
    report = json.loads(out.read_text())
    assert code == 0 and len(report["results"]) == 8
    assert {r["architecture"] for r in report["results"]} == {"rnn", "lstm", "gru", "bilstm"}
    assert all(r["ok"] for r in report["results"] if r["mode"] == "fp32")
    # Như CD3: bf16 chỉ bật khi chạy trên GPU và ở chế độ bf16_amp.
    on_gpu = report["device"].startswith("cuda")
    assert all(r["bf16_active"] == (on_gpu and r["mode"] == "bf16_amp") for r in report["results"] if r["ok"])
