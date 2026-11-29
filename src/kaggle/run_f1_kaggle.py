"""Chạy một ô F1 của CD3 (LO, một cửa sổ, một pipeline, một mô hình, một seed) trên Kaggle.

Theo đúng trình tự của modal_jobs/model_app.py::train_temporal: fit_layout trên TRAIN,
seed theo vai trò, train_shared_checkpoint với tham số đã khóa trong release_core, rồi
suy luận một lần trên test prefix P1-P4. Không chép hay viết lại vòng huấn luyện.

Đầu ra trong --out/<run_id>/:
  manifest.json, train_history.parquet, feature_layout.json, validation_metrics.json,
  predictions/VALIDATION_Pk.parquet (đọc được),
  sealed_test/TEST_Pk.parquet (dự đoán test; không đọc độ đo cho tới 18/01/2027).
Mã enrollment được băm bằng muối riêng của nhóm (biến môi trường LO_PREDICTION_SALT).

python run_f1_kaggle.py --cd3-root /kaggle/working/cd3 --identity lo_v3_1_release_manifest.json \
  --train <V1>/train.parquet --validation <V1>/validation.parquet --test-root <V1> \
  --pipeline-id V1 --model-name LSTM --seed 42 --out runs/
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

IDENTITY_FIELDS = ("release_id", "split_registry_id", "split_version", "phase_version",
                   "feature_dictionary_version", "label_rule_version", "label_threshold_set")
CLASSES = ("I/D", "G", "E")
ARCHITECTURES = {"RNN": "rnn", "LSTM": "lstm", "GRU": "gru", "BILSTM": "bilstm"}
PHASES = ("P1", "P2", "P3", "P4")


def role_seed(master_seed: int, role: str, *, task: str, window: str, pipeline_id: str, model_name: str) -> int:
    """Giống modal_jobs/model_app.py::_role_seed (không import được vì cần Modal)."""
    payload = f"{master_seed}|{role}|{task}|{window}|{pipeline_id}|{model_name}".encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:8], 16) % (2**31 - 1)


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def git_commit(root: str) -> str | None:
    try:
        return subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def prediction_frame(pd, prediction, source, *, split, phase, salt, meta):
    ids = source["enrollment_id"].astype("string")
    frame = pd.DataFrame({
        "enrollment_id_hash": ids.map(lambda v: hashlib.sha256(f"{salt}|{v}".encode()).hexdigest()).to_numpy(),
        "eval_split": split, "prediction_phase": phase,
        "y_true": [f"c{x}" for x in prediction["y_true"]], "y_pred": [f"c{x}" for x in prediction["y_pred"]],
        **meta})
    for index in range(prediction["probabilities"].shape[1]):
        frame[f"prob_c{index}"] = prediction["probabilities"][:, index]
    for column in ("context__offering_id", "context__temporal_strict_P1", "context__temporal_strict_P2",
                   "context__temporal_strict_P3", "context__temporal_strict_P4"):
        if column in source:
            frame[column.removeprefix("context__")] = source[column].to_numpy()
    return frame


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cd3-root", required=True)
    ap.add_argument("--identity", type=Path, required=True)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--validation", type=Path, required=True)
    ap.add_argument("--test-root", type=Path, required=True, help="thư mục chứa test_P1..test_P4.parquet")
    ap.add_argument("--window", default="W1", choices=("W1", "W2", "W3"))
    ap.add_argument("--pipeline-id", required=True)
    ap.add_argument("--model-name", required=True, choices=tuple(ARCHITECTURES))
    ap.add_argument("--seed", type=int, required=True, choices=(42, 43, 44))
    ap.add_argument("--precision", default="bf16_amp", choices=("bf16_amp",),
                    help="CD3 hiện chỉ có bf16; muốn fp32 phải qua PR được duyệt")
    ap.add_argument("--smoke", action="store_true", help="chỉ để thử: 2 epoch, workers 0; không phải run hợp lệ")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    sys.path.insert(0, args.cd3_root)
    import pandas as pd
    import torch
    from model.architectures import ARCHITECTURE_METADATA
    from model.data import fit_layout, static_contract_id
    from model.shared_phase import evaluate_test_prefix, train_shared_checkpoint
    from release_core.runtime_config import MODEL

    salt = os.environ.get("LO_PREDICTION_SALT")
    if not salt:
        raise RuntimeError("Đặt LO_PREDICTION_SALT bằng Kaggle Secret; không ghi muối vào mã hay manifest.")
    identity = json.loads(args.identity.read_text(encoding="utf-8"))
    if identity.get("release_id") != "LO_V3_1" or any(not identity.get(k) for k in IDENTITY_FIELDS):
        raise ValueError("Tệp định danh không phải bản phát hành LO_V3_1 đầy đủ")
    architecture = ARCHITECTURES[args.model_name]
    hparams = {k: v for k, v in MODEL.items() if k != "precision_policy"}
    if args.smoke:
        hparams.update(max_epochs=2, workers=0)
    seeds = {"master_seed": args.seed,
             "seed_model": role_seed(args.seed, "model", task="LO", window=args.window,
                                     pipeline_id=args.pipeline_id, model_name=args.model_name),
             "seed_dataloader": role_seed(args.seed, "dataloader", task="LO", window=args.window,
                                          pipeline_id=args.pipeline_id, model_name=args.model_name)}
    config = {"task": "LO", "feature_regime": "LO_FULL_EARLY", "window_id": args.window,
              "pipeline_id": args.pipeline_id, "model_name": args.model_name, "architecture": architecture,
              "model_revision": ARCHITECTURE_METADATA[architecture]["model_revision"],
              "static_feature_contract_id": static_contract_id("LO"), **seeds, **hparams,
              "precision_policy": args.precision, "smoke": args.smoke,
              "cd3_commit": git_commit(args.cd3_root), "execution_backend": "KAGGLE",
              "prediction_id_salt_sha256": hashlib.sha256(salt.encode()).hexdigest(),
              **{k: identity[k] for k in IDENTITY_FIELDS},
              "input_sha256": {"train": sha256_file(args.train), "validation": sha256_file(args.validation)}}
    run_id = hashlib.sha256(canonical(config).encode()).hexdigest()
    root = args.out / run_id
    (root / "predictions").mkdir(parents=True, exist_ok=True)
    (root / "sealed_test").mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    train = pd.read_parquet(args.train)
    validation = pd.read_parquet(args.validation)
    tests = {p: pd.read_parquet(args.test_root / f"test_{p}.parquet") for p in PHASES}
    layout = fit_layout(train, task="LO", phase_id="P4", use_masks=True)
    trained, runtime = train_shared_checkpoint(layout=layout, classes=CLASSES, train_frame=train,
                                               validation_frame=validation, architecture=architecture,
                                               seed=seeds["seed_model"], dataloader_seed=seeds["seed_dataloader"],
                                               **hparams)
    meta = {"window_id": args.window, "pipeline_id": args.pipeline_id, "model_name": args.model_name,
            "seed_index": args.seed, "run_id": run_id}
    for phase, prediction in trained["validation_predictions"].items():
        prediction_frame(pd, prediction, validation, split="VALIDATION", phase=phase, salt=salt,
                         meta=meta).to_parquet(root / "predictions" / f"VALIDATION_{phase}.parquet", index=False)
    for phase, frame in tests.items():
        _, prediction = evaluate_test_prefix(runtime["model"], frame, layout, CLASSES, phase,
                                             hparams["batch_size"], hparams["workers"], runtime["device"])
        prediction_frame(pd, prediction, frame, split="TEST", phase=phase, salt=salt,
                         meta=meta).to_parquet(root / "sealed_test" / f"TEST_{phase}.parquet", index=False)
    pd.DataFrame(trained["history"]).to_parquet(root / "train_history.parquet", index=False)
    (root / "feature_layout.json").write_text(json.dumps(layout.as_dict(), indent=2), encoding="utf-8")
    summary = {p: {"f1_macro": m["f1_macro"], "cross_entropy": m["cross_entropy"],
                   "per_class_f1": m["per_class_f1"]} for p, m in trained["validation_metrics"].items()}
    summary["best_epoch"] = trained["best_epoch"]
    (root / "validation_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    manifest = {**config, "run_id": run_id, "run_status": "SMOKE" if args.smoke else "SUCCESS",
                "best_epoch": trained["best_epoch"], "train_rows": trained["train_rows"],
                "validation_rows": trained["validation_rows"], "device": trained["device"],
                "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "torch": torch.__version__, "wall_seconds": round(time.perf_counter() - started, 1),
                "test_metrics_computed": False}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"run_id": run_id, "best_epoch": trained["best_epoch"],
                      "validation_macro_f1": {p: summary[p]["f1_macro"] for p in PHASES}}))
    return 0


def compare_parity(group: dict, reference: dict, tol: float = 0.005) -> list[str]:
    """So validation_metrics.json của nhóm với số chuẩn của CD3 (cùng ô). Trả về danh sách chênh lệch vượt ngưỡng."""
    problems = []
    for phase in PHASES:
        delta = abs(group[phase]["f1_macro"] - reference[phase]["f1_macro"])
        if delta > tol:
            problems.append(f"{phase}: |Δ Macro-F1| = {delta:.4f} > {tol}")
    if group["best_epoch"] != reference["best_epoch"]:
        problems.append(f"best_epoch {group['best_epoch']} != {reference['best_epoch']}")
    return problems


if __name__ == "__main__":
    sys.exit(main())
