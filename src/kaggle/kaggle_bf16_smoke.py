"""Kiểm tra mô hình F1 của CD3 trên GPU Kaggle bằng dữ liệu giả lập (không cần LO_V3_1).

Chạy forward/backward với đúng cách autocast bf16 + GradScaler của model/shared_phase.py,
rồi chạy lại bằng fp32, cho RNN, LSTM, GRU, BiLSTM. Ghi loại GPU, phiên bản PyTorch,
lỗi (nếu có) và thời gian mỗi bước; ước lượng thời gian một epoch của LO W1.

python kaggle_bf16_smoke.py --cd3-root /kaggle/working/cd3 --out bf16_smoke.json
Khi đã có feature_layout.json của một run thật, truyền --dynamic-dim, --static-dim đúng.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback

W1_TRAIN_ROWS = 1_787_557          # khối A (Bảng 5.3 của Review-2026-11-15)
W1_VALIDATION_ROWS = 78_090        # khối B, chấm ở 4 prefix mỗi epoch


def run_mode(torch, nn, build, architecture, mode, args, device):
    """Trả về (thời gian trung bình mỗi bước huấn luyện, bf16 có thực sự bật không)."""
    torch.manual_seed(0)
    model = build(args.dynamic_dim, args.static_dim, 3, architecture, hidden_size=128, num_layers=1,
                  dropout=0.3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    use_amp = mode == "bf16_amp" and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = nn.CrossEntropyLoss()
    dx = torch.randn(args.batch_size, 4, args.dynamic_dim, device=device)
    sx = torch.randn(args.batch_size, args.static_dim, device=device)
    target = torch.randint(0, 3, (args.batch_size,), device=device)
    timings = []
    for step in range(args.warmup + args.steps):
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(dx, sx)
            loss = sum(criterion(logits[:, i].float(), target) for i in range(logits.size(1))) / logits.size(1)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if step >= args.warmup:
            timings.append(time.perf_counter() - started)
    if not math.isfinite(loss.item()):
        raise FloatingPointError(f"non-finite loss {loss.item()}")
    return sum(timings) / len(timings), use_amp


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cd3-root", required=True)
    ap.add_argument("--dynamic-dim", type=int, default=86, help="2 x số base động + 4 mặt nạ + 2 kênh thời gian")
    ap.add_argument("--static-dim", type=int, default=13)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out", default="bf16_smoke.json")
    args = ap.parse_args(argv)
    sys.path.insert(0, args.cd3_root)
    import torch
    from torch import nn
    from model.architectures import build_shared_phase_model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = {"torch": torch.__version__, "device": str(device),
              "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
              "compute_capability": list(torch.cuda.get_device_capability(0)) if device.type == "cuda" else None,
              "is_bf16_supported": bool(torch.cuda.is_bf16_supported()) if device.type == "cuda" else None,
              "batch_size": args.batch_size, "dynamic_dim": args.dynamic_dim, "static_dim": args.static_dim,
              "results": []}
    steps_per_epoch = math.ceil(W1_TRAIN_ROWS / args.batch_size)
    for architecture in ("rnn", "lstm", "gru", "bilstm"):
        for mode in ("bf16_amp", "fp32"):
            row = {"architecture": architecture, "mode": mode}
            try:
                seconds, amp_active = run_mode(torch, nn, build_shared_phase_model, architecture, mode, args, device)
                row.update({"ok": True, "bf16_active": amp_active, "seconds_per_train_step": seconds,
                            "estimated_train_minutes_per_epoch_W1": seconds * steps_per_epoch / 60})
            except Exception as error:  # báo cáo lỗi của từng chế độ, không bỏ qua im lặng
                row.update({"ok": False, "error": f"{type(error).__name__}: {error}",
                            "traceback_tail": traceback.format_exc().splitlines()[-3:]})
            report["results"].append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    report["note"] = (f"Ước lượng chỉ tính {steps_per_epoch} bước huấn luyện mỗi epoch; chưa tính chấm validation "
                      f"({W1_VALIDATION_ROWS} dòng x 4 prefix) và đọc dữ liệu.")
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    return 0 if all(r["ok"] for r in report["results"] if r["mode"] == "fp32") else 1


if __name__ == "__main__":
    sys.exit(main())
