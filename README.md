## 1. Data Source

- This project uses the `LO_V3_1` release from the CD3 repository.
- All datasets are stored privately on Kaggle and are not redistributed.

## 2. CD3 Reference Version

- Fork: `https://github.com/trankimanh25/CD3` (branch `ksgan/CN-23520079-AnhTTK-HuongLTT`, based on `CD3 main` commit `acd11c1`).

## 3. How to Run (Kaggle)

```bash
# Clone fork and run bf16 smoke test
git clone -b ksgan/CN-23520079-AnhTTK-HuongLTT [https://github.com/trankimanh25/CD3](https://github.com/trankimanh25/CD3) /kaggle/working/cd3
python src/kaggle/kaggle_bf16_smoke.py --cd3-root /kaggle/working/cd3 --out bf16_smoke_T4.json

# Run unit tests (21 tests)
CD3_ROOT=/kaggle/working/cd3 PYTHONPATH=src/intake:src/kaggle:/kaggle/working/cd3 \
  python -m pytest -v tests/ /kaggle/working/cd3/tests/test_ksgan.py

# Run F1 parity check (requires Kaggle Secret: LO_PREDICTION_SALT)
python src/kaggle/run_f1_kaggle.py \
  --cd3-root /kaggle/working/cd3 \
  --identity <path>/lo_v3_1_release_manifest.json \
  --train <V1>/train.parquet \
  --validation <V1>/validation.parquet \
  --test-root <V1> \
  --pipeline-id V1 --model-name LSTM --seed 42 --out runs/
```
