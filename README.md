# ECI_NLP

Bài tập lớn môn Xử lý ngôn ngữ tự nhiên: **Document-level Event Causality Identification** (thiết lập *existence*) trên
EventStoryLine (ESC). Reproduce DiffusECI, iLIF, Dr.ECI và so sánh với các baseline RoBERTa-base, Vanilla LLM, CoT LLM.

- Manifest và mọi so sánh dùng **ESC v1.5**; ESC **v0.9** chỉ dùng để reproduce theo setting gốc của từng repo.
- Độ đo: Precision / Recall / F1 lớp nhân quả, micro-average qua 5 fold, báo cáo Intra / Inter / Intra+Inter.

## Cấu trúc

```
docs/          giao ước dữ liệu và giao diện (contracts.md)
common/        code dùng chung (Python 3.7, thư viện chuẩn)
data/          scripts/ (tải ESC, sinh manifest), manifest/ (ESC v1.5), checks/, README.md
eval/          eval.py, validate_predictions.py, tests/
models/<m>/    upstream/ (mã gốc nguyên trạng), adapters/, scripts/, SOURCE.md, CHANGES.md, SETUP.md, NOTES.md
predictions/   predictions/<model_id>/fold<k>.jsonl, llm_subset.jsonl
runs/          run card cho mỗi lần chạy (mẫu: runs/TEMPLATE.yaml)
analysis/  demo/  report/
```

## Cài đặt

- Code trong `common/`, `data/scripts/`, `eval/` chỉ cần Python ≥ 3.7, không cần cài thêm gì.
- `analysis/`, `demo/`: Python 3.10, `pip install -r requirements-common.txt`.
- Mỗi mô hình có môi trường riêng, xem `models/<m>/SETUP.md`.
- Cấu hình LLM: copy `.env.example` thành `.env`, rồi điền `LLM_PROVIDER`, `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL_NAME` và `ECI_DRIVE_DIR` phù hợp provider/model. Không commit `.env`.

## Chạy nhanh

Chạy mọi lệnh từ thư mục gốc `ECI_NLP/`:

```bash
python -m data.scripts.download_esc --version all            # tải ESC v1.5 và v0.9 vào data/raw/, kiểm tra checksum
python -m data.scripts.build_manifest --esc-version v1.5     # sinh data/manifest/
python -m common.manifest_io data/manifest                   # kiểm tra schema manifest
python -m eval.validate_predictions predictions/<model_id>/fold1.jsonl
```

## Quy trình

- `main` được bảo vệ: chỉ merge qua Pull Request, cần 1 approve. Nhánh: `tv<k>/w<tuần>-<chủ-đề>`.
- Commit: `<loại>(<phạm vi>): <mô tả>`, loại ∈ feat, fix, data, exp, docs, test, refactor, vendor, patch.
- PR có commit `vendor(...)` merge bằng **Create a merge commit**, không squash.
- Giao ước (định dạng manifest, dự đoán, run card, model ID) nằm trong [docs/contracts.md](docs/contracts.md); muốn
  đổi thì mở issue nhãn `contract-change`.
