# Thay đổi so với upstream

Mỗi thay đổi trong `upstream/` là một commit riêng `patch(diffusECI): ...`. Gốc: `0330e28` (xem `SOURCE.md`).

## P1 — Đường dẫn ESC và trankit lấy từ biến môi trường

**File:** `diffus_ie/data_modules/data_reader.py`, `diffus_ie/data_modules/data_preparer.py`

| Trước | Sau |
|---|---|
| `corpus_dir` cứng `/home/daclai/.../annotated_data/v1.5/` (`data_preparer.py:131`, `data_reader.py:154`) | `_esc_dir()`: đọc `ESC_DIR`, mặc định giữ đường dẫn cũ, tự thêm `/` cuối |
| Tạo trankit `Pipeline` khi import, tải 5 ngôn ngữ, `cache_dir` cứng (`data_reader.py:12-16`) | `_get_pipeline(lang)`: tạo khi cần lần đầu, chỉ tải ngôn ngữ được dùng, `cache_dir` = `TRANKIT_CACHE` (mặc định `./cache/trankit`) |
| `p.posdep(...)` cho ESL và Causal-TB | `_posdep_tokens(...)`: nếu `DIFFUSECI_SKIP_TRANKIT=1` thì trả token giả (`upos='_'`, `head=0`, `deprel='_'`) |
| MECI: `p.set_active(lang)` | `p = _get_pipeline(lang)` (hành vi như cũ) |

**Lý do:** chạy được trên Colab với ESC v0.9 hoặc v1.5 mà không sửa code; tránh lỗi trankit (issue hieum98/DisfusECI#2) và tránh tải 4 ngôn ngữ không dùng.

**Ảnh hưởng tới kết quả:** không có.
- `heads/deps/pos` không được đọc ở bất kỳ đâu sau bước parse (grep, xem `NOTES.md` mục 10).
- Đã kiểm: reader sau patch (`DIFFUSECI_SKIP_TRANKIT=1`) trên ESC v0.9 cho đúng số cặp như script mô phỏng độc lập `scripts/esc_pair_stats.py`, ở cả 3 chế độ:

| Chế độ | Ví dụ | Dương cùng câu | Dương khác câu | Âm |
|---|---|---|---|---|
| `--intra --inter` | 70.634 | 1.765 | 3.845 | 65.024 |
| `--intra` | 11.002 | 1.588 | 655 | 8.759 |
| `--inter` | 61.995 | 1.763 | 3.839 | 56.393 |

**Lưu ý:** cache JSON (`<ESC_DIR>/cache/{inter}_{intra}/`) tạo ra khi bỏ trankit sẽ có POS/dep giả. Không trộn cache này với cache tạo bằng trankit thật (không ảnh hưởng huấn luyện, chỉ để file nhất quán).
