# DiffusECI — dựng môi trường và chạy (W1-TV1-02)

Mục tiêu: người khác làm theo file này là chạy được DiffusECI trên Colab T4, không cần hỏi lại.

## Tóm tắt

| Thành phần | Giá trị |
|---|---|
| Notebook | `colab_run.ipynb` (thư mục lưu → clone → cài env → gọi script), dùng chung cho Colab và Kaggle |
| Cài env | `scripts/setup_env.sh` → Python 3.10 tại `/content/ie_env` |
| Thư viện | `scripts/requirements-colab.txt` = phần pip của `upstream/env.yaml`, đúng phiên bản (torch 2.0.1, transformers 4.30.2, pytorch-lightning 2.0.4, diffusers 0.18.2, datasets 2.13.1) |
| Chạy | `scripts/run_fold.sh <intra_inter\|intra\|inter> [tham số thêm]` |
| Dữ liệu | `tommasoc80/EventStoryLine@46edefe`, clone vào `/content/EventStoryLine` |
| Lưu trữ lâu dài | Google Drive `MyDrive/ECI_NLP/` (checkpoint, log, cache HuggingFace) |

## Các bước trên Colab

1. Mở `models/diffusECI/colab_run.ipynb` trên Colab (File → Upload notebook, hoặc mở từ GitHub).
2. Runtime → Change runtime type → **T4 GPU**.
3. **Một lần duy nhất:** tạo GitHub token để clone repo nhóm (repo private).
   - Token tạo trong cài đặt **tài khoản cá nhân**, không phải trang Settings của repo (chỉ chủ repo vào được).
   - Repo thuộc tài khoản cá nhân `Tuna-ble`, thành viên khác là collaborator → token *fine-grained* thường không chọn được repo này → dùng token **classic**:
     https://github.com/settings/tokens → *Generate new token (classic)* → Note `colab-eci`, Expiration 60 days, scope chỉ tick **`repo`** → copy `ghp_...` (chỉ hiện một lần).
   - Trong Colab: biểu tượng 🔑 Secrets → thêm `GITHUB_TOKEN`, bật *Notebook access*.
   - Token classic `repo` truy cập mọi repo của bạn: chỉ để trong Colab Secrets, xoá token khi hết môn.
   Notebook không in token ra; sau khi clone, remote được đặt lại về URL không có token.
4. Chạy lần lượt các ô 1 → 6. Ô 5 mặc định chạy thật fold 0 với ngân sách 600 phút; đặt `SMOKE = True` để chạy thử 1 epoch (xem dưới).

## Biến môi trường của `run_fold.sh`

| Biến | Bắt buộc | Mặc định | Ý nghĩa |
|---|---|---|---|
| `ESC_DIR` | ✔ | | `.../EventStoryLine/annotated_data/v0.9` (hoặc `v1.5`) |
| `ECI_DRIVE_DIR` | ✔ | | thư mục lưu lâu dài, vd. `/content/drive/MyDrive/ECI_NLP` |
| `PYTHON` | | `python` | python của env: `/content/ie_env/bin/python` |
| `N_FOLD` | | `1` | số fold chạy (1 = fold 0, mức bắt buộc; 5 = đủ) |
| `MODEL` | | `roberta-large` cho reproduce, `roberta-base` cho manifest hoặc baseline | backbone theo quyết định của TV4 ở NOTES mục 12 |
| `RUN_TAG` | | ngày-giờ | hậu tố tên thư mục run |
| `CACHE_ROOT` | | `/content/cache` | cache dữ liệu đã token hoá (để local cho nhanh, tự tạo lại được) |
| `DIFFUSECI_SKIP_TRANKIT` | | `1` | bỏ trankit (POS/dep không được dùng; `CHANGES.md` P1) |

Siêu tham số mỗi chế độ lấy từ `upstream/params.log` (ghi rõ dòng trong `run_fold.sh`). Tham số thêm ở cuối lệnh sẽ ghi đè.

## Kết quả của một lần chạy

`$ECI_DRIVE_DIR/diffusECI/runs/<v0.9|v1.5>_<mode>_<RUN_TAG>/`

| File | Nội dung |
|---|---|
| `train.log` | toàn bộ output (confusion matrix, F1 dev mỗi epoch, kết quả test) |
| `run_meta.txt` | mode, dữ liệu, commit repo, GPU, thời gian chạy, **peak VRAM**, exit status → dùng cho run card |
| `gpu_mem.csv` | VRAM mỗi 10 giây |
| `pip_freeze.txt` | phiên bản thư viện thực tế |
| `config.ini` | config đã dùng (`n_fold`, `num_labels`) |
| `result_ESL_intra_*_inter_*.log` | dòng tổng kết của `main.py` (F1 trung bình qua fold) |
| `experiments/.../fold_<k>/*.ckpt` | checkpoint tốt nhất theo F1 dev |

Đọc số: dòng `Best result is updated to (P, R, F1)` = F1 **dev** tốt nhất; `RESULT IN FOLD k` ngay sau `Testing`/`f1_test` = F1 **test** (topic 37/41) vì script luôn bật `--testing`. Cả hai đều có làm mượt +1 (NOTES mục 6), chỉ dùng để kiểm tra, không đưa vào bảng chính.

## Smoke test (W1-TV1-03)

```bash
N_FOLD=1 RUN_TAG=smoke_bs8 bash run_fold.sh intra_inter --num_epochs 1 --encoder_warm_up 0 \
  --batch_size 8 --gradient_accumulation_steps 2
```
**Batch:** lần smoke test đầu (2026-11-13, T4 15 GB, `roberta-large`, batch 16) bị `CUDA out of memory` sau khoảng 2 phút. Từ đó mặc định dùng `--batch_size 8 --gradient_accumulation_steps 2` (batch hiệu dụng 16 như tác giả, số bước optimizer và lịch learning rate giữ nguyên). Ghi điều này vào run card và mục giải thích chênh lệch.
1 epoch **có** diffusion (warm-up 0) → đi qua cả nhánh train diffusion, sampling DDIM lúc val và nhánh test. Kỳ vọng:
- Lần đầu: tải `roberta-large` (khoảng 1,4 GB) vào Drive, parse 258 tài liệu, token hoá khoảng 70k cặp.
- In `TRAINING AND TESTING IN FOLD 0`, thanh tiến độ train, confusion matrix dev, rồi `Testing`, `RESULT IN FOLD 0`.
- `run_meta.txt` có `exit_status: 0`, `wall_time_min`, `peak_vram_mib`.

**Kết quả smoke test 2026-11-13** (`v0.9_intra_inter_smoke_bs8`, T4, commit `b73dbfe`):

| | Giá trị |
|---|---|
| 1 epoch (train 6.161 bước + val 1.480 batch) | khoảng 66 phút (val DDIM 100 bước chiếm khoảng 13 phút) |
| Peak VRAM | 13.165 MiB / 15.360 MiB |
| F1 dev lớp causal sau 1 epoch | 0,53 (dev 11.837 cặp, 916 causal) |
| Kết thúc | `exit_status 137`: hết RAM khi chuyển sang test → sửa bằng patch P2 (`CHANGES.md`) |

**Smoke test lần 2** (sau P2, P3 chưa có): train 52 phút (1,94 it/s), val 15 phút; tiến trình train vẫn bị kill khi chuyển sang test (sửa tiếp trong P2), nhưng checkpoint đã lưu. Test riêng bằng `LOAD_CKPT` (`v0.9_intra_inter_smoke_test_only`): 14 phút, 9.514 cặp test (544 causal), **F1 test 0,305** sau 1 epoch. Toàn bộ pipeline train → val → checkpoint → test đã chạy được.

**Dấu vân tay cách chia (sau P3), ESC v0.9:** mọi lần chạy phải in đúng các dòng này.

| Fold | Train | Dev | `dev_md5` |
|---|---|---|---|
| 0 | 186 | 47 | `0373a1c920` |
| 1 | 186 | 47 | `afebff564f` |
| 2 | 186 | 47 | `85f61273ad` |
| 3 | 187 | 46 | `eb48e70624` |
| 4 | 187 | 46 | `3451713c9e` |

**Ước lượng:** intra_inter đầy đủ 35 epoch ≈ **35–38 giờ/fold** trên T4, vượt giới hạn một phiên Colab (≤ 12 giờ). Cần resume (W2) và chốt nguồn GPU với nhóm.

## Chạy nhiều phiên (resume, patch P4)

Một fold đầy đủ dài hơn một phiên (≤ 12 giờ), nên chạy theo phiên:

```bash
RUN_TAG=fold0 DIFFUSECI_TIME_BUDGET_MIN=600 bash run_fold.sh intra_inter --batch_size 8 --gradient_accumulation_steps 2
```
- Hết ngân sách → dừng sau epoch đang chạy, `exit_status: 3`, in `PAUSED`. Phiên sau chạy **đúng lệnh đó, cùng `RUN_TAG`** → tiếp từ `last.ckpt`. Đủ epoch → tự test.
- `DIFFUSECI_TIME_BUDGET_MIN`: để dư cho chuẩn bị dữ liệu (~5 phút), test (~15 phút) và một epoch (~66 phút). Với phiên 12 giờ: 600.
- Mỗi phiên thêm một khối `=== session N ===` vào `run_meta.txt`, nối tiếp `train.log`, ghi `gpu_mem_sN.csv` / `ram_mem_sN.csv` riêng.
- Kiểm tra dòng `[ESL split] fold 0 ... dev_md5` giống nhau ở mọi phiên.
- `last.ckpt` khoảng 5 GB; mang sang máy/tài khoản khác thì chép cả thư mục run.
- **Không đổi nền tảng giữa chừng một run** (Colab ↔ Kaggle). `last.ckpt` lưu đường dẫn tuyệt đối của checkpoint tốt nhất; đổi thư mục run thì Lightning không khôi phục được việc theo dõi checkpoint tốt nhất, và bước test có thể nạp sai epoch. Trên cùng nền tảng, notebook luôn đặt thư mục run ở cùng một đường dẫn.

## Chạy trên Kaggle (W2-TV1-01)

Kaggle không có Drive. Thư mục lưu là `/kaggle/working/ECI_NLP` (`ECI_DRIVE_DIR`), được giữ lại thành **output** khi commit notebook. Repo, env, dữ liệu và cache để ở `/tmp`.

1. Import `models/diffusECI/colab_run.ipynb` (File → Import Notebook, hoặc link GitHub).
2. Settings: Accelerator **GPU T4** (không dùng P100), **Internet on** (tài khoản phải xác minh số điện thoại).
3. Add-ons → Secrets → thêm `GITHUB_TOKEN` (token classic như mục Colab), tick cho notebook này.
4. **Phiên 1:** Save Version → **Save & Run All (Commit)**. Notebook chạy nền tối đa 12 giờ, không cần mở trình duyệt. Hết 600 phút thì dừng ở ranh giới epoch (`PAUSED`, exit 3). Output gồm `ECI_NLP/diffusECI/runs/v0.9_intra_inter_fold0/` (có `last.ckpt`).
5. **Phiên k+1:** Add Input → Your Work → chọn notebook này (bản output mới nhất) → Save & Run All. Ô 2 tự chép thư mục run từ `/kaggle/input` về `/kaggle/working/ECI_NLP/...` (đúng đường dẫn cũ), ô 5 chạy tiếp cùng `RUN_TAG = fold0`. Kiểm tra `train.log` có dòng `[resume] continuing from ...` và `dev_md5 0373a1c920` cho fold 0.
6. Train đủ epoch thì tự test. F1 test nằm ở dòng `RESULT IN FOLD 0` trong `train.log`; `run_meta.txt` có thời gian từng phiên để điền run card `runs/diffusECI_repro_fold1.yaml`.

Lưu ý:
- Hạn mức GPU Kaggle theo tuần, xem ở trang Settings của tài khoản. Một fold intra_inter (35 epoch, khoảng 35–38 giờ) cần nhiều phiên, có thể kéo sang tuần sau.
- Mang run sang tài khoản khác: xem mục dưới.
- Output tối đa khoảng 20 GB: một run dùng khoảng 7 GB (`last.ckpt` khoảng 5 GB và checkpoint tốt nhất chỉ có trọng số). Đừng giữ quá hai run trong `/kaggle/working`.

## Chuyển run sang tài khoản TV3 (quyết định của TV4, 2026-11-14)

Khi tài khoản TV1 hết quota GPU tuần, TV3 chạy tiếp **cùng run** bằng tài khoản Kaggle của TV3. Mọi tài khoản Kaggle đều dùng cùng đường dẫn `/kaggle/working/ECI_NLP`, nên `last.ckpt` resume được bình thường.

**Quy tắc:** mỗi lúc chỉ **một** phiên chạy. Phiên mới luôn lấy input là output của **phiên mới nhất**, dù phiên đó do ai chạy. Hai người chạy song song từ cùng một output sẽ tách run thành hai nhánh, và một nhánh phải bỏ.

**TV1 (một lần):** mở notebook `diffuseci-fold0` → **Share** → thêm tài khoản Kaggle của TV3, quyền **Can edit**.

**TV3 (mỗi phiên):**
1. Tạo GitHub token classic của chính TV3 (scope `repo`; TV3 phải là collaborator của repo). Trên Kaggle: Add-ons → Secrets → `GITHUB_TOKEN`, tick cho notebook. Secret gắn với từng tài khoản, nên token của TV1 không dùng được.
2. Settings: GPU T4, Internet on.
3. Add Input → Notebook output → `diffuseci-fold0`, bản output **mới nhất**. Bỏ input của các bản cũ, nếu có.
4. Không sửa gì trong notebook (`RUN_TAG = fold0`, `ESC_DIR` v0.9) → Save Version → Save & Run All. Phiên này dùng quota của TV3.
5. Báo nhóm khi bắt đầu và khi kết thúc phiên, kèm số epoch đã xong (dòng `[resume] PAUSED at epoch ...` cuối `train.log`).

**Nếu Add Input không thấy output** (notebook chưa share được): TV1 tải thư mục `ECI_NLP/` từ tab Output về máy → kaggle.com/datasets → New Dataset (Private) → tải lên, **giữ nguyên cấu trúc thư mục** `ECI_NLP/diffusECI/runs/v0.9_intra_inter_fold0/...` → Settings của dataset → Share với TV3. TV3 Add Input dataset đó. Ô 2 tìm `ECI_NLP/diffusECI/runs/*` ở mọi input và lấy bản có nhiều phiên nhất.

**Kiểm tra sau mỗi phiên:** `run_meta.txt` có thêm khối `=== session N ===`; `train.log` có `dev_md5 0373a1c920` và dòng `[resume] continuing from .../last.ckpt`. Run card ghi số phiên của từng tài khoản (tổng thời gian train cộng dồn qua các phiên).

## Chỉ test từ checkpoint có sẵn

```bash
LOAD_CKPT=/content/drive/MyDrive/ECI_NLP/diffusECI/runs/<run>/experiments/<...>/fold_0/<file>.ckpt RUN_TAG=<run>_test bash run_fold.sh intra_inter --batch_size 8
```
Không train; chạy `main.py --testing --load_checkpoint` trên topic 37/41. Dùng khi lần chạy train xong nhưng hỏng ở bước test.

## Sự cố thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| `CUDA out of memory` | thêm `--batch_size 8 --gradient_accumulation_steps 2` (giữ batch hiệu dụng 16), ghi vào run card |
| `exit_status: 137` (bị kill, hết RAM thường) | đã sửa cho bước test (P2); nếu checkpoint đã có thì chạy chỉ test bằng `LOAD_CKPT` |
| Colab/Kaggle ngắt giữa chừng | chạy lại đúng lệnh, cùng `RUN_TAG` → tiếp từ `last.ckpt` của epoch cuối đã xong (mục *Chạy nhiều phiên*, patch P4) |
| Đổi `ESC_DIR` (v0.9 ↔ v1.5) hoặc `MODEL` | cache tự tách theo `<data>_<model>`; cache JSON nằm trong `ESC_DIR/cache/` nên cũng tách theo phiên bản |
| Sửa code đọc dữ liệu | xoá `/content/cache/diffusECI/` và `/content/EventStoryLine/annotated_data/<ver>/cache/` |
| Cảnh báo `num_workers=8` | Colab có 2 CPU; chỉ là cảnh báo |
| `git failed` ở ô 3 | kiểm tra secret `GITHUB_TOKEN` và quyền đọc repo |

## Vì sao dùng `uv` thay vì `condacolab`

Kế hoạch ban đầu ghi `condacolab`. Phần conda trong `env.yaml` chỉ là thư viện hệ thống của Python 3.10 (libgcc, openssl…); toàn bộ thư viện ML nằm ở phần pip. `uv venv --python 3.10` + cài đúng phần pip với `--no-deps` cho cùng bộ phiên bản, **không cần khởi động lại kernel** (condacolab bắt buộc restart, làm hỏng "Run all") và nhanh hơn. Nếu cần đúng conda: `pip install condacolab; condacolab.install()` → sau restart: `mamba create -n ie_env python=3.10.12` → `/usr/local/envs/ie_env/bin/pip install --no-deps -r requirements-colab.txt`.

## Chạy ngoài Colab (máy có GPU NVIDIA, Linux/WSL)

```bash
bash scripts/setup_env.sh ~/ie_env
git clone https://github.com/tommasoc80/EventStoryLine.git ~/EventStoryLine && git -C ~/EventStoryLine checkout 46edefe
PYTHON=~/ie_env/bin/python ESC_DIR=~/EventStoryLine/annotated_data/v0.9 ECI_DRIVE_DIR=~/eci_runs CACHE_ROOT=~/eci_cache \
  bash scripts/run_fold.sh intra_inter --num_epochs 1 --encoder_warm_up 0
```
