# Phần gốc và phần tự viết — TV2

- 18/12/2026 — TV4 thêm `run_backbone.py`, `kaggle_backbone.ipynb` và mở rộng hai adapter manifest để thử iLIF với `roberta-base`, giữ nguyên upstream và runner BERT.

## W5-TV2-01 — thống nhất taxonomy theo TV4, 03/12/2026

- Sửa CSV theo comment bổ sung #48: DIST chỉ khi sent_dist >= 6,
  TEMPORAL chỉ cho FP, change–gone dùng chuỗi fire ↔ gone (COREF),
  starring–musicals giữ LABEL_NOISE;COREF theo kết luận TV4; giữ gold/pred.
- Sinh lại thống kê và ví dụ trong mục iLIF từ CSV; thêm guard tương ứng
  trong make_report_section, gồm LONG_DOC chỉ khi tài liệu > 512 token.
- AI hỗ trợ đối chiếu lại 30 dòng và ngữ cảnh; ngày 03/12, TV2 xác nhận
  đã tự đọc đủ 30 dòng sau sửa và chịu trách nhiệm nội dung gán nhãn.
- Theo review #55: bỏ lời chờ review ở các ca đã chốt, nhấn chuỗi đồng
  tham chiếu Knows ↔ knows everyone, đọc JSONL bằng UTF-8 rõ ràng và ghi
  giới hạn đếm token từ của guard LONG_DOC; sinh lại ví dụ báo cáo.

## W5-TV2-03 — mục báo cáo iLIF, 03/12/2026

- `report/sections/ilif.md`: phương pháp, reproduce hai thiết lập, benchmark,
  tài nguyên và phân tích lỗi; phụ thuộc CSV gán nhãn W5-TV2-01.
- `scripts/make_report_section.py` (tự viết, AI hỗ trợ): sinh các khối số liệu
  từ scorer/evaluator, run card, lát cắt và CSV; `--check` phát hiện bảng cũ.
  Giữ văn bản diễn giải ngoài các khối sinh tự động. Không thêm phụ thuộc.
- Đối chiếu lại score/checksum của cả mười run reproduce và predictions
  benchmark; không sửa `upstream/`, không chạy GPU/API mới. Taxonomy và giả
  thuyết lỗi vẫn cần TV2/TV4 review, không coi là trace nội bộ mô hình.

## PR review và thu thập kết quả — 25/11/2026

- PR #30: test thiếu nguyên tài liệu kiểm đúng thông báo lỗi; đưa math lên đầu module, không đổi phép tính score. Review TV4 đã xác nhận scorer reproduce khớp merge_labels.py; giữ số gốc và frozen-gold đối chiếu riêng.
- PR #31: chấp nhận block hardware/time/params/llm null là n/a; missing/null measurement vẫn unknown; thêm dòng lỗi cho card không parse được, làm tròn VRAM, xuất LF và ghi giới hạn block scalar. Bảng được sinh lại sau khi đồng bộ main có #27.
- `collect_manifest_results.py` chỉ đọc Drive: xác minh receipt/server metadata và toàn bộ archive SHA256/MD5/size, lấy text evidence, không load checkpoint tensors hoặc di chuyển/xóa dữ liệu Drive.
- `import_manifest_results.py` kiểm đủ năm fold trước khi ghi deliverables: source tại commit thực tế, split/manifest/event map, raw probabilities → contract, metrics dev/test, validator và llm_subset. Run card nguyên byte giữ trong evidence; bản ở runs/ dùng link checkpoint/log truy cập được và ghi ACK epoch 30.
- `summarize_manifest_results.py` tái sinh bảng micro và xác nhận 110 cặp lệch reproduce là đúng phần test của 261 cặp đã biết.

## Drive restore throttling fix — 24/11/2026

A successful preflight used to call run() again, unnecessarily downloading the large verified snapshot a second time. The host supervisor now continues in the same local staging directory, keeping the Drive-confirmed checkpoint and worker identity checks. An explicit `verified_local_runs` recovery path can reuse a directory printed by a previous successful restore in the same runtime, after checking its card against the latest receipt; it never silently chooses arbitrary local checkpoints. The notebook exposes this option for rate-limit recovery. Drive media downloads allow seven exponential-backoff retries instead of three. Worker training/source identities, model/split/metric and snapshot format are unchanged, so existing epoch-1 snapshots remain compatible. No Google quota limits are bypassed; a revoked runtime still requires normal restore.

## Colab sequential queue — 24/11/2026

`colab_manifest.run_all` now runs the selected folds sequentially with one Google authentication, automatically restoring after the first one-epoch preflight, continuing to 30 epochs and moving to the next fold. Re-running the notebook uses each fold's existing verified restore/skip behavior. Any failed or incomplete fold stops the queue; it does not start the next fold or label the queue complete. The notebook defaults to all five folds and needs no manual FOLD/True/False edits. This changes host orchestration only, not worker training/source identities, split, metric or checkpoint format. A revoked Colab runtime still requires reopening and Run all. Queue tests mock training/Google; no new GPU result is claimed.

## Sprint 3 — 24/11/2026 (AI-assisted, CPU checks only)

- W3-TV2-01: `adapters/to_predictions.py` maps raw node indices via pinned author pickle spans and XML anchors (same W2 alignment), or via the manifest adapter event map. Independent existence pred, optional `1-P(NONE)`; duplicate/incomplete/mixed-fold inputs fail. `scripts/score_contract_reproduce.py` runs unchanged shared validator/eval on a temporary original-split/original-label manifest, with labels sourced independently from the checked W2 pair export. Frozen manifests remain unchanged. Reproduce scores match 64.00/39.76/46.79; 110 test gold differences are reported separately, not hidden.
- W3-TV2-02: `adapters/from_manifest.py` writes 13-field pickle features, node/event map, provenance hashes and original frozen splits; WordPiece bounds exclusive, CLS offset included, errors for trigger truncation past the 105-token input. Labels 0=NONE, 1=causal because G1 existence has no direction. Runner selects the existing upstream two-class-head option (`--no_of_classes 2`), preserving upstream model code; this differs from the three-class original reproduce. Forward pair order is text order, not a claim about causal direction.
- `scripts/check_manifest.py` compares generated candidates/labels with the checked author-pickle export: 70,579 pairs, no missing/extra, exactly 261 known label differences (67/194). CPU v1.5 preprocessing yields 258 documents / 66,649 pairs. No GPU training result is claimed.
- `scripts/run_manifest.py`, `scripts/colab_manifest.py`, `colab_manifest.ipynb`: fixed-topic fold training, seed 209 / 30 epochs, best by independent dev existence F1 (ties latest), test only after training, actual resource recording, epoch-boundary optimizer/scheduler/RNG resume via verified Drive snapshots. `durable_checkpoints.py` accepts manifest card names and dev predictions for epoch snapshots without creating fake test output before training finishes. New folders are separate from historical runs under the existing TV2 Drive root. Flat final predictions are included in snapshots.
- W3-TV2-03: standard-library bounded YAML/JSON run-card reader and resource table; missing historical fields are diagnostics, not filled estimates. No shared dependency added.
- W3-TV2-04: evidence-backed hypothesis table and original-vs-manifest gold crosscheck in reproduce report. W3-TV2-05 reviews already posted for #17/#18.
- Tests: real upstream collate on generated CPU features, trigger truncation guard, duplicate and whole-document omission rejection, independent original label scoring, manifest cloud snapshot roundtrip, existing durability/HTTP-308 tests, resource-card tests and shared eval tests. Five-fold contract checks use synthetic predictions only, never benchmark results. GPU preflight/resume and five actual Colab folds remain pending; no experimental PR yet.

## Sửa theo review PR #19 (19/11/2026)

Bỏ AGENTS.md gốc khỏi Git, giữ file và quy tắc riêng của TV2 ở local qua Git info/exclude (không áp đặt cho các thành viên khác). Thêm `runs/evidence/** -text` để giữ byte khi checkout Windows. Sửa UTF-8 trong test và `weights_only=False` cho checkpoint tự tạo trong test; không viết lại commit cũ `5dc08db`, các commit mới theo `loại(phạm_vi): ...`. Giữ ram_gb là dung lượng RAM, không gọi peak. Thêm suy luận dev CPU từ best epoch 22 và raw evidence: existence F1 48.87/29.06/33.36%; aggregate upstream dev khớp run GPU gốc. Adapter cấp phát CPU chỉ áp dụng trong bộ nhớ, không sửa source train/upstream hoặc số liệu test cũ.

## W2-TV2-01/03/04 — nghiệm thu thực nghiệm (19/11/2026)

TV2 chạy đủ 30 epoch T4, fold 1 seed 209 trên source `5dc08db`, resume từ epoch 1 của `20643d3`; best epoch 22 theo dev. Đã tải snapshot/receipt Drive, kiểm SHA256/MD5/size và cả 30 tập candidate/gold với pickle tác giả. Thêm script tự viết `verify_reproduce_evidence.py` (AI hỗ trợ) cho audit CPU, không sửa source model/train/scorer trong run. Lưu raw predictions, log/card/split/metrics, audit và hash vào `runs/evidence/ilif_repro_fold1/`; checkpoint binary giữ trên Drive. Run card bàn giao `runs/ilif_repro_fold1.yaml`, báo cáo cuối `report/sections/reproduce_ilif.md`: existence F1 64.00/39.76/46.79%, upstream nhạy chiều 61.67/38.09/44.90%. Điều kiện thực nghiệm đã kiểm trước mở PR; chưa merge, không tự ghi Done. Các mục “nháp/chưa chạy” bên dưới là lịch sử chuẩn bị.

## W2-TV2-05 — 17/11/2026

Khôi phục mục từ `f3ac578` sau khi nội dung NOTES/CHANGES riêng của #11 bị mất lúc gộp main; giữ nguyên các mục W2-TV2-01/03/04 phía trên. Chỉ sửa tài liệu, không đổi exporter, artifact, model hoặc source train.

Thêm `adapters/export_pairs.py` (AI hỗ trợ): đọc pickle tác giả trong env iLIF, xuất raw_label 0/1/2 và label nhị phân độc lập, giữ KFold seed 209/fold/split, source=null, chuyển biên WordPiece sang token câu pickle. Bổ sung ánh xạ doc_id và từng câu sang manifest v0.9 bằng toàn bộ chuỗi token có xử lý U+FFFD; không giả định độ lệch câu cố định. Đã kiểm ánh xạ 258/258 tài liệu bằng metadata pickle thật. Không sửa split/nhãn pickle hoặc upstream/.

18/11: tải trực tiếp artifact Colab/summary từ Drive cũ `1vpdqia0oi1Lxe4YRknL_SjfYEaHUSEQ_` và xác minh hash/counts. Thêm `xml_event` và `align_export.py`: ánh xạ 30 event không liên tục theo anchor câu/token đầu duy nhất, lấy bounding end inclusive/trigger XML và guard từ chối trường hợp không khớp. Nhãn/cặp/split giữ nguyên. Kiểm đủ 70.579 dòng / 5.334 event / 258 tài liệu; 848 lượt sửa; tổng dương 1.751 intra / 3.727 inter. Link Drive này là nguồn lịch sử của W2-TV2-05, không thay root kết quả mới đã ghi ở NOTES.

19/11, sửa theo review: UTF-8/LF ở cả hai script; summary align_export lấy fold từ input, seed truyền rõ qua `--seed`. Theo yêu cầu người dùng, commit bản chuẩn hóa tại `data/checks/ilif_pairs_fold1.jsonl` dù lớn hơn 5 MB, kèm summary và `ilif_handoff.md`; hash `b32dd18750334e1028e779ef506afcf8231d32621df5e82ebae1134b7e3c573d`, 13.815.350 byte. [PR #11](https://github.com/Tuna-ble/ECI_NLP/pull/11) đã merge tại `90e208e`; không còn chờ upload bản cuối. Khảo sát nhãn so manifest thuộc TV4; không thay nhãn pickle để ép khớp manifest.

## W2-TV2-04 — nháp báo cáo (18/11/2026)

Thêm report/sections/reproduce_ilif.md trên nhánh riêng tv2/w2-ilif-report, dựa trên nhánh reproduce@02c6987. Đối chiếu paper gốc §4.1, Table 1/4 và Appendix B: số tổng pickle khớp sau tiền xử lý; ghi rõ khác biệt giữa cấu hình mã ba lớp và existence paper. Có bảng số công bố/nhóm, hai metric cùng checkpoint, danh sách bằng chứng/giả thuyết và checklist nhập artifact. Các số reproduce chưa xác nhận để “—”; chưa có F1 mới, chưa đạt nghiệm thu thực nghiệm, không mở PR. Không sửa code/checkpoint/source train.

## Đổi Drive kết quả TV2 (18/11/2026)

Theo người dùng: đổi ROOT_FOLDER_ID của supervisor sang 1lK63fgYuxOn-9CXSiIRtGauPBSJe-x7M; cập nhật REPRODUCE.md, NOTES.md và AGENTS.md. Không đổi source model/train runner, không di chuyển/xóa artifact hoặc thay link nguồn lịch sử. Supervisor đang chạy giữ store đã tạo; root mới áp dụng ở lần gọi tiếp theo.

## W2-TV2-01 — sửa durability checkpoint (18/11/2026)

- Sửa bootstrap xác thực: ghim gcloud vào Python kernel bằng CLOUDSDK_PYTHON, kiểm CLI startup trước auth; tránh PATH trỏ vào Miniconda 3.7. Hai regression test kiểm interpreter và giữ lỗi thật khi CLI không khởi động. Chưa có stderr từ phiên Colab lỗi để kết luận nguyên nhân duy nhất; không suppress lỗi auth.

- Nhánh sửa tv2/w2-ilif-checkpoint-durability: không coi torch.save/rename trên Drive mount là checkpoint đã đồng bộ. Worker lưu local/fsync; supervisor kernel Colab upload immutable archive bằng Drive API resumable, kiểm size/server MD5 và receipt trước ACK. Restore kiểm downloaded SHA256/MD5, fallback bản trước khi nội dung hỏng. Chỉ giữ hai epoch xác nhận, xóa vĩnh viễn artifact cũ hơn trong run v2 sau commit; run cũ không đụng tới.
- Thêm durable_checkpoints.py, colab_durable.py, CHECKPOINTS_V2.md và fault-injection tests. Stream helper nhận env_overrides; Google credentials ở kernel, worker dùng khóa localhost ngẫu nhiên. Notebook thêm API preflight đọc/ghi, new run v2 và restore từ cloud receipt; không tiếp tục từ folder cũ thiếu .pt.
- Model/loss/optimizer/scheduler/seed/split và upstream giữ nguyên. Source runner đổi nên cần run mới; chưa có thực nghiệm T4/Drive API live sau sửa. Không mở PR cho tới khi thực nghiệm và checkpoint cloud thực được kiểm chứng.

## W2-TV2-01 — chuẩn bị reproduce và resume (18/11/2026)

Chuẩn bị song song W2-TV2-03: thêm score_reproduce.py, EXISTENCE.md và test_existence.py. Đối chiếu metric nhạy chiều với AST upstream trên đủ 9 tổ hợp nhãn; guard best epoch, split, run hoàn thành, trùng cặp và metric đã ghi. Không đổi train runner/merge_labels.py để giữ source hash cho run đang chờ. Chưa có số existence thực nghiệm, không mở PR.

Theo yêu cầu người dùng: đóng PR #12 vì thực nghiệm chưa hoàn thành, ghi quy tắc không mở PR/draft sớm vào AGENTS.md. Đổi cả notebook smoke và reproduce sang Git clone/fetch fast-forward dùng token Colab Secrets hoặc getpass. Token chỉ truyền qua config môi trường của subprocess Git; URL remote sạch, credential helper bị tắt, không in stdout/stderr xác thực. Không dùng token trong URL hoặc lưu vào config/file. Sửa nội dung notebook reproduce còn sót hướng dẫn smoke/ZIP.

- Tự viết (AI hỗ trợ) scripts/run_reproduce.py và run_reproduce.sh: chạy một fold nguyên setting ba lớp, đúng optimizer groups/scheduler và hàm epoch upstream; checkpoint last gồm optimizer/scheduler/RNG ở mỗi epoch; best theo dev upstream (hòa chọn sau), test raw trước gộp nhãn. Kiểm hash source/dữ liệu/cấu hình/split/environment khi resume; giữ last và best hiện tại, xóa best cũ chỉ sau khi lưu last mới.
- Thêm adapters/merge_labels.py để hậu kiểm existence độc lập và đối chiếu metric nhạy chiều; không thay metric dùng chọn epoch, không sửa upstream/.
- Thêm colab_reproduce.ipynb và REPRODUCE.md: kiểm resume sau epoch 1 trong lịch đủ 30 epoch rồi tiếp tục; thời gian train/test/dev riêng, raw IDs theo pickle, code hash cho ZIP không Git.
- Thêm tests/test_reproduce.py: bốn test CPU đã chạy với Python 3.10/torch 1.13.1+cpu; resume dropout training trùng từng tensor, nhóm optimizer khớp AST gốc, existence/capture guard. Kiểm cú pháp Python 3.7, notebook parse, shell và hash upstream đều qua. Chưa chạy runner đầy đủ trên Python 3.7/PyG/T4; chưa có kết quả reproduce mới hay run card completed.

| File | Loại | Mô tả | Lý do | Commit |
| --- | --- | --- | --- | --- |
| `upstream/**` | gốc | Copy nguyên byte 16 file từ commit trong SOURCE.md; bỏ hai train pickle >5 MB | W1-TV2-01, giữ nguồn và quy định kích thước | `5cce8e6fd009e79eb344582e39f04aadfc79392f` |
| `UPSTREAM_FILES.json`, `SOURCE.md`, `CHANGES.md` | tự viết | Nguồn, SHA256, danh sách loại trừ | Truy vết | `d9fc5bb`; cập nhật môi trường/log: `c2fbd6c` |
| `requirements.txt`, `scripts/install_env.sh`, `SETUP.md`, `colab_run.ipynb` | tự viết | Môi trường riêng Python 3.7, CUDA 11.7 | W1-TV2-02 | `d9fc5bb`; cập nhật môi trường/log: `c2fbd6c` |
| `scripts/prepare_data.py` | tự viết | Copy/tải hai pickle mặc định và kiểm hash | Dữ liệu gốc nằm ngoài Git | `d9fc5bb`; cập nhật môi trường/log: `c2fbd6c` |
| `scripts/run_fold.sh`, `scripts/run_original.py` | tự viết | Chọn một fold từ KFold gốc; chạy 1 epoch, đo tài nguyên, lưu checkpoint/log/run card | W1-TV2-03; upstream thiếu chọn fold và lưu checkpoint | `d9fc5bb`; cập nhật môi trường/log: `c2fbd6c` |
| `scripts/inspect_pickles.py`, `PICKLE_INSPECTION.json`, `NOTES.md` | tự viết | Đọc metadata không cần torch hoặc load thật trong env; giải thích pipeline | W1-TV2-04 | `d9fc5bb`; cập nhật môi trường/log: `c2fbd6c` |
| `scripts/import_smoke_evidence.py`, `runs/ilif_smoke*`, `runs/evidence/ilif_smoke/` | tự viết / bằng chứng gốc | Nhập bằng chứng Colab, kiểm log và sinh run card/bảng tóm tắt | Phản hồi review W1-TV2-03 | Commit phản hồi review (xem git log) |
| `VALIDATION.md` | tự viết | Bằng chứng kiểm tra và trạng thái kiểm chứng | TV1 review, TV4 theo dõi | `d9fc5bb`; cập nhật log: `c2fbd6c` |

Các phần tự viết/soạn trong lần bàn giao này có hỗ trợ AI; TV2 cần đọc hiểu, chạy trên GPU và chịu trách nhiệm khi mở PR. Không sửa file upstream nào. TV2 đã xác nhận khắc phục lỗi môi trường và cho biết đã chạy trên Colab. Đã nhập bằng chứng W1-TV2-03 từ ZIP Drive: `runs/ilif_smoke.yaml`, log nguyên bản và bản tóm tắt trong `runs/ilif_smoke_summary.md`; train/test/dev đủ epoch 1 fold 1, status=completed và exit code 0.

Giữ nguyên Python 3.7, torch 1.13.1, scatter 2.0.9, PyG 2.1.0.post1 và các phiên bản đã ghim trong requirements gốc. Bổ sung pin `torch_sparse==0.6.15` (gốc không ghim), `tokenizers==0.10.3`, `huggingface-hub==0.10.1` để giới hạn phụ thuộc của stack cũ; setuptools/wheel/pip ghim trong script. Đây chưa phải lockfile toàn bộ phụ thuộc bắc cầu. Sau khi cài thành công, lưu `pip freeze` cùng log trên Drive.

Wrapper không sửa phép tính loss, mô hình, nhãn hoặc metric của upstream. Tham số beta lấy từ lệnh README (`beta_intra=0.3`, `beta_inter=0.7`), khác mặc định parser. KFold vẫn là KFold theo **tài liệu** gốc; chỉ thực thi fold được yêu cầu. Khi chỉ có một fold, dòng tổng kết upstream vẫn mang nhãn “5-Fold Avg”; NOTES.md giải thích không được dùng nó như kết quả năm fold.

## Sửa bootstrap Colab theo log người dùng

Notebook chuyển sang upload ZIP cho repo private, tái dùng mã trong cùng phiên; script hỗ trợ clone offline Miniconda qua ILIF_CONDA_BASE, fallback Python 3.7.16, cài pip 23.1.2 bằng pip. Bổ sung nvidia-cusparse-cu11==11.7.5.86 và LD_LIBRARY_PATH cho kiểm tra import/tiến trình huấn luyện. Giữ bốn ô code, không lưu output. Đã đối chiếu log Colab: môi trường và GPU check exit code 0; train/test/dev hoàn thành. Số đo thực nằm trong `runs/ilif_smoke.yaml`. Các sửa đổi này được ghi trong commit sửa bootstrap Colab và log trực tiếp (xem git log).

## Log trực tiếp của notebook

Tự viết `scripts/stream_command.py`: stream stdout/stderr theo chunk, flush ra notebook và file Drive; thông báo elapsed mỗi 30 giây, ghi exit code, truyền lỗi và dừng nhóm tiến trình khi ngắt. Notebook dùng helper cho các lệnh cài/chạy, giữ bốn ô code. Không sửa upstream. Thuộc commit sửa bootstrap Colab và log trực tiếp (xem git log).

## Sửa tài liệu theo review TV1 — 14/11/2026

Sửa hash vendor sau rebase thành `5cce8e6`; bỏ trạng thái Git trước khi push. Xóa HANDOFF.md và PR_DESCRIPTION.md; nội dung quyết định G1 được tập trung trong NOTES.md, mô tả PR quản lý trực tiếp trên GitHub. Cập nhật VALIDATION.md phân biệt thông tin TV2 xác nhận với bằng chứng đã có trong repo. Bổ sung run card và log thực từ ZIP Drive, chuẩn hóa theo mẫu TV4 tại commit `e3c3f296`. `repo_commit=null` được giữ nguyên vì chạy từ ZIP không có Git HEAD; không suy đoán hash nguồn. Checkpoint được runner ghi đã lưu nhưng binary không nằm trong ZIP cung cấp.

## W3-TV2-07 — author exist/ binary fold 1

- `prepare_data.py --data-variant default|exist`: separate pinned SHA256 tables;
  exist downloads the original `data/database/exist/` blobs, without converting labels.
- `run_reproduce.py`: exist adds upstream `--no_of_classes 2`, requires fold 1 /
  seed 209 and checks the native KFold split before model initialization. Default
  upstream arguments remain unchanged. No upstream files are modified.
- `audit_reproduce_exist.py`: verifies both pinned pickle sets, document order,
  native seed-209 fold 1 against recorded train/test/dev, and unordered candidate
  labels/types. Metadata inspection does not compare tensor values.
- `colab_durable.py`: optional injected Kaggle Drive service/local staging/store;
  existing Colab defaults retained. Variant mismatch on restore is rejected.
- `verify_reproduce_evidence.py`: selects pinned hashes and valid prediction classes
  using the recorded data variant.
- `kaggle_reproduce_exist.ipynb`: follows existing Kaggle install/Secrets workflow,
  uses GPU 0 only on T4×2, confirmed Drive snapshots, independent scoring and evidence
  export. Snapshot card keeps its legacy internal name for existing tooling;
  submitted card is exported as `ilif_repro_exist_fold1.yaml`.

Local preflight: train/test/dev = 186/47/25; 70,579 pairs, zero added/missing,
zero binary-label/type differences; 2,867 reversed pairs. Evidence is in
`runs/evidence/ilif_repro_exist_fold1/preflight.json`. Training has not been run.

### W3-TV2-07 — nghiệm thu run Kaggle

- Đã tải snapshot epoch 30, kiểm SHA256/MD5/size, 12 hash source và hai hash pickle
  exist/; xác nhận native split khớp fold 1 mặc định.
- `verify_reproduce_evidence.py` bổ sung tính lại metric từ raw predictions của
  từng epoch, ngoài kiểm đầy đủ candidate/gold và chọn checkpoint theo dev.
- `summarize_reproduce_exist.py` sinh bảng cùng fold 1 từ run card và scorer đã
  kiểm chứng, đưa vào mục 5 nguồn 2; không nhập tay số bảng.
- Run card `runs/ilif_repro_exist_fold1.yaml` và text evidence đã được bàn giao;
  raw card, receipt, best predictions, 30 metric, audit và checksum được giữ.
  Binary checkpoint và dự đoán các epoch khác nằm trong snapshot Drive.
- Không sửa upstream hoặc chạy lại train/inference; nghiệm thu dự đoán run TV2.

## W3-TV2-06 — chuẩn bị Kaggle fold 2–5

- Nhánh `tv2/w3-ilif-repro-folds`, kế thừa task 07; chưa có kết quả GPU mới.
- Hai notebook exist/ hai lớp và Direction ba lớp chạy liền fold 2–5, không dừng
  kiểm tra sau epoch 1; giữ pinned environment, seed 209, 30 epoch và GPU 0.
- `audit_reproduce_exist.py`: kiểm gate fold 1 như trước, mở rộng native KFold cho
  fold 2–5 và so split exist/default; xử lý đúng fold không đều 47/47/47/46/46.
- `run_reproduce.py`: cho phép exist fold 2–5, truyền đúng fold vào preflight;
  mọi hyperparameter model/train khác giữ nguyên, không sửa upstream.
- `colab_durable.py`: chọn folder/worker theo fold, kiểm fold/variant khi restore;
  thêm giới hạn thời gian tùy chọn. Mặc định Colab fold 1 vẫn giữ như cũ.
- `kaggle_reproduce.py` (tự viết): queue 30 epoch/fold, restore và bỏ qua train fold
  hoàn tất, scorer độc lập, kiểm equality metric hai lớp và xuất card/text evidence.
- `stream_command.py`: timeout tùy chọn dừng cả process group; task 06 đặt hạn
  3 giờ/fold theo sprint, dừng queue và báo TV4 khi vượt.
- `verify_reproduce_evidence.py`: chấm/kiểm được raw card và prediction identity
  fold 1–5, dựng đúng KFold theo fold; không nới hash hoặc coverage.
- `test_reproduce_fold_queue.py`: kiểm split đủ phủ pool một lần, routing và queue
  hai variant, skip fold hoàn tất, dừng khi lỗi/timeout, notebook không output.

## W3-TV2-06 — nghiệm thu reproduce 5 fold (27/11/2026)

- `summarize_reproduce_folds.py` (tự viết): kiểm card/scorer/audit, sinh bảng Direction và Existence 5 fold, trung bình F1 ± độ lệch chuẩn tổng thể, chênh với paper, fold 1 so với trung bình và chẩn đoán chọn epoch từ metric thật.
- `test_reproduce_summary.py` (tự viết): kiểm trung bình F1 từng fold và quy ước `ddof=0`.
- `runs/ilif_repro_exist_fold2..5.yaml`, `runs/ilif_repro_fold2..5.yaml` và evidence tương ứng: raw card/receipt, split, 30 metric, best predictions, log, audit/source/pickle/archive hashes. Checkpoint và toàn bộ dự đoán epoch giữ trên Drive.
- `report/sections/reproduce_ilif.md` (sửa): cập nhật phạm vi Sprint 3 bản 1.2, bảng và phân tích chọn epoch sinh bằng script; giữ đối chứng fold 1 lịch sử.
- Kiểm archive size/MD5/SHA256, native KFold seed 209, candidate/gold/pred và tính lại metric đủ 30 epoch cho từng run mới; không sửa `upstream/`, cấu hình train, split hay độ đo. Mỗi fold chạy riêng nên trạng thái RNG khác CV tuần tự upstream.
- README evidence task 07: sửa câu nhầm thứ tự merge thành 07 → 06, ghi ngoại lệ người dùng cho phép mở PR 06 phụ thuộc #37 trước merge.
