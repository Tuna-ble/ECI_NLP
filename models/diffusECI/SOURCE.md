# DiffusECI — nguồn code gốc

| Mục | Giá trị |
|---|---|
| Paper | Man et al., *Mastering Context-to-Label Representation Transformation for Event Causality Identification with Diffusion Models*, AAAI 2024 — https://ojs.aaai.org/index.php/AAAI/article/view/29840 |
| Repo gốc | https://github.com/hieum98/DisfusECI (tên repo viết `Disfus`, không phải `Diffus`) |
| Nhánh | `master` |
| Commit cố định | `0330e2851eb56198be5af49843b7906561ba75a3` (2024-07-28, "add params.log") |
| Ngày import | 2026-11-13 |
| Vị trí trong repo nhóm | `models/diffusECI/upstream/` |
| Commit import | `vendor(diffusECI): import https://github.com/hieum98/DisfusECI@0330e28...` |

## License

Repo gốc **không có file LICENSE** tại commit trên. Nhóm chỉ dùng code cho mục đích học tập trong bài tập lớn, ghi rõ nguồn trong báo cáo, và không phân phối lại dưới license khác.

## Nội dung đã import

Toàn bộ file đã track ở commit trên, trừ thư mục `.git/`. Không sửa file nào.

Lưu ý: `.gitignore` của upstream chặn `*.log`, nên `params.log` (siêu tham số tác giả dùng) được thêm bằng `git add -f`. Nếu sau này cập nhật upstream, nhớ force-add lại file này.

## Quy tắc khi sửa upstream

- Ưu tiên viết code bên ngoài `upstream/` (`adapters/`, `scripts/`).
- Nếu bắt buộc phải sửa upstream: mỗi thay đổi là một commit riêng dạng `patch(diffusECI): ...` và ghi vào `models/diffusECI/CHANGES.md`.

## Cập nhật lên commit mới hơn

```bash
git clone https://github.com/hieum98/DisfusECI.git /tmp/diffus_src
cd /tmp/diffus_src && git checkout <hash_mới>
# copy đè vào models/diffusECI/upstream/ (bỏ .git), force-add params.log,
# commit "vendor(diffusECI): update to <hash_mới>", sửa bảng ở trên.
```
