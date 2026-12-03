# Tài nguyên — W3-TV2-08, bản tạm 29/11/2026

Nguồn: mọi `runs/*.yaml` đã merge tại main `e764d64`, trừ TEMPLATE.
Benchmark DiffusECI-base, RoBERTa-base và iLIF đều đủ fold 1–5.
Chưa có trên main: run card benchmark llm_subset của Dr.ECI, Vanilla và CoT;
reproduce iLIF exist/ fold 1–5 và Direction fold 2–5. iLIF đã hoàn thành
trong [#37](https://github.com/Tuna-ble/ECI_NLP/pull/37) và
[#39](https://github.com/Tuna-ble/ECI_NLP/pull/39), cả hai được approve nhưng
chưa merge. Dr.ECI subset đã nộp trong
[#43](https://github.com/Tuna-ble/ECI_NLP/pull/43), chưa merge.
Thiếu trên main không đồng nghĩa chưa chạy thực nghiệm.

Card lịch sử `runs/dreci_smoke.yaml` còn lỗi schema (owner TV3, W3-TV3-00);
giữ nguyên dòng lỗi và số đo chưa biết. Tool hiện exit 1 vì card này.
Sinh lại bản đủ khi các run card còn lại merge; hạn 02/12/2026.

| Run card | Model | Setting | Data | Fold | GPU | Train h | Infer h | Params total | Trainable | Peak VRAM GiB | LLM | Calls | Tokens in | Tokens out | USD | Validation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| diffusECI_fold1.yaml | diffusECI | manifest | esc_v1.5 | 1 | Tesla T4 15360 MiB (machine has 2 x T4; fold 1 on GPU 0, fold 2 in parallel on GPU 1) | 12.2933 | 0.1817 | 168527618 | 168527618 | 8.34 | n/a | n/a | n/a | n/a | n/a | schema OK |
| diffusECI_fold2.yaml | diffusECI | manifest | esc_v1.5 | 2 | Tesla T4 15360 MiB (machine has 2 x T4; fold 2 on GPU 1, fold 1 in parallel on GPU 0) | 13.235 | 0.1517 | 168527618 | 168527618 | 7.57 | n/a | n/a | n/a | n/a | n/a | schema OK |
| diffusECI_fold3.yaml | diffusECI | manifest | esc_v1.5 | 3 | Tesla T4 15360 MiB (machine has 2 x T4; session 1 on GPU 0 with fold 4 on GPU 1; session 2 alone on GPU 0, Lightning devices=[0]) | 14.2167 | 0.104 | 168527618 | 168527618 | 8.98 | n/a | n/a | n/a | n/a | n/a | schema OK |
| diffusECI_fold4.yaml | diffusECI | manifest | esc_v1.5 | 4 | Tesla T4 15360 MiB (machine has 2 x T4; fold 4 on GPU 1, fold 3 in parallel on GPU 0; Lightning devices=[0]) | 6.2333 | 0.0922 | 168527618 | 168527618 | 8.41 | n/a | n/a | n/a | n/a | n/a | schema OK |
| diffusECI_fold5.yaml | diffusECI | manifest | esc_v1.5 | 5 | Tesla T4 15360 MiB (machine has 2 x T4; fold 5 alone, devices=[0]) | 10.8517 | 0.3083 | 168527618 | 168527618 | 8.62 | n/a | n/a | n/a | n/a | n/a | schema OK |
| diffusECI_repro_fold1.yaml | diffusECI | original | esc_v0.9 | 1 | Tesla T4 15360 MiB (machine has 2 x T4, --devices 0 uses one) | 36.2167 | 0.1633 | 433267714 | 433267714 | 14.53 | n/a | n/a | n/a | n/a | n/a | schema OK |
| diffusECI_smoke.yaml | diffusECI | original | esc_v0.9 | 0 | Tesla T4 15360 MiB, driver 580.82.07 | 0.8833 | 0.45 | 433267714 | 433267714 | 12.86 | n/a | n/a | n/a | n/a | n/a | schema OK |
| diffusECI_w2_base_timing.yaml | diffusECI | manifest | esc_v1.5 | 1 | 1 x Tesla T4 (15360 MiB) | 0.4406 | 0.1903 | 168527618 | 168527618 | 4.99 | n/a | n/a | n/a | n/a | n/a | schema OK |
| dreci_repro_zhang_sample.yaml | dreci | original | zhang_200_sample_seed42 | unknown | n/a | unknown | 2.831 | n/a | n/a | n/a | gemini-3.5-flash-lite | 899 | 412157 | 164179 | 0 | schema OK |
| dreci_smoke.yaml | gemini-3.5-flash-lite | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | missing setting; missing data; missing repo_commit; missing fold; missing seed; missing hardware; missing time; missing params; missing peak_vram_gb; missing checkpoint; missing log; missing llm; missing notes; setting must be original or manifest |
| ilif_fold1.yaml | ilif | manifest | esc_v1.5 | 1 | Tesla T4 | 1.5247 | 0.0101 | 115391234 | 115391234 | 7.96 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_fold2.yaml | ilif | manifest | esc_v1.5 | 2 | Tesla T4 | 1.4079 | 0.0082 | 115391234 | 115391234 | 7.98 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_fold3.yaml | ilif | manifest | esc_v1.5 | 3 | Tesla T4 | 1.3757 | 0.0062 | 115391234 | 115391234 | 7.94 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_fold4.yaml | ilif | manifest | esc_v1.5 | 4 | Tesla T4 | 1.4372 | 0.004 | 115391234 | 115391234 | 7.97 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_fold5.yaml | ilif | manifest | esc_v1.5 | 5 | Tesla T4 | 1.1185 | 0.0193 | 115391234 | 115391234 | 7.97 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_repro_fold1.yaml | ilif | original | esc_v0.9 | 1 | Tesla T4 | 1.6412 | 0.2606 | 115393539 | 115393539 | 7.88 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_smoke.yaml | ilif | original | esc_v0.9 | 1 | Tesla T4 | 0.0511 | 0.0071 | 115393539 | 115393539 | 7.88 | n/a | n/a | n/a | n/a | n/a | schema OK |
| roberta_base_fold1.yaml | roberta_base | manifest | esc_v1.5 | 1 | Tesla T4 15360 MiB | 9.275 | 0.0133 | 125827586 | 125827586 | 7.70 | n/a | n/a | n/a | n/a | n/a | schema OK |
| roberta_base_fold2.yaml | roberta_base | manifest | esc_v1.5 | 2 | Tesla T4 15360 MiB (cuda_visible_devices 1 of a 2 x T4 machine) | 10.0633 | 0.0133 | 125827586 | 125827586 | 7.31 | n/a | n/a | n/a | n/a | n/a | schema OK |
| roberta_base_fold3.yaml | roberta_base | manifest | esc_v1.5 | 3 | Tesla T4 15360 MiB (cuda_visible_devices 0 of a 2 x T4 machine; fold 4 ran in parallel on GPU 1) | 11.18 | 0.0083 | 125827586 | 125827586 | 8.69 | n/a | n/a | n/a | n/a | n/a | schema OK |
| roberta_base_fold4.yaml | roberta_base | manifest | esc_v1.5 | 4 | Tesla T4 15360 MiB (cuda_visible_devices 1 of a 2 x T4 machine; fold 3 ran in parallel on GPU 0) | 11.2183 | 0.005 | 125827586 | 125827586 | 8.74 | n/a | n/a | n/a | n/a | n/a | schema OK |
| roberta_base_fold5.yaml | roberta_base | manifest | esc_v1.5 | 5 | Tesla T4 15360 MiB (cuda_visible_devices all on a 2 x T4 machine, training on device 0) | 8.0633 | 0.0233 | 125827586 | 125827586 | 7.69 | n/a | n/a | n/a | n/a | n/a | schema OK |
| roberta_base_w2_timing.yaml | roberta_base | manifest | esc_v1.5 | 1 | 1 x Tesla T4 (15360 MiB) | 0.2633 | 0.0222 | 125827586 | 125827586 | 4.79 | n/a | n/a | n/a | n/a | n/a | schema OK |

Lệnh sinh bảng: `python3 -m analysis.make_resource_table --out report/tables/resources.md` (từ repo root).

Explicit null hardware/time/params/llm blocks are n/a; missing fields and null measurements inside a block are unknown. Unknown/TODO values are unmeasured, not zero. Infer time follows each run card; cumulative test time and one-pass latency are not interchangeable. Schema OK checks required fields, not experimental completion.
