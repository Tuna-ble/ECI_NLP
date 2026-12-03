# Tài nguyên — W3-TV2-08 đợt 2, bản đủ phạm vi G2 (03/12/2026)

Nguồn: toàn bộ **36 run card** `runs/*.yaml` đã merge tại `origin/main`
`25c1d5b`, không tính `TEMPLATE.yaml`. Đã gồm PR #32, #37, #39, #43 và #44.
Ba mô hình train (DiffusECI-base, RoBERTa-base, iLIF) đều có đủ benchmark
fold 1–5; bảng cũng gồm reproduce v0.9, các run smoke/timing lịch sử,
iLIF Existence và Direction đủ 5 fold, ba hệ thống LLM trên `llm_subset`
và hai run reproduce Dr.ECI trên mẫu Zhang.

`python3 -m analysis.make_resource_table --check` trả **exit 0** cho toàn bộ
run card, kể cả `dreci_smoke.yaml` đã được TV3 chuẩn hóa ở PR #32.
“Bản đủ” chỉ phạm vi card đã nộp: trường chưa đo vẫn là `unknown`,
đặc biệt thời gian benchmark LLM; không coi schema OK là đủ mọi số đo.
Giữ nguyên các card nguồn, không điền ước lượng hoặc thay `unknown` bằng 0.

| Run card | Model | Setting | Data | Fold | GPU | Train h | Infer h | Params total | Trainable | Peak VRAM GiB | LLM | Calls | Tokens in | Tokens out | USD | Validation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cot_llm_subset.yaml | cot_llm | manifest | esc_v1.5 | 1 | n/a | unknown | unknown | n/a | n/a | n/a | deepseek-ai/DeepSeek-V4.1-Flash-1017 | 19702 | 27197722 | 1892681 | 1.79 | schema OK |
| diffusECI_fold1.yaml | diffusECI | manifest | esc_v1.5 | 1 | Tesla T4 15360 MiB (machine has 2 x T4; fold 1 on GPU 0, fold 2 in parallel on GPU 1) | 12.2933 | 0.1817 | 168527618 | 168527618 | 8.34 | n/a | n/a | n/a | n/a | n/a | schema OK |
| diffusECI_fold2.yaml | diffusECI | manifest | esc_v1.5 | 2 | Tesla T4 15360 MiB (machine has 2 x T4; fold 2 on GPU 1, fold 1 in parallel on GPU 0) | 13.235 | 0.1517 | 168527618 | 168527618 | 7.57 | n/a | n/a | n/a | n/a | n/a | schema OK |
| diffusECI_fold3.yaml | diffusECI | manifest | esc_v1.5 | 3 | Tesla T4 15360 MiB (machine has 2 x T4; session 1 on GPU 0 with fold 4 on GPU 1; session 2 alone on GPU 0, Lightning devices=[0]) | 14.2167 | 0.104 | 168527618 | 168527618 | 8.98 | n/a | n/a | n/a | n/a | n/a | schema OK |
| diffusECI_fold4.yaml | diffusECI | manifest | esc_v1.5 | 4 | Tesla T4 15360 MiB (machine has 2 x T4; fold 4 on GPU 1, fold 3 in parallel on GPU 0; Lightning devices=[0]) | 6.2333 | 0.0922 | 168527618 | 168527618 | 8.41 | n/a | n/a | n/a | n/a | n/a | schema OK |
| diffusECI_fold5.yaml | diffusECI | manifest | esc_v1.5 | 5 | Tesla T4 15360 MiB (machine has 2 x T4; fold 5 alone, devices=[0]) | 10.8517 | 0.3083 | 168527618 | 168527618 | 8.62 | n/a | n/a | n/a | n/a | n/a | schema OK |
| diffusECI_repro_fold1.yaml | diffusECI | original | esc_v0.9 | 1 | Tesla T4 15360 MiB (machine has 2 x T4, --devices 0 uses one) | 36.2167 | 0.1633 | 433267714 | 433267714 | 14.53 | n/a | n/a | n/a | n/a | n/a | schema OK |
| diffusECI_smoke.yaml | diffusECI | original | esc_v0.9 | 0 | Tesla T4 15360 MiB, driver 580.82.07 | 0.8833 | 0.45 | 433267714 | 433267714 | 12.86 | n/a | n/a | n/a | n/a | n/a | schema OK |
| diffusECI_w2_base_timing.yaml | diffusECI | manifest | esc_v1.5 | 1 | 1 x Tesla T4 (15360 MiB) | 0.4406 | 0.1903 | 168527618 | 168527618 | 4.99 | n/a | n/a | n/a | n/a | n/a | schema OK |
| dreci_llm_subset.yaml | dreci | manifest | esc_v1.5 | 1 | n/a | unknown | unknown | n/a | n/a | n/a | deepseek-ai/DeepSeek-V4.1-Flash-1017 | 48220 | 36680000 | 7700000 | 4.76 | schema OK |
| dreci_repro_zhang_sample.yaml | dreci | original | zhang_200_sample_seed42 | unknown | n/a | unknown | 2.831 | n/a | n/a | n/a | gemini-3.5-flash-lite | 899 | 412157 | 164179 | 0 | schema OK |
| dreci_repro_zhang_sample_deepseek.yaml | dreci | original | zhang_200_sample_seed42 | unknown | n/a | unknown | 0.5841 | unknown | unknown | n/a | deepseek-ai/DeepSeek-V4.1-Flash-1017 | 870 | 382477 | 165459 | 0.0861 | schema OK |
| dreci_smoke.yaml | dreci | original | esc_v0.9 | unknown | n/a | unknown | 0.0475 | n/a | n/a | n/a | gemini-3.5-flash-lite | 25 | 12280 | 4876 | unknown | schema OK |
| ilif_fold1.yaml | ilif | manifest | esc_v1.5 | 1 | Tesla T4 | 1.5247 | 0.0101 | 115391234 | 115391234 | 7.96 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_fold2.yaml | ilif | manifest | esc_v1.5 | 2 | Tesla T4 | 1.4079 | 0.0082 | 115391234 | 115391234 | 7.98 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_fold3.yaml | ilif | manifest | esc_v1.5 | 3 | Tesla T4 | 1.3757 | 0.0062 | 115391234 | 115391234 | 7.94 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_fold4.yaml | ilif | manifest | esc_v1.5 | 4 | Tesla T4 | 1.4372 | 0.004 | 115391234 | 115391234 | 7.97 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_fold5.yaml | ilif | manifest | esc_v1.5 | 5 | Tesla T4 | 1.1185 | 0.0193 | 115391234 | 115391234 | 7.97 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_repro_exist_fold1.yaml | ilif | original | esc_v0.9 | 1 | Tesla T4 | 1.2466 | 0.2102 | 115391234 | 115391234 | 7.89 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_repro_exist_fold2.yaml | ilif | original | esc_v0.9 | 2 | Tesla T4 | 1.1882 | 0.2812 | 115391234 | 115391234 | 7.90 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_repro_exist_fold3.yaml | ilif | original | esc_v0.9 | 3 | Tesla T4 | 1.204 | 0.2372 | 115391234 | 115391234 | 7.93 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_repro_exist_fold4.yaml | ilif | original | esc_v0.9 | 4 | Tesla T4 | 1.1725 | 0.2576 | 115391234 | 115391234 | 7.89 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_repro_exist_fold5.yaml | ilif | original | esc_v0.9 | 5 | Tesla T4 | 1.1388 | 0.2706 | 115391234 | 115391234 | 7.21 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_repro_fold1.yaml | ilif | original | esc_v0.9 | 1 | Tesla T4 | 1.6412 | 0.2606 | 115393539 | 115393539 | 7.88 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_repro_fold2.yaml | ilif | original | esc_v0.9 | 2 | Tesla T4 | 1.4131 | 0.3426 | 115393539 | 115393539 | 7.89 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_repro_fold3.yaml | ilif | original | esc_v0.9 | 3 | Tesla T4 | 1.4409 | 0.299 | 115393539 | 115393539 | 7.88 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_repro_fold4.yaml | ilif | original | esc_v0.9 | 4 | Tesla T4 | 1.3798 | 0.2909 | 115393539 | 115393539 | 7.89 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_repro_fold5.yaml | ilif | original | esc_v0.9 | 5 | Tesla T4 | 1.3767 | 0.3165 | 115393539 | 115393539 | 7.21 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_smoke.yaml | ilif | original | esc_v0.9 | 1 | Tesla T4 | 0.0511 | 0.0071 | 115393539 | 115393539 | 7.88 | n/a | n/a | n/a | n/a | n/a | schema OK |
| roberta_base_fold1.yaml | roberta_base | manifest | esc_v1.5 | 1 | Tesla T4 15360 MiB | 9.275 | 0.0133 | 125827586 | 125827586 | 7.70 | n/a | n/a | n/a | n/a | n/a | schema OK |
| roberta_base_fold2.yaml | roberta_base | manifest | esc_v1.5 | 2 | Tesla T4 15360 MiB (cuda_visible_devices 1 of a 2 x T4 machine) | 10.0633 | 0.0133 | 125827586 | 125827586 | 7.31 | n/a | n/a | n/a | n/a | n/a | schema OK |
| roberta_base_fold3.yaml | roberta_base | manifest | esc_v1.5 | 3 | Tesla T4 15360 MiB (cuda_visible_devices 0 of a 2 x T4 machine; fold 4 ran in parallel on GPU 1) | 11.18 | 0.0083 | 125827586 | 125827586 | 8.69 | n/a | n/a | n/a | n/a | n/a | schema OK |
| roberta_base_fold4.yaml | roberta_base | manifest | esc_v1.5 | 4 | Tesla T4 15360 MiB (cuda_visible_devices 1 of a 2 x T4 machine; fold 3 ran in parallel on GPU 0) | 11.2183 | 0.005 | 125827586 | 125827586 | 8.74 | n/a | n/a | n/a | n/a | n/a | schema OK |
| roberta_base_fold5.yaml | roberta_base | manifest | esc_v1.5 | 5 | Tesla T4 15360 MiB (cuda_visible_devices all on a 2 x T4 machine, training on device 0) | 8.0633 | 0.0233 | 125827586 | 125827586 | 7.69 | n/a | n/a | n/a | n/a | n/a | schema OK |
| roberta_base_w2_timing.yaml | roberta_base | manifest | esc_v1.5 | 1 | 1 x Tesla T4 (15360 MiB) | 0.2633 | 0.0222 | 125827586 | 125827586 | 4.79 | n/a | n/a | n/a | n/a | n/a | schema OK |
| vanilla_llm_subset.yaml | vanilla_llm | manifest | esc_v1.5 | 1 | n/a | unknown | unknown | n/a | n/a | n/a | deepseek-ai/DeepSeek-V4.1-Flash-1017 | 12631 | 5166031 | 1327416 | 0.5 | schema OK |

Explicit null hardware/time/params/llm blocks are n/a; missing fields and null measurements inside a block are unknown. Unknown/TODO values are unmeasured, not zero. Infer time follows each run card; cumulative test time and one-pass latency are not interchangeable. Schema OK checks required fields, not experimental completion.

Lệnh sinh phần bảng: `python3 -m analysis.make_resource_table --out report/tables/resources.md` (từ repo root). Sau khi sinh, giữ/cập nhật ghi chú phạm vi ở đầu và lệnh này dưới bảng.
