| Run card | Model | Setting | Data | Fold | GPU | Train h | Infer h | Params total | Trainable | Peak VRAM GiB | LLM | Calls | Tokens in | Tokens out | USD | Validation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| diffusECI_fold1.yaml | diffusECI | manifest | esc_v1.5 | 1 | Tesla T4 15360 MiB | TODO | TODO | 168527618 | 168527618 | TODO | n/a | n/a | n/a | n/a | n/a | schema OK |
| diffusECI_repro_fold1.yaml | diffusECI | original | esc_v0.9 | 1 | Tesla T4 15360 MiB (machine has 2 x T4, --devices 0 uses one) | 36.2167 | 0.1633 | 433267714 | 433267714 | 14.53 | n/a | n/a | n/a | n/a | n/a | schema OK |
| diffusECI_smoke.yaml | diffusECI | original | esc_v0.9 | 0 | Tesla T4 15360 MiB, driver 580.82.07 | 0.8833 | 0.45 | 433267714 | 433267714 | 12.86 | n/a | n/a | n/a | n/a | n/a | schema OK |
| diffusECI_w2_base_timing.yaml | diffusECI | manifest | esc_v1.5 | 1 | 1 x Tesla T4 (15360 MiB) | 0.4406 | 0.1903 | 168527618 | 168527618 | 4.99 | n/a | n/a | n/a | n/a | n/a | schema OK |
| dreci_repro_zhang_sample.yaml | dreci | original | zhang_200_sample_seed42 | unknown | n/a | unknown | 2.831 | n/a | n/a | n/a | gemini-3.5-flash-lite | 899 | 412157 | 164179 | 0 | schema OK |
| dreci_smoke.yaml | gemini-3.5-flash-lite | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | missing setting; missing data; missing repo_commit; missing fold; missing seed; missing hardware; missing time; missing params; missing peak_vram_gb; missing checkpoint; missing log; missing llm; missing notes; setting must be original or manifest |
| ilif_repro_fold1.yaml | ilif | original | esc_v0.9 | 1 | Tesla T4 | 1.6412 | 0.2606 | 115393539 | 115393539 | 7.88 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_smoke.yaml | ilif | original | esc_v0.9 | 1 | Tesla T4 | 0.0511 | 0.0071 | 115393539 | 115393539 | 7.88 | n/a | n/a | n/a | n/a | n/a | schema OK |
| roberta_base_fold1.yaml | roberta_base | manifest | esc_v1.5 | 1 | Tesla T4 15360 MiB | TODO | TODO | 125827586 | 125827586 | TODO | n/a | n/a | n/a | n/a | n/a | schema OK |
| roberta_base_w2_timing.yaml | roberta_base | manifest | esc_v1.5 | 1 | 1 x Tesla T4 (15360 MiB) | 0.2633 | 0.0222 | 125827586 | 125827586 | 4.79 | n/a | n/a | n/a | n/a | n/a | schema OK |

Explicit null hardware/time/params/llm blocks are n/a; missing fields and null measurements inside a block are unknown. Unknown/TODO values are unmeasured, not zero. Infer time follows each run card; cumulative test time and one-pass latency are not interchangeable. Schema OK checks required fields, not experimental completion.
