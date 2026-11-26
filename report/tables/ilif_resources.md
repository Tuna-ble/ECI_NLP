| Run card | Model | Setting | Data | Fold | GPU | Train h | Infer h | Params total | Trainable | Peak VRAM GiB | LLM | Calls | Tokens in | Tokens out | USD | Validation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ilif_fold1.yaml | ilif | manifest | esc_v1.5 | 1 | Tesla T4 | 1.5247 | 0.0101 | 115391234 | 115391234 | 7.96 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_fold2.yaml | ilif | manifest | esc_v1.5 | 2 | Tesla T4 | 1.4079 | 0.0082 | 115391234 | 115391234 | 7.98 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_fold3.yaml | ilif | manifest | esc_v1.5 | 3 | Tesla T4 | 1.3757 | 0.0062 | 115391234 | 115391234 | 7.94 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_fold4.yaml | ilif | manifest | esc_v1.5 | 4 | Tesla T4 | 1.4372 | 0.004 | 115391234 | 115391234 | 7.97 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_fold5.yaml | ilif | manifest | esc_v1.5 | 5 | Tesla T4 | 1.1185 | 0.0193 | 115391234 | 115391234 | 7.97 | n/a | n/a | n/a | n/a | n/a | schema OK |

Explicit null hardware/time/params/llm blocks are n/a; missing fields and null measurements inside a block are unknown. Unknown/TODO values are unmeasured, not zero. Infer time follows each run card; cumulative test time and one-pass latency are not interchangeable. Schema OK checks required fields, not experimental completion.
