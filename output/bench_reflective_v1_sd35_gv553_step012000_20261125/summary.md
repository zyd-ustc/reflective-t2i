# `reflective_t2i_v1` 64-NPU Closed-Loop Causal Benchmark Summary (`553/553`)

## geneval (`n=553`, triggered=`130` [23.5%], gated=`{'failed_json_parse': 3, 'invalid_remove_endpoints': 2, 'focused_add_recheck': 2, 'focused_remove_recheck': 1}`)
| Arm | Exact Acc ↑ | Macro Acc ↑ | Atomic QA ↑ | Fix / TrigFail ↑ | Damage / TrigPass ↓ | Net Fixed | Mean HF | Mean Sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_native` | **0.7722** | 0.7777 | — | 0/75 (0.0%) | 0/55 (0.0%) | +0 | 0.04722 | 8.46s |
| `B_rewrite_resample` | **0.8047** | 0.8101 | — | 26/75 (34.7%) | 8/55 (14.5%) | +18 | 0.04778 | 21.45s |
| `C_reflective` | **0.7957** | 0.7999 | — | 17/75 (22.7%) | 4/55 (7.3%) | +13 | 0.04685 | 20.84s |
| `E_shuffled_feedback` | **0.7703** | 0.7761 | — | 4/75 (5.3%) | 5/55 (9.1%) | -1 | 0.04747 | 20.84s |
- Paired Δ Exact Acc (95% CI): `C - A = +0.0235 [0.0072, 0.0398]` | `C - B = -0.0090 [-0.0289, 0.0108]` | `C - E (causal) = +0.0253 [0.0108, 0.0416]`

| Action (triggered) | n | A_native Acc | B_rewrite Acc | C_reflective Acc | E_shuffled Acc | C Fix / TF | C Dmg / TP | C Net |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `add` | 35 | 0.2000 | 0.5429 | **0.3143** | 0.2571 | 5/28 | 1/7 | +4 |
| `remove` | 32 | 0.8125 | 0.8438 | **0.7812** | 0.7812 | 1/6 | 2/26 | -1 |
| `attr` | 36 | 0.5000 | 0.4722 | **0.7778** | 0.4722 | 10/18 | 0/18 | +10 |
| `move` | 27 | 0.1481 | 0.3704 | **0.1481** | 0.1111 | 1/23 | 1/4 | +0 |

