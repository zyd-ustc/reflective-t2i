# `reflective_t2i_v1` 64-NPU Closed-Loop Causal Benchmark Summary (`553/553`)

## geneval (`n=553`, triggered=`92` [16.6%], gated=`{'failed_json_parse': 3, 'focused_add_recheck': 3}`)
| Arm | Exact Acc ↑ | Macro Acc ↑ | Atomic QA ↑ | Fix / TrigFail ↑ | Damage / TrigPass ↓ | Net Fixed | Mean HF | Mean Sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_native` | **0.8373** | 0.8423 | — | 0/50 (0.0%) | 0/42 (0.0%) | +0 | 0.04025 | 9.06s |
| `B_rewrite_resample` | **0.8843** | 0.8878 | — | 28/50 (56.0%) | 2/42 (4.8%) | +26 | 0.03951 | 21.91s |
| `C_reflective` | **0.8463** | 0.8509 | — | 12/50 (24.0%) | 7/42 (16.7%) | +5 | 0.04043 | 21.20s |
| `E_shuffled_feedback` | **0.8373** | 0.8423 | — | 3/50 (6.0%) | 3/42 (7.1%) | +0 | 0.04089 | 21.20s |
- Paired Δ Exact Acc (95% CI): `C - A = +0.0090 [-0.0054, 0.0253]` | `C - B = -0.0380 [-0.0579, -0.0181]` | `C - E (causal) = +0.0090 [-0.0054, 0.0235]`

| Action (triggered) | n | A_native Acc | B_rewrite Acc | C_reflective Acc | E_shuffled Acc | C Fix / TF | C Dmg / TP | C Net |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `add` | 28 | 0.1071 | 0.6786 | **0.2857** | 0.1071 | 5/25 | 0/3 | +5 |
| `remove` | 31 | 0.8710 | 0.9032 | **0.6774** | 0.8387 | 1/4 | 7/27 | -6 |
| `attr` | 19 | 0.4737 | 0.7368 | **0.7368** | 0.5263 | 5/10 | 0/9 | +5 |
| `move` | 14 | 0.2143 | 0.5000 | **0.2857** | 0.2143 | 1/11 | 0/3 | +1 |

