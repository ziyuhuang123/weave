# GPU CI results

Written by `tools/ci/agentmail_gpu_bridge.py`; one row per (commit, layer).

| sha | layer | platform | status | cos | v1_us | v0_us | ratio | cards | finished |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42600f62cc0d | l3 | sm103 | pass | 1.00000 | 151.68 | 151.62 | 1.000 | 1,2 | 2026-12-10T15:25:00Z |
| 42600f62cc0d | l2 | sm103 | pass | 1.00000 | 257.06 | 258.26 | 0.995 | 1 | 2026-12-10T15:22:04Z |
| 1a5c1059f449 | l3 | sm103 | pass | 1.00000 | 153.54 | 152.72 | 1.005 | 1,2 | 2026-12-10T13:19:38Z |
| 3a79a3447afc | l3 | sm103 | fail | 1.00000 | 151.55 | 151.55 | 1.000 | 2,4 | 2026-12-10T13:16:21Z |
| a1315d4ce373 | l3 | sm103 | fail | 1.00000 | 151.55 | 151.60 | 1.000 | 2,4 | 2026-12-10T13:08:32Z |
| 93822b885428 | l2 | sm103 | pass | 1.00000 | 258.10 | 258.05 | 1.000 | 1 | 2026-12-10T10:59:40Z |
| 9cf63a45cb67 | l2 | sm103 | fail | - | - | - | - | 6 | 2026-12-10T10:55:40Z |
| e6085b0bd0f6 | l3 | sm103 | error | - | - | - | - | - |  |
| 3ceaa614b117 | l2 | sm103 | error | - | - | - | - | - |  |

`no_real_test` and `no_gpu_available` are **not** passes.
