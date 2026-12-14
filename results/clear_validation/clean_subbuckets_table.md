| bucket | n | n_clean | n_cc range | raw top | clean top (r*, rank CI) | top changed | resolvable pairs | min gap (pt) |
|---|---:|---:|---|---|---|---|---:|---|
| webqsp_hop1 | 1057 | 312 | 183-186 | qwen2.5-7b-R1 | qwen2.5-7b-R2 (0.585, [1, 2]) | True | 19/28 | 9.9-10.2 |
| webqsp_hop2 | 489 | 224 | 125-127 | qwen2.5-7b-R2 | qwen2.5-7b-R2 (0.528, [1, 3]) | False | 14/28 | 11.6-12.4 |
| webqsp_qlen_short | 564 | 230 | 134-137 | qwen2.5-7b-R1 | qwen2.5-7b-R1 (0.540, [1, 4]) | False | 17/28 | 11.3-12.0 |
| webqsp_qlen_mid | 564 | 210 | 106-106 | qwen2.5-7b-R1 | qwen2.5-7b-R2 (0.604, [1, 2]) | True | 15/25 | 12.8-13.5 |
| webqsp_qlen_long | 499 | 148 | 70-72 | qwen2.5-7b-R1 | qwen3-4b-R2 (0.571, [1, 5]) | True | 3/28 | 16.2-16.6 |
| webqsp_pool_trunc | 125 | 63 | 34-34 | indomain_0.19B-R1 | qwen2.5-7b-R1 (0.735, [1, 4]) | True | 17/25 | 21.0-23.6 |
| webqsp_pool_full | 1502 | 525 | 276-281 | qwen2.5-7b-R1 | qwen2.5-7b-R2 (0.543, [1, 2]) | True | 17/28 | 8.0-8.3 |
| cwq_hop1 | 1341 | 526 | 237-437 | indomain_0.19B-R1 | qwen2.5-7b-R2 (0.338, [1, 2]) | True | 22/28 | 4.2-8.5 |
| cwq_hop2 | 1466 | 576 | 205-396 | indomain_0.19B-R1 | qwen2.5-7b-R2 (0.400, [1, 1]) | True | 19/28 | 4.5-9.5 |
