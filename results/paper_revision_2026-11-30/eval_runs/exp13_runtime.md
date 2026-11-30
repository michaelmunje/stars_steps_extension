## Experiment 13: like-for-like runtime

One exclusive node: GPU NVIDIA GB200; CPU Neoverse-V2 (144 CPUs); torch 2.9.1+cu130. Single scene (batch = 1), 50 closed-loop steps of 0.4 s after a 5-step warm-up, best of 3, CUDA-synchronised. us per agent-step = time per 0.4 s step / N.

| Part | device | torch threads | N = 10 | N = 20 | N = 50 |
|---|---|---|---|---|---|
| (a) STREAM network forward only | gpu | 16 | 713 | 382 | 153 |
| (a) STREAM goal-free network forward only | gpu | 16 | 687 | 370 | 147 |
| (a') STREAM closed-loop step, no filter | gpu | 1 | 1071 | 565 | 229 |
| (a') STREAM goal-free closed-loop step, no filter | gpu | 1 | 1034 | 547 | 224 |
| (b) STREAM closed-loop step + soft ORCA filter | gpu + cpu filter | 1 | 1438 | 911 | 398 |
| (b') STREAM closed-loop step + TTC-gated soft ORCA (T = 1.5 s) | gpu + cpu filter | 1 | 1445 | 942 | 399 |
| (c) ORCA (calibrated, oracle goal) | cpu | 1 | 373 | 310 | 196 |
| (d) SFM (calibrated, oracle goal) | cpu | 1 | 136 | 73 | 35 |
| (a') STREAM closed-loop step, no filter | gpu | 16 | 1069 | 562 | 230 |
| (a') STREAM goal-free closed-loop step, no filter | gpu | 16 | 1034 | 542 | 224 |
| (b) STREAM closed-loop step + soft ORCA filter | gpu + cpu filter | 16 | 1427 | 919 | 409 |
| (b') STREAM closed-loop step + TTC-gated soft ORCA (T = 1.5 s) | gpu + cpu filter | 16 | 1432 | 954 | 412 |
| (c) ORCA (calibrated, oracle goal) | cpu | 16 | 378 | 331 | 212 |
| (d) SFM (calibrated, oracle goal) | cpu | 16 | 133 | 73 | 36 |
