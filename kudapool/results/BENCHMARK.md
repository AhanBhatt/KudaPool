# KudaPool benchmark results

Qwen2.5-0.5B-Instruct in FP32 on the RTX 5070 Laptop GPU. Generation uses one owner thread with synchronous CUDA launches. These application timings were recorded without the profiler.

Throughput divides generated tokens or completed requests by the wall time of the measured phase. That phase includes engine waiting and writing request records.

Benchmark source `bfc176a219defe4cb59a51e213195304fb5d9976`.

## Synthetic shape sweep

Each cell has 16 measured requests after four warm-ups. Each request generates 32 tokens. Times are in milliseconds. The ranges are minima and maxima.

| Input tokens | Active cap | Mode | TTFT p50 | TTFT range | Latency p50 | Latency range | Tokens/s | Requests/s | Cold load (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 1 | eager | 314.07 | 307.05–336.97 | 6,616.00 | 6,580.13–6,782.76 | 4.826 | 0.151 | 4,415.42 |
| 128 | 1 | resident | 47.22 | 45.54–49.20 | 653.77 | 643.60–688.84 | 48.561 | 1.518 | 1,890.60 |
| 128 | 4 | eager | 343.06 | 322.93–1,338.45 | 7,713.56 | 7,356.84–8,736.63 | 16.233 | 0.507 | 3,211.03 |
| 128 | 4 | resident | 54.57 | 48.43–207.73 | 937.69 | 846.31–1,098.74 | 132.758 | 4.149 | 1,515.26 |
| 512 | 1 | eager | 1,327.27 | 1,272.61–8,917.85 | 7,927.82 | 7,777.41–17,798.30 | 3.287 | 0.103 | 2,784.32 |
| 512 | 1 | resident | 243.55 | 229.24–1,730.14 | 1,062.30 | 1,012.30–4,121.83 | 20.618 | 0.644 | 2,280.45 |
| 512 | 4 | eager | 1,517.13 | 1,409.32–5,957.57 | 10,828.30 | 9,329.13–15,260.07 | 11.068 | 0.346 | 3,647.01 |
| 512 | 4 | resident | 303.50 | 258.12–1,198.11 | 1,887.63 | 1,317.35–3,001.86 | 63.184 | 1.974 | 1,770.14 |
| 1536 | 1 | eager | 4,527.22 | 4,304.96–5,664.23 | 12,112.58 | 11,622.09–13,439.19 | 2.619 | 0.082 | 3,674.27 |
| 1536 | 1 | resident | 1,005.41 | 975.48–1,063.80 | 2,199.58 | 2,159.36–2,299.26 | 14.451 | 0.452 | 1,926.98 |
| 1536 | 4 | eager | 7,173.43 | 4,384.73–18,908.65 | 20,063.77 | 14,839.55–31,857.66 | 5.894 | 0.184 | 3,177.14 |
| 1536 | 4 | resident | 1,828.26 | 1,034.96–4,726.87 | 4,891.26 | 3,110.94–7,868.59 | 24.650 | 0.770 | 2,283.89 |

Exact generated token sequences agree for 96 of 96 matched requests.

## Memory accounting

At model load the runtime reserved 4,294,967,296 bytes, with 2,731,105,792 live aligned bytes across 293 suballocations. The weights occupy 1,976,131,072 bytes. KudaPool's pre-reservation CUDA snapshot reported 7,336,886,272 whole-device free bytes out of 8,546,484,224 total bytes. The device snapshot includes usage outside the runtime-owned arena.

## Dolly arrival trace

The 64-request eager calibration completed 0.4663 requests/s. Each replay offered 0.3264 requests/s with a 120-second timeout. Each seed replays 512 prompts. Engine latency includes waiting from scheduled arrival and excludes tokenization. Both modes use the same recorded arrivals and scheduling policy. Effective batches can differ as requests finish at different times. Latency samples use completed requests. The offered, rejected, and timed-out counts cover every arrival.

| Seed | Mode | Completed | Rejected | Timed out | TTFT p50 (ms) | TTFT p95 (ms) | Latency p50 (ms) | Latency p95 (ms) | Tokens/s | Requests/s | Cold load (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7 | eager | 512/512 | 0 | 0 | 1,228.63 | 13,557.13 | 9,055.33 | 21,704.09 | 11.041 | 0.345 | 2,595.27 |
| 7 | resident | 512/512 | 0 | 0 | 48.94 | 207.75 | 720.72 | 979.26 | 11.117 | 0.347 | 1,896.80 |
| 17 | eager | 512/512 | 0 | 0 | 1,066.56 | 10,997.52 | 8,753.12 | 19,030.93 | 10.655 | 0.333 | 3,251.34 |
| 17 | resident | 512/512 | 0 | 0 | 48.47 | 217.69 | 717.99 | 988.75 | 10.771 | 0.337 | 2,284.57 |
| 27 | eager | 512/512 | 0 | 0 | 693.36 | 5,836.71 | 8,173.94 | 13,482.33 | 9.871 | 0.308 | 2,700.44 |
| 27 | resident | 512/512 | 0 | 0 | 46.71 | 211.52 | 689.15 | 950.08 | 9.911 | 0.310 | 1,694.28 |

| Mode | Median of run TTFT p95 (ms) | Run TTFT p95 range (ms) |
| --- | --- | --- |
| eager | 10,997.52 | 5,836.71–13,557.13 |
| resident | 211.52 | 207.75–217.69 |

## KV capacity pressure

The runtime arena remains 4,096 MiB. The test varies the KV pool inside it. The audit compares completed continuations and cancelled prefixes with the roomy run.

| KV pool (MiB) | Scenario | Completed | Cancelled | Preemptions | Recomputed tokens | Peak logical KV (KiB) |
| --- | --- | --- | --- | --- | --- | --- |
| 12 | cancel | 24 | 8 | 16 | 4096 | 9216 |
| 12 | finish | 32 | 0 | 16 | 4096 | 9216 |
| 48 | cancel | 24 | 8 | 0 | 0 | 36480 |
| 48 | finish | 32 | 0 | 0 | 0 | 36864 |
| 192 | cancel | 24 | 8 | 0 | 0 | 36480 |
| 192 | finish | 32 | 0 | 0 | 0 | 36864 |

## Cases where a resident metric moved in the slower direction

The captured full-completion pairs have no slower resident median latency or throughput.
