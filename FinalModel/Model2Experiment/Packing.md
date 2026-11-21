# Population-only packing optimization

The experiment already uses one Z setting. Each path has one raw circuit
and twelve twirled/folded variants. The useful saving comes from fewer
repetitions of job-local controls, with the validated paths and shots fixed.

| Maximum paths/job | Jobs | Largest PUB count | Total shots | Adjusted RUs, one controller sub-job/job |
|---|---:|---:|---:|---:|
| 192, original | 342 | 2,511 | 5,251,072 | 36.72 |
| 576 | 114 | 7,490 | 2,449,408 | 15.66 |
| 768 | 86 | 9,934 | 2,105,344 | 13.07 |
| **1,024, recommended** | **64** | **13,327** | **1,835,008** | **11.04** |
| 1,536, less headroom | 43 | 19,840 | 1,576,960 | 9.10 |
| 2,048, instruction projection too large | 32 | 26,639 | 1,441,792 | 8.09 |

These are offline estimates, not service quotes. The published controller
heuristic permits 26.8 million low-level instructions per qubit per job.
Sampler permits 10 million executions per job; the recommended job has only
28,672. Older `max_experiments` fields do not specify a current PUB limit.
See [IBM job limits](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/job-limits).

The two native preview paths were counted with the published instruction
weights, plus initialization. At 1,024 paths, the maximum preview path count
times the largest group, with 15% extra variation headroom and controls,
projects to 17.06 million instructions per qubit: 63.7% of the limit. The
balanced 1,536-cap plan projects to 94.8%; the 2,048-cap projection exceeds
the limit. This screens candidates; it does not certify every compiled job.

A full-size cache benchmark repeated two native paths to make 13,327 PUBs.
The uncompressed QPY file was 2,339 MiB, its gzip cache 157 MiB, and peak
process RSS 5,374 MiB. Writing took 87.4 seconds and loading 26.1 seconds on
Linux. Runtime-encoded circuit/shot tuples project to 119.6 MiB, excluding
the small service envelope. This is a transport/memory benchmark, not
compilation of 1,024 unique paths or a hardware submission. Windows timing
and memory, fresh compilation cost and live service acceptance may differ.

The recommendation provides headroom for the earlier 16-GB Windows machine;
it is not a certified global optimum. Two jobs per Runtime batch limits
concurrent preprocessing and is frozen in the new input. It is distinct
from paths per job and is not established as the cause or cure of 9707.

The new trajectory archive is copied byte for byte. Physics, schedule, all
65,536 paths, per-path mitigation seeds, masks, folding factors and S=4 are
retained. Every job keeps its zero/one/held-out mixture controls and their
2,048-shot state/arm budget. Repacking changes calibration frequency and
bootstrap job strata; actual mitigated uncertainty and hardware bias still
require measurement. Ideal Aer acceptance is not a hardware guarantee.

Receipts:

- [Packing comparison](validation/packing_comparison.json)
- [Full-size cache benchmark](validation/packing_benchmark.json)
- [Prepared optimized input](Prepared.md)
