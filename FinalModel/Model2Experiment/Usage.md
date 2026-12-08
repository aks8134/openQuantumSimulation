# Observed RU usage and original Model 2 planning

## Observed hardware charges: December 8 snapshot

The saved run has 55 collected jobs. Of those, 54 have finalized usage records
and all report **0.489244 RU/job**. The remaining collected job reports the same
value with billing status still pending. These observed charges supersede the
original 11--13.4 RU offline estimate below.

| Scope | RUs at the observed finalized per-job charge |
|---|---:|
| One successful job | 0.489244 |
| Nine original pending jobs, if executed | 4.403196 |
| Nine explicit duplicate jobs, if executed | 4.403196 additional |
| Both nine-job sets | 8.806392 |
| Full original 64-job preparation | 31.311616 |

Only the per-job charge above is measured. Projected totals assume the same
future charge and exclude any charges from failed/canceled attempts or other
instance users. The cause of the difference from the offline estimate has not
been established. Use the observed hardware charge when budgeting a duplicate
submission; it remains a projection, not a guaranteed upper bound.

The source of these figures is the per-job `job_metrics.usage` in the saved
[manifest](hardware_runs/model2_population_R65536_S4_P1024_20261121/manifest.json).

## Original offline planning estimate (superseded)

The recommended input keeps **23 steps, R=65,536, S=4, Z populations only**,
with **1,024 paths/job, 64 jobs and two jobs per Runtime batch**.

**Original estimate: about 11 RUs with one controller sub-job per submitted job, or
13.4 RUs with two. Allow about 15 RUs for planning; this is not a hard cap.**

| Component | Original 192-path plan | Optimized 1,024-path plan |
|---|---:|---:|
| Jobs | 342 | 64 |
| Evolution shots | 1,048,576 | 1,048,576 |
| Control shots | 4,202,496 | 786,432 |
| Total shots | 5,251,072 | 1,835,008 |
| Evolution baseline RUs | 4.732 | 4.732 |
| Control baseline RUs | 17.723 | 3.317 |
| Job-overhead baseline RUs, one sub-job/job | 11.400 | 2.133 |
| Total baseline RUs | 33.855 | 10.182 |
| Model-3-ratio-adjusted RUs | 36.716 | 11.042 |

The baseline follows IBM's approximation:
`T = sum_subjobs(overhead) + sum_circuits shots * (rep_delay + init_time + duration)`.
It uses a 250-microsecond repetition delay, a saved-target 0.4-microsecond
initial reset and two seconds overhead per controller sub-job. The native
preview has 325.78 microseconds of shot-weighted evolution duration per path
across all variants, and 32.3584 milliseconds across all controls per job,
before repetition delay and initialization. Durations were calculated using
Qiskit's estimate_duration(target), not logical-gate timing guesses.

The 86 successful Model 3 jobs recorded 25.212716 RUs; the same local model
predicted 23.247666. Multiplying by their ratio, 1.084527, gives the adjusted
figures above. This is a planning comparison, not a universal billing factor
or confidence interval. Historical failed-attempt usage is not fully present
and is excluded from that comparison.

IBM may split a submitted job into multiple controller sub-jobs. One extra
sub-job per job adds 128 seconds across this plan, giving about 13.36 adjusted
RUs. Calibration, repetition delay, additional subdivision and replacement
attempts can increase usage. Local estimates cannot certify service admission
or eliminate errors 9701/9707.

No account or service was accessed for this optimization. The target is saved
data and the repetition delay was not verified live. The pinned Runtime 0.49.0
runner does not expose the newer dry-run interface. A supported service-side
estimate under an eligible plan on the Phoenix-capable machine would provide
better evidence without substituting a local estimate for actual usage.

One RU is one minute of standard QPU compute time. Batch usage is cumulative
QPU-lock time, not the eight-hour batch lifetime. See
[plans](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-platform/plans-overview) and
[workload usage](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/estimate-job-run-time).

The complete comparison is [packing_comparison.json](validation/packing_comparison.json).
The original 192-path usage receipt is retained in its old run folder. The
optimized receipt is [usage_estimate.json](hardware_runs/model2_population_R65536_S4_P1024_20261121/usage_estimate.json).
