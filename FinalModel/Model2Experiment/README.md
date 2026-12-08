# Model 2 population-only hardware run

Prepared for N=10 using the **original 23-step schedule, R=65,536 and S=4**
that passed the [saved-path Aer check](../Model2Population/SavedAer.md).
This experiment measures all ten populations in **one Z setting** at the
final preparation time, matching the endpoint scope of Model3Experiment.
The eight continuation times remain part of the ideal validation study.

The prepared input is
`hardware_runs/model2_population_R65536_S4_P1024_20261121`.
Preparation and the saved-target preview are offline. No QPU jobs have been
submitted as part of preparing this input.

## Frozen physics and paths

- H=(J/2) sum(XX+YY), J=Gamma=1, zero field.
- Both reservoirs have population 0.25; initial state is `(I/2)^10`.
- 23 equal steps, dt=1.3842105263157896; physical time 31.836842105263166.
- Hamiltonian-first, even/odd bond layers; boundary choices have probabilities
  `[1/8,3/8,1/8,3/8]` for left pump/loss and right pump/loss.
- Boundary collision angle `2 sqrt(2 Gamma dt)`, with active-bath reset after
  every step. The signed bath cosine is preserved.
- Exactly the original seed-29 paths, using physical identity
  `4fc41e8fe40c9a5e94c0b8ff24afa24e56be7956313796a43ab0d6587e22c827`.
  All 65,536 paths are frozen in `paths.npz`; no new branch stream is selected.

The original saved case retains its historical `warped_cosine` family label,
but its actual selected schedule is constant. The separate reoptimized
22-step schedule is not used here. `validate_prepared.py` checks all
1,507,328 preparation branch choices against the completed S=4 Aer input,
and compares every conditional population reference.

## Model 3 mitigation protocol, with populations only

Each path has one raw circuit with four shots. Each of three noise factors
has four manually seeded Pauli-twirled variants, with **one shot per variant**,
preserving four total shots per path and factor. All arms use identical paths.
CZ factors are 1, 1.25 and 1.5 with nested fold subsets and common Pauli frames.
The predeclared unweighted linear ZNE intercept is retained; its weights at
these factors are `[17/6,1/3,-13/6]`. Actual rounded fold factors are recorded
and used in analysis. Resets and dissipative dynamics are not scaled.

Each job includes all-zero, all-one and held-out half-mixture controls in Z,
in raw and terminal-twirled arms, with 2,048 shots per preparation and arm.
Only zero and one fit the marginal affine SPAM response. The half mixture
is held out. Terminal masks are decoded from the `outcome` register alone.
Runtime's additional twirling and DD are disabled, as in Model3Experiment.
Initial system mixtures and bath outcomes are sampled by circuit execution.

There are no XY/YX settings, bond-current objectives, or current estimates.
The population analysis supports single-shot variants directly and uses a
paired bootstrap of complete measured paths, stratified by job, with joint
calibration-count resampling. It does not estimate per-variant uncertainty
from one shot or resample evolution shots a second time. Corrections are not
clipped and calibration diagnostics do not discard unfavorable jobs.

## Workload

| Item | Count |
|---|---:|
| Paths | 65,536 |
| Shots per path, raw arm or twirled noise factor | 4 |
| Measurement settings | Z only |
| Maximum matched paths per job | 1,024 |
| Jobs | 64 |
| Jobs per Runtime batch | 2 |
| Runtime batches | 32 |
| Evolution circuits | 851,968 |
| Control circuits | 960 |
| Total circuits | 852,928 |
| Evolution shots | 1,048,576 |
| Control shots | 786,432 |
| Total shots | 1,835,008 |

Every job contains exactly 1,024 paths with all arms and factors: 13,327 PUBs
and 28,672 shots including controls. The original 192-path plan required
342 jobs and 5,251,072 shots. Repacking cuts jobs by 81.3% and total shots by
65.1%, while retaining every evolution shot and 2,048 shots per control
state/arm/job. Fewer job calibrations change their variance contribution;
hardware uncertainty must still be assessed from the collected counts.

The new input copies `paths.npz` byte for byte from the wholly unsubmitted
192-path input. The old input and ZIP are retained. Submitted runs cannot be
repacked. See [Packing.md](Packing.md) for instruction-load and memory checks
and [Usage.md](Usage.md) for observed hardware charges and the original
offline planning estimate.

The ideal Aer check passed the 0.02 population-target tolerance and 0.004
statistical allowance in three specified replays. This does not certify the
hardware or mitigated estimates: hardware bias remains, and linear ZNE
amplifies independent equal-variance shot standard errors by about 3.58.
The analysis reports observed target errors, digital residuals and bootstrap
uncertainties separately. The hardware-minus-digital residual includes noise
bias and is not a pure sampling error. S=4 is not silently increased.

## Run on the hardware machine

Transfer the repository plus the prepared run's `source.json`, `paths.npz`
and `manifest.json`, or extract the portable
`model2_population_R65536_S4_P1024_20261121.zip` bundle into a separate folder.
Prepared run folders and transfer archives remain local and are ignored by Git.
The bundle includes all required Python code and the frozen input, and excludes
credentials, hardware counts and native circuit caches. Execution needs no C++
compiler, original Aer archives, or saved offline backend snapshot.

In the Qiskit environment used for Model 3, from the repository or extracted
bundle root:

```powershell
python FinalModel/Model2Experiment/run.py execute --run FinalModel/Model2Experiment/hardware_runs/model2_population_R65536_S4_P1024_20261121 --execution-mode batch --jobs-per-batch 2
```

Append `--account-file YOUR_ACCOUNT_FILE` if needed. The tested versions are
Qiskit 2.5.2 and qiskit-ibm-runtime 0.49.0, with NumPy, SciPy and Matplotlib.
The existing account loader also imports qiskit-aer. The physical chain is
the same as Model 3, ordered `[left bath, sites..., right bath]`:
`[106,116,115,114,113,112,111,101,91,81,80,90]`.
It is checked against the connected native target; no claim is made that this
previously chosen chain optimizes a new calibration.

The runner compiles one window of jobs before opening a Runtime batch,
captures the live target, checks ISA support before submission, records job
IDs immediately, closes each batch before collecting, and resumes from the
same manifest. Cached QPY uses the seekable disk loader from the Model 3 fix.
Two jobs per Runtime batch is frozen in the new input, so ordinary resumes
retain it. This limits concurrent preprocessing; it is not a demonstrated
cure for 9701/9707. Paths per job and jobs per Runtime batch are separate.
`--max-jobs N` limits an invocation. Run the same execute command to resume.
An uncertain submission without a saved ID requires reconciliation; the
runner refuses automatic resubmission. Do not regenerate a partially executed
run or overwrite its locally updated manifest.

To collect saved job IDs without submitting or compiling:

```powershell
python FinalModel/Model2Experiment/run.py execute --run FinalModel/Model2Experiment/hardware_runs/model2_population_R65536_S4_P1024_20261121 --collect-only
```

A confirmed remote ERROR/CANCELLED job can be replaced only when explicitly
selected with `--retry-failed-job INDEX`. Its previous ID remains in the
manifest; replacement shots are additional to the workload above.

### Submit remaining jobs while earlier jobs are pending

The ordinary runner collects saved job IDs before submitting its next window.
To queue the remaining jobs immediately, stop that local runner with Ctrl+C
and wait for its prompt. Submitted IBM jobs continue independently. Then run:

```powershell
python .\FinalModel\Model2Experiment\submit_remaining.py `
  --run .\FinalModel\Model2Experiment\hardware_runs\model2_population_R65536_S4_P1024_20261121 `
  --jobs-per-batch 4
```

This separate command uses the original run lock, frozen-code audit, target
checks, compiler and submission functions. It selects only `not_submitted`
jobs without saved IDs. Existing IDs and collected counts are preserved,
including queued jobs and recorded errors. It never requests job results or
authorizes a replacement. It records IDs after every submission, closes each
new Runtime batch, and proceeds to the next group without waiting for results.
The helper's hash and submission selection are recorded in the manifest.

With jobs 0--54 collected and 55--58 already submitted, this selects jobs
59--63: four jobs in one new Runtime batch, then one in another. Compilation
and upload still take place locally before all selected jobs have been queued.
Submitting more jobs does not diagnose or resolve a pending-queue delay.
`--max-jobs N` limits the number of new jobs submitted by this command;
already submitted jobs do not count toward that limit. Repeating the command
skips every saved ID. An interrupted submission without an ID still requires
reconciliation on IBM before resuming.

Use the ordinary runner's `--collect-only` command above to retrieve results
later. Do not run two local submission or collection commands simultaneously
against the same run directory. No experiment input needs to be regenerated.

### Create an explicit duplicate submission without canceling originals

`--retry-failed-job` replaces only remotely confirmed ERROR/CANCELLED jobs.
`submit_remaining.py` preserves every saved ID, so it cannot duplicate queued
jobs in the original directory. To deliberately submit new copies, use a
separate run. Stop any local runner first; original IBM jobs continue.

Run this on the Windows machine that holds the native QPY caches:

```powershell
$originalRun = ".\FinalModel\Model2Experiment\hardware_runs\model2_population_R65536_S4_P1024_20261121"
$duplicateRun = ".\FinalModel\Model2Experiment\hardware_runs\model2_population_duplicate_pending_20261208"

python .\FinalModel\Model2Experiment\duplicate_pending.py --run $originalRun --output $duplicateRun

if ($LASTEXITCODE -eq 0) {
    python .\FinalModel\Model2Experiment\submit_remaining.py --run $duplicateRun --jobs-per-batch 4
}
```

Preparation is offline. It audits the frozen code and input, authenticates the
pending jobs' exact QPY caches, inherits all collected results, and gives only
the uncollected submitted jobs fresh local submission slots. It records their
original IDs and saves an independent `parent_manifest.json`. The original
manifest and remote jobs are preserved. The frozen source, paths, job
membership, shot counts, mitigation seeds and native circuit bytes are reused.
Immutable caches are hard-linked where possible, with ordinary file copying
as a fallback. Either run can subsequently remove its own cache path without
removing the other run's copy.

The December 8 snapshot has 55 collected jobs and nine submitted jobs,
55--63. The duplicate run therefore inherits those 55 results and submits
nine jobs in groups of four, four and one. It adds 119,943 PUBs and 258,048
shots if every duplicate executes. The preparation command does not query
live job status; an original might complete after the local snapshot. Both
sets can execute and incur usage. The finalized Model 2 charges observed so
far are 0.489244 RU/job, giving approximately 4.40 additional RUs for the nine
copies under the same charging behavior; see [Usage.md](Usage.md).

Existing output directories are refused. To resume an already prepared copy,
run only `submit_remaining.py --run $duplicateRun --jobs-per-batch 4`; saved
duplicate IDs are skipped. Collect with `run.py execute --run $duplicateRun
--collect-only` and analyze with `run.py analyze --run $duplicateRun`. Each
trajectory appears once in that run's analysis, combining inherited results
with the new jobs. Do not count both original and duplicate jobs as additional
independent trajectories.

To duplicate **only job 63**, append `--job 63` to the preparation command
and choose a fresh output such as `model2_population_duplicate_job63_20261208`.
Only job 63 receives a new submission slot. Other submitted jobs keep their
existing IDs, even when their completed results have not yet been collected
locally. Their native QPY caches are not required to submit job 63. The
subsequent `submit_remaining.py` command can use `--jobs-per-batch 1
--max-jobs 1`. Use the same single-job output directory for resumes; do not
submit from a previously prepared nine-job duplicate directory.

This is an explicit submission test, not a demonstrated remedy for queue
delays. IBM's [fair-share scheduler](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-platform/fair-share-scheduler)
uses instance-level usage and allocation, and selects the oldest workload
within a selected instance. New copies in the same instance do not acquire a
better fair-share ratio. Reusing QPY avoids transpilation, while circuit
loading, serialization and upload still take time.

Once all jobs are collected, analysis runs automatically. It can also be
rerun using `run.py analyze --run RUN_DIRECTORY`. Output contains populations,
pointwise bootstrap intervals, raw/twirled/ZNE and SPAM-corrected profiles,
job-local controls, figures and CSV. No currents are reconstructed.

## Offline preparation and checks

```sh
.venv-phoenix/bin/python FinalModel/Model2Experiment/run.py prepare --output NEW_RUN_DIRECTORY
.venv-phoenix/bin/python FinalModel/Model2Experiment/validate_prepared.py --run NEW_RUN_DIRECTORY
.venv-phoenix/bin/python FinalModel/Model2Experiment/run.py preview --run NEW_RUN_DIRECTORY --paths 2
.venv-phoenix/bin/python FinalModel/Model2Experiment/run.py bundle --run NEW_RUN_DIRECTORY --output TRANSFER.zip
```

To compare packing choices or repack the original unsubmitted input without
regenerating paths:

```sh
.venv-phoenix/bin/python FinalModel/Model2Experiment/packing.py compare
.venv-phoenix/bin/python FinalModel/Model2Experiment/packing.py repack --output NEW_RUN_DIRECTORY --paths-per-job 1024 --jobs-per-batch 2
```

The full input validator requires the original local Aer batches. Preview
requires the saved Phoenix snapshot and produces a separate offline cache;
it is never reused for live submission. Alternate physical parameters and
schedules are configurable, with fresh references and no inherited accuracy
claim. The compiler-free reference engine uses the same MT19937-64 stream.

Validation is recorded in [Prepared.md](Prepared.md). The focused tests cover
one-shot decoding, fixed budgets, density-matrix physics, native folding and
twirling, job recovery, and population-only reports.
