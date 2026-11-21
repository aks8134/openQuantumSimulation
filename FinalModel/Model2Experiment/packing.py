"""Offline population-only packing study, frozen-path repacking and cache test.

No account, Runtime service, or QPU is accessed. Repacking is permitted only
for a wholly unsubmitted run, and copies its exact trajectory archive bytes.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from qiskit import qpy
from qiskit_ibm_runtime import RuntimeEncoder
from FinalModel.Model2Experiment import model, circuits, run

BASELINE = model.DIRECTORY/'hardware_runs/model2_population_R65536_S4_P192_20261121'
INSTRUCTION_COST = dict(rz=1, delay=1, sx=2, x=2, cx=5, cz=5, ecr=5,
                        measure=10, reset=17, init=50)
INSTRUCTION_LIMIT = 26_800_000


def preview_metrics(folder):
    """Measure the native preview, not a formula for uncompiled logical gates."""
    record = model.store.read_sealed(folder/'offline_preview/batch_00000.json')
    path = folder/'offline_preview/batch_00000.qpy.gz'
    if model.store.file_digest(path) != record['qpy_sha256']:
        raise ValueError('Preview QPY differs from its sealed receipt')
    pubs = circuits.load_cached_qpy(path)
    if len(pubs) != len(record['circuits']):
        raise ValueError('Preview count mismatch')
    paths = defaultdict(Counter)
    controls = Counter()
    path_bytes = defaultdict(int)
    control_bytes = 0
    for qc, row in zip(pubs, record['circuits']):
        if row['basis'] != 'z':
            raise ValueError('Population planning requires Z only')
        cost = Counter()
        positions = {q: i for i, q in enumerate(qc.qubits)}
        for item in qc.data:
            if item.operation.name == 'barrier':
                continue
            for q in item.qubits:
                cost[positions[q]] += INSTRUCTION_COST[item.operation.name]
        # Include initialization in the per-qubit heuristic as a conservative
        # extra charge; it is not multiplied by shots for instruction memory.
        for q in cost:
            cost[q] += INSTRUCTION_COST['init']
        encoded = len(json.dumps((qc, [], row['shots']), cls=RuntimeEncoder).encode())
        if row['kind'] == 'trajectory':
            paths[row['trajectory']].update(cost)
            path_bytes[row['trajectory']] += encoded
        else:
            controls.update(cost)
            control_bytes += encoded
    buf = io.BytesIO()
    qpy.dump(pubs, buf)
    total_uncompressed = buf.tell()
    # Controls are very short. Count their exact standalone QPY size; header
    # overhead makes this a slightly conservative size subtraction estimate.
    cb = io.BytesIO()
    qpy.dump([qc for qc, row in zip(pubs, record['circuits']) if row['kind'] == 'control'], cb)
    control_qpy = cb.tell()
    return dict(preview_paths=len(paths), preview_circuits=len(pubs),
                preview_sha256=record['sha256'],
                maximum_path_per_qubit_instructions=max(max(c.values()) for c in paths.values()),
                maximum_control_per_qubit_instructions=max(controls.values()),
                maximum_encoded_bytes_per_path=max(path_bytes.values()),
                encoded_control_bytes=control_bytes,
                uncompressed_QPY_bytes_per_path=(total_uncompressed-control_qpy)/len(paths),
                control_QPY_bytes=control_qpy,
                instruction_limit=INSTRUCTION_LIMIT,
                instruction_weights=INSTRUCTION_COST), pubs, record['circuits']


def comparison(folder, candidates=(192, 384, 576, 768, 1024, 1536, 2048)):
    source, manifest, _ = model.load_run(folder)
    run.audit_execution_code(source)
    measured, _, _ = preview_metrics(folder)
    usage = model.store.read_sealed(folder/'usage_estimate.json')
    if usage['source_sha256'] != source['sha256']:
        raise ValueError('Usage baseline belongs to a different run')
    cfg = source['configuration']
    control_shots = 6*cfg['mitigation']['control_shots']
    per_job = control_shots*(usage['assumed_rep_delay_seconds']+usage['snapshot_initial_reset_seconds'])
    per_job += usage['shot_weighted_control_seconds_per_job']
    rows = []
    for packing in candidates:
        changed = copy.deepcopy(cfg)
        changed['hardware'].update(paths_per_job=packing, jobs_per_batch=2)
        work = model.workload(changed)
        groups = model.batches(changed)
        largest = max(len(b['indices']) for b in groups)
        baseline = (work['evolution_shots']*(usage['assumed_rep_delay_seconds']+usage['snapshot_initial_reset_seconds'])
                    +cfg['sampling']['trajectories']*usage['shot_weighted_evolution_seconds_per_path']
                    +work['jobs']*(per_job+usage['overhead_seconds_per_subjob']))/60
        instruction = measured['maximum_control_per_qubit_instructions']
        instruction += 1.15*largest*measured['maximum_path_per_qubit_instructions']
        rows.append(dict(paths_per_job_maximum=packing, actual_largest_path_group=largest,
                         jobs=work['jobs'], runtime_batches_at_two_jobs=work['runtime_batches'],
                         maximum_PUBs=13*largest+15, **{k: work[k] for k in
                         ('total_circuits', 'evolution_shots', 'control_shots', 'total_shots')},
                         maximum_shots_per_job=16*largest+control_shots,
                         projected_instruction_count_with_15_percent_headroom=instruction,
                         fraction_of_instruction_limit=instruction/INSTRUCTION_LIMIT,
                         projected_uncompressed_QPY_MiB=(largest*measured['uncompressed_QPY_bytes_per_path']
                                                         +measured['control_QPY_bytes'])/2**20,
                         projected_encoded_tuple_MiB=(largest*measured['maximum_encoded_bytes_per_path']
                                                      +measured['encoded_control_bytes'])/2**20,
                         baseline_RUs_one_subjob=baseline,
                         historical_ratio_adjusted_RUs_one_subjob=baseline*usage['empirical_ratio'],
                         historical_ratio_adjusted_RUs_two_subjobs=(baseline+work['jobs']*2/60)*usage['empirical_ratio']))
    return model.store.sealed(dict(parent_source_sha256=source['sha256'], preview_measurements=measured,
        candidates=rows, recommended_paths_per_job=1024, recommended_jobs_per_batch=2,
        reason='64 jobs; substantial calibration savings with controller and 16-GB workstation headroom. '
               '1536 has less instruction headroom and larger uploads; 2048 exceeds the preview-derived instruction projection.',
        scope='Offline estimates from two compiled paths. Instruction projections include 15% headroom, '
              'not a proof for every path. Execution count, controller subdivision and live service acceptance '
              'must still be checked on the execution machine. No hardware jobs submitted.',
        RU_assumptions=usage, optimizer_sha256=model.store.file_digest(__file__)))


def repack(folder, output, paths_per_job=1024, jobs_per_batch=2):
    source, manifest, _ = model.load_run(folder)
    run.audit_execution_code(source)
    if (manifest.get('runtime_batches') or any(b['status'] != 'not_submitted' or b.get('job_id')
                                              or b.get('previous_attempts') for b in manifest['batches'])):
        raise ValueError('Repack only a wholly unsubmitted run; submitted job membership is immutable')
    cfg = copy.deepcopy(source['configuration'])
    cfg['hardware'].update(paths_per_job=paths_per_job, jobs_per_batch=jobs_per_batch)
    model.validate_config(cfg)
    work = model.workload(cfg)
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(folder/'paths.npz', output/'paths.npz')
    updated = {k: copy.deepcopy(v) for k, v in source.items() if k != 'sha256'}
    updated['configuration'] = cfg
    updated['code'][str(Path(__file__).resolve().relative_to(ROOT))] = model.store.file_digest(__file__)
    try:
        parent_name = str(folder.resolve().relative_to(ROOT))
    except ValueError:
        parent_name = str(folder.resolve())
    updated['packing_provenance'] = dict(parent_source_sha256=source['sha256'],
        parent_run=parent_name,
        parent_paths_sha256=source['paths_sha256'],
        created_utc=datetime.now(timezone.utc).isoformat(),
        changes=['hardware.paths_per_job', 'hardware.jobs_per_batch'],
        description='Exact trajectory archive bytes, physics, step sequence, per-path mitigation seeds and shot budgets retained')
    if model.store.file_digest(output/'paths.npz') != source['paths_sha256']:
        raise ValueError('Frozen path copy differs')
    updated = model.store.sealed(updated)
    planned = dict(experiment=manifest['experiment'], source_sha256=updated['sha256'],
                   workload=work, status='planned', batches=model.batches(cfg))
    model.store.atomic_json(output/'source.json', updated)
    model.store.atomic_json(output/'manifest.json', planned)
    checked, _, _ = model.load_run(output)
    run.audit_execution_code(checked)
    return output, planned


def benchmark(folder, paths, output):
    """Full-size transport/RSS test using repeated native preview programs."""
    import resource  # Only this Linux offline benchmark needs resource.
    measured, pubs, rows = preview_metrics(folder)
    indices = sorted({r['trajectory'] for r in rows if r['kind'] == 'trajectory'})
    groups = [[qc for qc, row in zip(pubs, rows) if row.get('trajectory') == index
               and row['kind'] == 'trajectory'] for index in indices]
    controls = [qc for qc, row in zip(pubs, rows) if row['kind'] == 'control']
    big = [qc for i in range(paths) for qc in groups[i % len(groups)]] + controls
    expected = paths*13+15
    if len(big) != expected:
        raise ValueError('Benchmark preview does not have 13 variants per path')
    with tempfile.TemporaryDirectory(prefix='model2-packing-') as temporary:
        path = Path(temporary)/'job.qpy.gz'
        start = time.perf_counter()
        circuits.write_cached_qpy(path, big)
        writing = time.perf_counter()-start
        compressed = path.stat().st_size
        del big, pubs, groups, controls
        start = time.perf_counter()
        loaded = circuits.load_cached_qpy(path)
        loading = time.perf_counter()-start
        assert len(loaded) == expected
        for i in (0, 13, expected-16):
            assert loaded[i].count_ops().get('reset') == 23
            assert len(next(reg for reg in loaded[i].cregs if reg.name == 'outcome')) == 10
        result = model.store.sealed(dict(paths=paths, PUBs=expected,
            scope='Offline transport benchmark: two native paths repeated, not a newly sampled hardware ensemble',
            source_preview_sha256=measured['preview_sha256'],
            cache_compressed_MiB=compressed/2**20, write_seconds=writing, load_seconds=loading,
            peak_process_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            projected_encoded_tuple_MiB=(paths*measured['maximum_encoded_bytes_per_path']+measured['encoded_control_bytes'])/2**20,
            no_hardware_jobs_submitted=True, benchmark_sha256=model.store.file_digest(__file__)))
        model.store.atomic_json(output, result)
        print(json.dumps(result, indent=2), flush=True)
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    compare = sub.add_parser('compare')
    compare.add_argument('--run', type=Path, default=BASELINE)
    compare.add_argument('--output', type=Path, default=model.DIRECTORY/'validation/packing_comparison.json')
    rep = sub.add_parser('repack')
    rep.add_argument('--run', type=Path, default=BASELINE)
    rep.add_argument('--output', type=Path, required=True)
    rep.add_argument('--paths-per-job', type=int, default=1024)
    rep.add_argument('--jobs-per-batch', type=int, default=2)
    bench = sub.add_parser('benchmark')
    bench.add_argument('--run', type=Path, default=BASELINE)
    bench.add_argument('--paths', type=int, default=1024)
    bench.add_argument('--output', type=Path, default=model.DIRECTORY/'validation/packing_benchmark.json')
    options = parser.parse_args()
    if options.action == 'compare':
        result = comparison(options.run)
        model.store.atomic_json(options.output, result)
        print(json.dumps(result, indent=2), flush=True)
    elif options.action == 'repack':
        path, manifest = repack(options.run, options.output, options.paths_per_job, options.jobs_per_batch)
        print(json.dumps(dict(run=str(path), **manifest['workload']), indent=2), flush=True)
    else:
        benchmark(options.run, options.paths, options.output)
