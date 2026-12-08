"""Prepare a separate run with fresh submissions for locally submitted jobs.

This is an explicit duplicate-execution experiment, not failed-job recovery.
It makes no IBM requests. The original run, remote jobs and saved IDs are
preserved. The normal submit_remaining.py command submits the new copies.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from FinalModel.Model2Experiment import circuits, model, run


def _relative_file(folder, name):
    """Accept relative record paths from Windows or Unix, confined to the run."""
    relative = Path(str(name).replace('\\', '/'))
    path = (folder/relative).resolve()
    if relative.is_absolute() or folder not in path.parents or not path.is_file():
        raise ValueError(f'Missing or invalid run file: {name}')
    return path, relative


def _reuse_file(source, destination):
    """Share immutable bytes on the same disk; copy if hard links are unavailable."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def prepare_duplicates(parent, output, *, job_indices=None):
    """Copy a frozen plan, retaining collected results and duplicating pending jobs."""
    parent = Path(parent).resolve()
    output = Path(output).resolve()
    if output == parent or parent in output.parents:
        raise ValueError('Duplicate run must be separate from the original run directory')
    if output.exists():
        raise ValueError('Output already exists; resume that run instead of recreating it')
    with run.execution_lock(parent/'execution.lock'):
        source, manifest, _ = model.load_run(parent)
        run.audit_execution_code(source)
        if manifest.get('duplicate_run'):
            raise ValueError('Use the original run as parent; refusing to duplicate a duplicate run')
        selected = [b for b in manifest['batches'] if b['status'] != 'collected']
        if not selected:
            raise ValueError('All original jobs are collected; there are no pending jobs to duplicate')
        if any(b['status'] != 'submitted' or not b.get('job_id') for b in selected):
            raise ValueError('Every uncollected job must have a saved submitted ID; '
                             'reconcile unsubmitted or ambiguous jobs in the original run first')
        if job_indices is not None:
            requested = set(job_indices)
            if not requested or any(type(i) is not int or i < 0 for i in requested):
                raise ValueError('Select at least one nonnegative integer job index')
            missing = requested - {b['index'] for b in selected}
            if missing:
                raise ValueError(f'Jobs {sorted(missing)} are missing or already collected; refusing duplication')
            selected = [b for b in selected if b['index'] in requested]
        for batch in selected:
            if batch.get('result_file') or (parent/'counts'/f"batch_{batch['index']:05d}.json").exists():
                raise ValueError(f"Job {batch['index']} already has results; reconcile the original manifest first")
        metadata = model.store.read_sealed(parent/'live_target'/'target.json')
        if model.store.file_digest(parent/'live_target'/'target.pkl') != metadata['target_sha256']:
            raise ValueError('Original target snapshot hash mismatch')
        additional_circuits = additional_shots = 0
        for batch in selected:
            qpy_file = parent/'native'/f"batch_{batch['index']:05d}.qpy.gz"
            if not qpy_file.is_file():
                raise ValueError(f"Missing compiled cache for job {batch['index']}: {qpy_file}. "
                                 'Run this command on the Windows compilation machine.')
            record = circuits.verify_cached_batch(parent/'native', source, batch, metadata)
            if record is None:
                raise ValueError(f"Missing compiled records for job {batch['index']}")
            additional_circuits += len(record['circuits'])
            additional_shots += sum(r['shots'] for r in record['circuits'])
            print(f"Verified reusable cache for job {batch['index']} ({len(record['circuits'])} PUBs)", flush=True)
        # Manifest is a private copy. Compiled caches and collected data are
        # immutable, so hard-linking them preserves either run if the other
        # later removes its own QPY cache after collection.
        parent_manifest = (parent/'manifest.json').read_bytes()
        copied = copy.deepcopy(manifest)
        copied.update(status='planned', runtime_batches=[], submission_only_passes=[])
        provenance = dict(
            artifact_type='model2_duplicate_pending_v1',
            created_utc=datetime.now(timezone.utc).isoformat(),
            helper_sha256=model.store.file_digest(Path(__file__)),
            parent_run=str(parent),
            parent_manifest_sha256=model.store.file_digest(parent/'manifest.json'),
            source_sha256=source['sha256'],
            inherited_collected_jobs=[b['index'] for b in manifest['batches'] if b['status'] == 'collected'],
            retained_submitted_jobs=[dict(index=b['index'], job_id=b['job_id'])
                                     for b in manifest['batches'] if b['status'] == 'submitted'
                                     and b['index'] not in {s['index'] for s in selected}],
            duplicated_jobs=[dict(index=b['index'], original_job_id=b['job_id'],
                                 original_runtime_batch_id=b.get('runtime_batch_id')) for b in selected],
            additional_jobs=len(selected), additional_circuits=additional_circuits,
            additional_shots=additional_shots,
            status_scope='Original submitted status is local; original remote jobs are not queried or canceled.',
            analysis_scope='One result per trajectory. Collected originals are inherited; new copies fill the remaining jobs. '
                           'Do not pool the original and duplicate jobs as independent trajectories.')
        copied['duplicate_run'] = provenance
        selected_indices = {b['index'] for b in selected}
        output.mkdir(parents=True, exist_ok=False)
        try:
            for name in ('source.json', 'paths.npz', 'live_target/target.json', 'live_target/target.pkl'):
                _reuse_file(parent/name, output/name)
            (output/'parent_manifest.json').write_bytes(parent_manifest)
            for batch in copied['batches']:
                records_file, relative = _relative_file(parent, batch['records_file'])
                _reuse_file(records_file, output/relative)
                batch['records_file'] = relative.as_posix()
                if batch['index'] in selected_indices:
                    _reuse_file(parent/'native'/f"batch_{batch['index']:05d}.qpy.gz",
                               output/'native'/f"batch_{batch['index']:05d}.qpy.gz")
                    batch['duplicate_of'] = dict(parent_run=str(parent), job_id=batch['job_id'],
                                                runtime_batch_id=batch.get('runtime_batch_id'))
                    for key in ('job_id', 'execution_mode', 'runtime_batch_id', 'collection_error',
                                'job_metrics', 'job_metrics_unavailable', 'native_qpy_retained'):
                        batch.pop(key, None)
                    batch.update(status='not_submitted', job_id=None)
                elif batch['status'] == 'collected':
                    result_file, relative = _relative_file(parent, batch['result_file'])
                    counts = model.store.read_sealed(result_file)
                    record = model.store.read_sealed(records_file)
                    if (counts['source_sha256'] != source['sha256']
                            or record['source_sha256'] != source['sha256']
                            or counts['sha256'] != batch['result_sha256']
                            or counts['compiled_sha256'] != record['sha256']
                            or counts['job_id'] != batch['job_id']):
                        raise ValueError(f"Collected job {batch['index']} provenance changed")
                    _reuse_file(result_file, output/relative)
                    batch['result_file'] = relative.as_posix()
                    print(f"Retained collected job {batch['index']}", flush=True)
                else:
                    # Unselected submitted jobs retain their existing IDs.
                    # submit_remaining.py skips them, even if the parent's
                    # local manifest has not yet collected their results.
                    print(f"Retained existing job {batch['index']}: {batch['job_id']}", flush=True)
            model.store.atomic_json(output/'manifest.json', copied)
            model.load_run(output)
            if (parent/'manifest.json').read_bytes() != parent_manifest:
                raise ValueError('Original manifest changed during preparation')
        except BaseException:
            shutil.rmtree(output)
            raise
        print(json.dumps(dict(duplicate_run=str(output),
                              jobs_to_submit=sorted(selected_indices),
                              inherited_collected_jobs=len(provenance['inherited_collected_jobs']),
                              additional_circuits=additional_circuits,
                              additional_shots=additional_shots,
                              source_sha256=source['sha256'],
                              original_jobs='Preserved; both sets may execute and consume usage.',
                              next_command='Run submit_remaining.py --run DUPLICATE_RUN --jobs-per-batch 4'),
                         indent=2), flush=True)
        return output


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='Original partially collected run')
    parser.add_argument('--output', type=Path, required=True, help='New, separate duplicate run directory')
    parser.add_argument('--job', type=int, action='append', metavar='INDEX',
                        help='Duplicate only this job index; repeat to select several. Defaults to all uncollected submitted jobs.')
    options = parser.parse_args(arguments)
    return prepare_duplicates(options.run, options.output, job_indices=options.job)


if __name__ == '__main__':
    main()
