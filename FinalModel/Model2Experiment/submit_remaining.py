"""Submit unsubmitted Model 2 jobs without waiting for existing job results.

The frozen runner and circuit code are reused unchanged. Jobs with saved IDs,
including queued jobs and failed attempts, are never replaced by this command.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from FinalModel.Model2Experiment import model, run


def submit_remaining(folder, account_file=None, *, jobs_per_batch=4,
                     batch_max_time=None, max_jobs=None, service=None,
                     backend=None, sampler_factory=None, batch_factory=None):
    """Lock the original run and submit jobs without IDs, without collecting results."""
    if max_jobs is not None and (type(max_jobs) is not int or max_jobs < 1):
        raise ValueError('max-jobs must be a positive integer')
    folder = Path(folder)
    with run.execution_lock(folder/'execution.lock'):
        source, manifest, data = model.load_run(folder)
        run.audit_execution_code(source)
        cfg = source['configuration']
        h = cfg['hardware']
        policy = model.execution_options(cfg, 'batch', jobs_per_batch, batch_max_time)
        ambiguous = [b['index'] for b in manifest['batches']
                     if b['status'] == 'submitting' and not b.get('job_id')]
        if ambiguous:
            raise ValueError(f'Submission interrupted before a job ID was saved in batches {ambiguous}; '
                             'reconcile on IBM before resuming. No automatic resubmission.')
        inconsistent = [b['index'] for b in manifest['batches']
                        if b['status'] == 'not_submitted' and b.get('job_id')]
        if inconsistent:
            raise ValueError(f'Jobs {inconsistent} are marked not_submitted but have saved IDs; '
                             'reconcile the manifest before submitting.')
        planned = [b for b in manifest['batches']
                   if b['status'] == 'not_submitted' and not b.get('job_id')]
        if max_jobs is not None:
            planned = planned[:max_jobs]
        retained = {str(b['index']): b['job_id'] for b in manifest['batches']
                    if b['status'] != 'collected' and b.get('job_id')}
        print(f"Frozen run: N={cfg['physics']['N']}, steps={source['case']['steps']}, "
              f"R={cfg['sampling']['trajectories']}, S={cfg['sampling']['shots']}; "
              f"paths_per_job={h['paths_per_job']}, total_jobs={manifest['workload']['jobs']}; "
              f"submission only, jobs_per_batch={policy['jobs_per_batch']}", flush=True)
        print(f"Keeping existing jobs {list(retained)}; no results will be requested.", flush=True)
        if not planned:
            print('No unsubmitted jobs remain; no Runtime requests made.', flush=True)
            return manifest
        print(f"Will submit jobs {[b['index'] for b in planned]}", flush=True)
        if service is None and backend is None:
            service = run.original_hardware.make_service(SimpleNamespace(account_file=account_file))
        if backend is None:
            backend = service.backend(h['backend'], use_fractional_gates=False)
        if backend.name != h['backend']:
            raise ValueError('wrong live backend')
        live = folder/'live_target'
        if not (live/'target.json').exists():
            model.store.capture_snapshot(backend, live)
        target, metadata = model.store.load_snapshot(live)
        model.store.chain_layout(target, source['case']['N'], supplied=h['physical_path'])
        if metadata['backend'] != h['backend']:
            raise ValueError('target/backend mismatch')
        if sampler_factory is None:
            from qiskit_ibm_runtime import SamplerV2
            sampler_factory = SamplerV2
        if batch_factory is None:
            from qiskit_ibm_runtime import Batch
            batch_factory = Batch
        # Closing an interrupted batch preserves its already queued jobs.
        for group in manifest.get('runtime_batches', []):
            if group['status'] != 'closed':
                if service is None:
                    raise ValueError('service required to close an interrupted Runtime batch')
                remote = batch_factory.from_id(group['runtime_batch_id'], service=service)
                run.close_runtime_batch(folder, manifest, group, remote)
        receipt = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                       helper_sha256=model.store.file_digest(Path(__file__)),
                       job_indices=[b['index'] for b in planned],
                       retained_job_ids=retained, jobs_per_batch=policy['jobs_per_batch'],
                       runtime_batch_ids=[], status='submitting')
        manifest.setdefault('submission_only_passes', []).append(receipt)
        model.store.atomic_json(folder/'manifest.json', manifest)
        try:
            size = policy['jobs_per_batch']
            for start in range(0, len(planned), size):
                jobs = run.submit_runtime_batch(
                    folder, source, manifest, data, planned[start:start+size],
                    target, metadata, backend, sampler_factory, batch_factory, policy)
                receipt['runtime_batch_ids'].append(jobs[0][0]['runtime_batch_id'])
                model.store.atomic_json(folder/'manifest.json', manifest)
                del jobs
        except BaseException:
            receipt.update(status='interrupted', updated_utc=datetime.now(timezone.utc).isoformat())
            model.store.atomic_json(folder/'manifest.json', manifest)
            raise
        receipt.update(status='submitted', updated_utc=datetime.now(timezone.utc).isoformat())
        model.store.atomic_json(folder/'manifest.json', manifest)
        print(f'Submitted {len(planned)} jobs; no results collected. '
              'Use run.py execute --run RUN_DIRECTORY --collect-only to collect saved IDs.', flush=True)
        return manifest


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--account-file', type=Path)
    parser.add_argument('--jobs-per-batch', type=int, default=4)
    parser.add_argument('--batch-max-time', type=int, metavar='SECONDS')
    parser.add_argument('--max-jobs', type=int,
                        help='Maximum number of unsubmitted jobs to submit in this invocation')
    options = parser.parse_args(arguments)
    return submit_remaining(options.run, options.account_file,
                            jobs_per_batch=options.jobs_per_batch,
                            batch_max_time=options.batch_max_time, max_jobs=options.max_jobs)


if __name__ == '__main__':
    main()
