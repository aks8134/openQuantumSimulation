"""Offline comparison of every prepared path to the completed S=4 Aer run."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from FinalModel.Model2Experiment import model,run


def validate(folder):
    folder=Path(folder);source,manifest,data=model.load_run(folder);cfg=source['configuration']
    run.audit_execution_code(source)
    study=ROOT/'FinalModel/Model2Population'
    pointer=model.store.read_sealed(study/'aer_saved_S4_run.json')
    original=ROOT/pointer['directory'];context=model.store.read_sealed(original/'context.json')
    audit=model.store.read_sealed(study/'aer_saved_results/S4/independent_audit.json')
    if (context['sha256']!=pointer['context_sha256'] or audit['context_sha256']!=context['sha256']
            or not audit['all_reported_decisions_verified'] or not all(r['passed'] for r in audit['records'])):
        raise ValueError('Original Aer validation receipt differs')
    if (source['physical_sha256']!=context['sources']['physical_sha256']
            or model.store.steps(source['case'])!=model.store.steps(context['sources']['case'])
            or cfg['sampling']['trajectories']!=65536 or cfg['sampling']['shots']!=4
            or cfg['sampling']['trajectory_seed']!=29):raise ValueError('Prepared run is not the validated R65536/S4/seed29 case')
    R=65536;M=23;covered=np.zeros(R,dtype=bool);receipts=[];worst=0.
    for first in range(0,R,64):
        file=original/'batches/seed29'/f'paths_{first:06d}.json'
        metadata=model.store.read_sealed(file);archive=file.with_suffix('.npz')
        if (metadata['context_sha256']!=context['sha256'] or metadata['first']!=first
                or metadata['paths']!=64 or metadata['trajectory_seed']!=29
                or model.store.file_digest(archive)!=metadata['statistics_sha256']):raise ValueError('Aer raw batch changed')
        with np.load(archive,allow_pickle=False) as z:
            np.testing.assert_array_equal(data['choices'][first:first+64],z['choices'][:,:M])
            error=float(abs(data['ideal_paths'][first:first+64]-z['exact_populations'][:,0]).max())
        worst=max(worst,error);covered[first:first+64]=True
        receipts.append(metadata['sha256'])
    if not covered.all() or worst>2e-13:raise ValueError('Prepared population references differ from validated paths')
    np.testing.assert_allclose(data['digital'],context['sources']['exact_digital_mean'][0],atol=2e-14,rtol=0)
    np.testing.assert_allclose(data['ideal_paths'].mean(axis=0),context['sources']['exact_selected_path_means'][0][0],atol=2e-14,rtol=0)
    all_indices=sorted(index for b in manifest['batches'] for index in b['indices'])
    if all_indices!=list(range(R)):raise ValueError('Jobs must partition all paths')
    circuits=shots=evolution_shots=controls=0;maximum=0
    for batch in manifest['batches']:
        rows=model.records(cfg,batch)
        if any(row['basis']!='z' for row in rows):raise ValueError('Unexpected measurement basis')
        maximum=max(maximum,len(rows));circuits+=len(rows);shots+=sum(row['shots'] for row in rows)
        evolution_shots+=sum(row['shots'] for row in rows if row['kind']=='trajectory')
        controls+=sum(row['kind']=='control' for row in rows)
    work=manifest['workload']
    if (circuits!=work['total_circuits'] or shots!=work['total_shots']
            or evolution_shots!=work['evolution_shots'] or controls!=work['control_circuits']):raise ValueError('Workload accounting differs')
    result=model.store.sealed(dict(source_sha256=source['sha256'],aer_context_sha256=context['sha256'],
        aer_independent_audit_sha256=audit['sha256'],aer_batch_receipts_sha256=model.store.digest(receipts),
        checked_paths=R,checked_branch_choices=R*M,every_branch_identical=True,
        maximum_path_population_disagreement=worst,physical_sha256=source['physical_sha256'],
        jobs=len(manifest['batches']),maximum_pubs_per_job=maximum,every_record_uses_Z=True,
        workload=work,no_hardware_jobs_submitted=all(not b.get('job_id') for b in manifest['batches']),
        validator_sha256=model.store.file_digest(__file__)))
    model.store.atomic_json(folder/'preparation_audit.json',result)
    print(f'PASS: all {R:,} paths and {R*M:,} branch choices match the completed Aer input; '
          f'{len(manifest["batches"])} Z-only jobs; maximum reference disagreement {worst:.3g}',flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True)
    validate(parser.parse_args().run)
