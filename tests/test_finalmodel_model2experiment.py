"""Frozen Model 2 paths, one-shot variants and recoverable Z-only execution."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import numpy as np
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import DensityMatrix,Kraus
from FinalModel.Model2Experiment import model,circuits,analysis,run,packing,submit_remaining,duplicate_pending


def config():
    cfg=model.load_config(model.DIRECTORY/'config.json')
    cfg['physics']['N']=2
    cfg['schedule']={'mode':'manual','step_dts':[.12,1.3842105263157896]}
    cfg['sampling'].update(trajectories=4,reference_engine='portable')
    cfg['mitigation']['control_shots']=16
    cfg['hardware'].update(physical_path=[0,1,2,3],paths_per_job=2,execution_mode='batch')
    cfg['analysis']['bootstrap']=100
    return cfg


def backend():
    return GenericBackendV2(4,basis_gates=['rz','sx','x','cz'],
        coupling_map=[[0,1],[1,0],[1,2],[2,1],[2,3],[3,2]],seed=11)


def probabilities(qc,sites):
    rho=DensityMatrix.from_label('0'*qc.num_qubits)
    dephase=Kraus([np.diag([1,0]),np.diag([0,1])])
    for item in qc.data:
        args=[qc.find_bit(q).index for q in item.qubits];op=item.operation
        if op.name=='barrier':continue
        if op.name=='measure':rho=rho.evolve(dephase,args)
        elif op.name=='reset':rho=rho.reset(args)
        else:rho=rho.evolve(op,args)
    return rho.probabilities(qargs=sites)


def runtime_result(rows):
    result=[]
    for row in rows:
        S=row['shots'];control=row.get('control')
        if control in ('all_zero','all_one'):
            logical={'00' if control=='all_zero' else '11':S}
        elif S==1:logical={'11' if row['variant']%2 else '00':1}
        else:logical={'00':S//2,'11':S-S//2}
        physical={format(int(k,2)^row['mask'],'02b'):v for k,v in logical.items()}
        result.append(SimpleNamespace(data=SimpleNamespace(outcome=SimpleNamespace(get_counts=lambda c=physical:c))))
    return result


class Model2HardwareTests(unittest.TestCase):
    def prepare(self,tmp,cfg):
        path=Path(tmp)/'config.json';path.write_text(json.dumps(cfg))
        with contextlib.redirect_stdout(io.StringIO()):return model.prepare(path,Path(tmp)/'run')[0]

    def test_default_schedule_identity_and_population_workload(self):
        cfg=model.load_config(model.DIRECTORY/'config.json');case=model.make_case(cfg);work=model.workload(cfg)
        self.assertEqual(case['steps'],23);self.assertAlmostEqual(case['constant_dt'],1.3842105263157896)
        self.assertEqual(model.sampling.physical_identity(case),'4fc41e8fe40c9a5e94c0b8ff24afa24e56be7956313796a43ab0d6587e22c827')
        self.assertEqual((cfg['sampling']['trajectories'],cfg['sampling']['shots']),(65536,4))
        self.assertEqual(work['bases'],['z']);self.assertEqual(work['jobs'],64)
        self.assertEqual(cfg['hardware']['paths_per_job'],1024)
        self.assertEqual(cfg['hardware']['jobs_per_batch'],2)
        self.assertEqual(work['runtime_batches'],32);self.assertEqual(work['total_circuits'],852928)
        self.assertEqual(work['total_shots'],1835008)
        self.assertEqual(work['evolution_shots'],1048576);self.assertEqual(work['control_shots'],786432)
        cfg['physics']['p_left']=.9
        with self.assertRaisesRegex(ValueError,'Saved schedule physics'):model.make_case(cfg)

    def test_each_factor_has_four_shots_and_one_shot_per_variant(self):
        cfg=config();rows=model.records(cfg,model.batches(cfg)[0])
        self.assertEqual(len(rows),41);self.assertEqual({r['basis'] for r in rows},{'z'})
        for index in model.batches(cfg)[0]['indices']:
            selected=[r for r in rows if r.get('trajectory')==index]
            self.assertEqual(len(selected),13)
            self.assertEqual(sum(r['shots'] for r in selected if r['arm']=='raw'),4)
            for factor in range(3):
                variants=[r for r in selected if r['arm']=='twirled' and r['factor_index']==factor]
                self.assertEqual([r['shots'] for r in variants],[1]*4)
        cfg['sampling']['shots']=3
        with self.assertRaisesRegex(ValueError,'shots must divide'):model.validate_config(cfg)

    def test_single_shot_decoding_and_matched_statistics(self):
        np.testing.assert_array_equal(analysis.population(analysis.decode({'01':1},2,3),2),[0,1])
        cfg=config();batch=model.batches(cfg)[0];rows=model.records(cfg,batch)
        for row in rows:row['actual_factor']=cfg['mitigation']['fold_factors'][row.get('factor_index',0)]
        obs=[{'outcome_counts':p.data.outcome.get_counts()} for p in runtime_result(rows)]
        values,scales,controls=analysis.batch_features(cfg,rows,obs,batch['indices'])
        np.testing.assert_allclose(values,.5,atol=1e-14);np.testing.assert_allclose(scales,.5)
        with self.assertRaisesRegex(ValueError,'duplicate'):
            analysis.batch_features(cfg,rows+[rows[0]],obs+[obs[0]],batch['indices'])
        with self.assertRaisesRegex(ValueError,'missing'):
            i=next(i for i,r in enumerate(rows) if r['kind']=='trajectory')
            analysis.batch_features(cfg,rows[:i]+rows[i+1:],obs[:i]+obs[i+1:],batch['indices'])
        with self.assertRaises(ValueError):analysis.decode({'000':1},2)

    def test_portable_stream_matches_cpp_and_density_matrix(self):
        cfg=config();cfg['sampling']['trajectories']=8;case=model.make_case(cfg)
        portable=model.references(cfg,case);cfg['sampling']['reference_engine']='cpp'
        cpp=model.references(cfg,case)
        np.testing.assert_array_equal(cpp['choices'],portable['choices'])
        for key in ('ideal_paths','digital','target'):np.testing.assert_allclose(cpp[key],portable[key],atol=2e-14)
        self.assertTrue(np.cos(np.sqrt(2*case['physics']['gamma']*model.store.steps(case)[-1]))<0)
        for i in range(8):
            qc=circuits.body(case,cpp['choices'][i]);p=probabilities(qc,[0,1])
            np.testing.assert_allclose([p[1]+p[3],p[2]+p[3]],cpp['ideal_paths'][i],atol=3e-14)

    def test_native_folding_twirling_and_controls_preserve_z_probabilities(self):
        cfg=config();b=backend()
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            folder=self.prepare(tmp,cfg);source,manifest,data=model.load_run(folder);batch=manifest['batches'][0]
            pubs,rows=circuits.compile_batch(folder/'native',source,data,batch,b.target,{'target_sha256':'test'})
            refs={index:probabilities(circuits.body(source['case'],data['choices'][index]),[0,1]) for index in batch['indices']}
            for qc,row in zip(pubs,rows):
                physical=probabilities(qc,row['physical_sites'])
                decoded=physical[np.arange(4)^row['mask']]
                expected=refs[row['trajectory']] if row['kind']=='trajectory' else {
                    'all_zero':[1,0,0,0],'all_one':[0,0,0,1],'initial_mixture':[.25]*4}[row['control']]
                np.testing.assert_allclose(decoded,expected,atol=2e-13)
                if row['kind']=='trajectory':self.assertEqual(qc.count_ops().get('reset'),2)
            cached,again=circuits.compile_batch(folder/'native',source,data,batch,b.target,{'target_sha256':'test'})
            self.assertEqual(pubs,cached);self.assertEqual(rows,again)

    def test_batch_runtime_and_population_only_report_accept_one_shot(self):
        cfg=config();b=backend();cfg['hardware']['backend']=b.name
        remote=Mock();remote.session_id='population-only-group';calls=[]
        def factory(**kwargs):
            i=len(calls);calls.append(kwargs);rows=model.records(cfg,model.batches(cfg)[i]);job=Mock()
            job.job_id.return_value=f'population-{i}'
            def result():
                remote.close.assert_called_once();return runtime_result(rows)
            job.result.side_effect=result;sampler=Mock();sampler.run.return_value=job;return sampler
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            folder=self.prepare(tmp,cfg)
            report=run.execute(folder,backend=b,sampler_factory=factory,batch_factory=Mock(return_value=remote),jobs_per_batch=2)
            self.assertEqual(report['workload']['bases'],['z'])
            self.assertEqual(set(report['profiles']),set(analysis.METHODS)|{m+'_spam_corrected' for m in analysis.METHODS})
            for p in report['profiles'].values():
                np.testing.assert_allclose(p['populations'],.5,atol=2e-14)
                self.assertEqual(np.shape(p['bootstrap_ci95']),(2,2))
                self.assertNotIn('currents_over_J',p)
            self.assertEqual([x['mode'] for x in calls],[remote,remote])
            self.assertTrue(all(not x['options']['twirling']['enable_measure'] for x in calls))
            saved=json.loads((folder/'manifest.json').read_text());self.assertEqual(saved['status'],'collected')
            forbidden=Mock(side_effect=AssertionError('duplicate Runtime access'))
            again=run.execute(folder,backend=b,sampler_factory=forbidden,batch_factory=forbidden)
            self.assertEqual(report['sha256'],again['sha256']);forbidden.assert_not_called()

    def test_saved_job_resume_and_ambiguous_submission_guard(self):
        cfg=config();b=backend();cfg['hardware']['backend']=b.name
        remote=Mock();remote.session_id='interrupted';jobs=[]
        def factory(**kwargs):
            i=len(jobs);job=Mock();job.job_id.return_value=f'saved-{i}'
            rows=model.records(cfg,model.batches(cfg)[i]);job.result.return_value=runtime_result(rows)
            if i==0:job.result.side_effect=KeyboardInterrupt()
            jobs.append(job);sampler=Mock();sampler.run.return_value=job;return sampler
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()),patch.object(analysis,'analyze',return_value='complete'):
            folder=self.prepare(tmp,cfg)
            with self.assertRaises(KeyboardInterrupt):
                run.execute(folder,backend=b,sampler_factory=factory,batch_factory=Mock(return_value=remote),jobs_per_batch=2)
            jobs[0].result.side_effect=None
            service=Mock();service.job.side_effect=lambda job_id:jobs[int(job_id.split('-')[-1])]
            forbidden=Mock(side_effect=AssertionError('duplicate Runtime access'))
            self.assertEqual(run.execute(folder,backend=b,service=service,sampler_factory=forbidden,batch_factory=forbidden),'complete')
            self.assertEqual(service.job.call_count,2);forbidden.assert_not_called()
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            folder=self.prepare(tmp,cfg);manifest=json.loads((folder/'manifest.json').read_text())
            manifest['batches'][0]['status']='submitting';model.store.atomic_json(folder/'manifest.json',manifest)
            with patch.object(run.original_hardware,'make_service',side_effect=AssertionError('must fail offline')):
                with self.assertRaisesRegex(ValueError,'No automatic resubmission'):run.execute(folder)

    def test_frozen_path_and_membership_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            folder=self.prepare(tmp,config());run.audit_execution_code(model.load_run(folder)[0])
            manifest=json.loads((folder/'manifest.json').read_text());manifest['batches'][0]['indices'][0]=999
            model.store.atomic_json(folder/'manifest.json',manifest)
            with self.assertRaisesRegex(ValueError,'membership'):model.load_run(folder)

    def test_repacking_copies_exact_paths_and_only_changes_job_policy(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            old=self.prepare(tmp,config());source,manifest,data=model.load_run(old)
            originals={name:(old/name).read_bytes() for name in ('source.json','manifest.json','paths.npz')}
            new=Path(tmp)/'repacked';packing.repack(old,new,paths_per_job=4,jobs_per_batch=2)
            changed,plan,again=model.load_run(new);run.audit_execution_code(changed)
            self.assertEqual((new/'paths.npz').read_bytes(),originals['paths.npz'])
            self.assertEqual(changed['paths_sha256'],source['paths_sha256'])
            self.assertEqual(changed['case'],source['case'])
            for key in ('physics','schedule','sampling','mitigation','analysis'):
                self.assertEqual(changed['configuration'][key],source['configuration'][key])
            for key in data:np.testing.assert_array_equal(data[key],again[key])
            self.assertEqual(plan['workload']['jobs'],1)
            self.assertEqual(sorted(i for b in plan['batches'] for i in b['indices']),list(range(4)))
            for index in range(4):
                old_rows=sorted((r for b in manifest['batches'] for r in model.records(source['configuration'],b)
                                 if r.get('trajectory')==index),key=lambda r:(r['arm'],r['factor_index'],r['variant'] or 0))
                new_rows=sorted((r for b in plan['batches'] for r in model.records(changed['configuration'],b)
                                 if r.get('trajectory')==index),key=lambda r:(r['arm'],r['factor_index'],r['variant'] or 0))
                for a,b in zip(old_rows,new_rows):
                    for key in ('kind','trajectory','basis','arm','factor_index','variant','mask','shots'):
                        self.assertEqual(a[key],b[key])
                    self.assertEqual(a['case_id'],b['case_id'])
                    if a['arm']=='twirled':
                        self.assertEqual(circuits.transform_seed(source['configuration'],a),
                                         circuits.transform_seed(changed['configuration'],b))
            for name,value in originals.items():self.assertEqual((old/name).read_bytes(),value)

    def test_repacking_refuses_submitted_or_previously_submitted_runs(self):
        for previously_submitted in (False,True):
            with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
                old=self.prepare(tmp,config());source,manifest,_=model.load_run(old)
                if previously_submitted:manifest['batches'][0]['previous_attempts']=[{'job_id':'old','runtime_status':'ERROR'}]
                else:manifest['batches'][0].update(status='submitted',job_id='already-submitted')
                model.store.atomic_json(old/'manifest.json',manifest)
                new=Path(tmp)/'refused'
                with self.assertRaisesRegex(ValueError,'wholly unsubmitted'):packing.repack(old,new)
                self.assertFalse(new.exists())

    def test_submit_remaining_keeps_existing_jobs_and_submits_four_then_one(self):
        cfg=config();cfg['sampling']['trajectories']=18;b=backend();cfg['hardware']['backend']=b.name
        events=[];remotes=[];jobs={};selected=iter(range(4,9))
        for i in range(2):
            remote=Mock();remote.session_id=f'new-group-{i}'
            remote.close.side_effect=lambda i=i:events.append(f'close-{i}')
            remotes.append(remote)
        def factory(**kwargs):
            index=next(selected);job=Mock();job.job_id.return_value=f'new-job-{index}'
            job.result.side_effect=AssertionError('submission must not wait for results')
            sampler=Mock()
            def submit(*args,**kw):
                events.append(f'submit-{index}');return job
            sampler.run.side_effect=submit;jobs[index]=job;return sampler
        service=Mock();service.job.side_effect=AssertionError('existing jobs must not be queried')
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            folder=self.prepare(tmp,cfg);source,manifest,_=model.load_run(folder)
            for index in range(4):
                manifest['batches'][index].update(status='submitted',job_id=f'existing-{index}')
            manifest['batches'][1]['collection_error']={'runtime_status':'ERROR','message':'keep failed ID'}
            manifest['batches'][2].update(status='collected',result_file='counts/existing.json')
            originals=json.loads(json.dumps(manifest['batches'][:4]))
            model.store.atomic_json(folder/'manifest.json',manifest)
            frozen={name:(folder/name).read_bytes() for name in ('source.json','paths.npz')}
            with patch.object(run,'collect_jobs',side_effect=AssertionError('must not collect')):
                saved=submit_remaining.submit_remaining(folder,backend=b,service=service,
                    sampler_factory=factory,batch_factory=Mock(side_effect=remotes),jobs_per_batch=4)
            self.assertEqual(saved['batches'][:4],originals)
            self.assertEqual(events,['submit-4','submit-5','submit-6','submit-7','close-0','submit-8','close-1'])
            self.assertEqual([g['job_indices'] for g in saved['runtime_batches']],[[4,5,6,7],[8]])
            self.assertEqual(saved['submission_only_passes'][0]['job_indices'],[4,5,6,7,8])
            self.assertEqual(saved['submission_only_passes'][0]['status'],'submitted')
            for index in range(4,9):
                self.assertEqual(saved['batches'][index]['job_id'],f'new-job-{index}')
                self.assertEqual(saved['batches'][index]['status'],'submitted')
                jobs[index].result.assert_not_called()
            for name,original in frozen.items():self.assertEqual((folder/name).read_bytes(),original)
            run.audit_execution_code(source);service.job.assert_not_called()
            manifest_before=(folder/'manifest.json').read_bytes()
            with patch.object(run.original_hardware,'make_service',side_effect=AssertionError('no new jobs')):
                again=submit_remaining.submit_remaining(folder)
            self.assertEqual(again,saved);self.assertEqual((folder/'manifest.json').read_bytes(),manifest_before)

    def test_submit_remaining_limits_new_jobs_independently_of_queued_jobs(self):
        cfg=config();b=backend();cfg['hardware']['backend']=b.name
        remote=Mock();remote.session_id='limited';job=Mock();job.job_id.return_value='new-one'
        sampler=Mock();sampler.run.return_value=job
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            folder=self.prepare(tmp,cfg);_,manifest,_=model.load_run(folder)
            manifest['batches'][0].update(status='submitted',job_id='already-queued')
            model.store.atomic_json(folder/'manifest.json',manifest)
            saved=submit_remaining.submit_remaining(folder,backend=b,sampler_factory=Mock(return_value=sampler),
                batch_factory=Mock(return_value=remote),max_jobs=1)
            self.assertEqual(saved['batches'][0]['job_id'],'already-queued')
            self.assertEqual(saved['submission_only_passes'][0]['job_indices'],[1])
            self.assertEqual(saved['batches'][1]['job_id'],'new-one')
            job.result.assert_not_called()

    def test_submit_remaining_partial_submission_retains_id_and_guards_ambiguity(self):
        cfg=config();b=backend();cfg['hardware']['backend']=b.name
        remote=Mock();remote.session_id='interrupted-submit';job=Mock();job.job_id.return_value='saved-before-interrupt'
        first=Mock();first.run.return_value=job;second=Mock();second.run.side_effect=KeyboardInterrupt()
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            folder=self.prepare(tmp,cfg)
            with self.assertRaises(KeyboardInterrupt):
                submit_remaining.submit_remaining(folder,backend=b,sampler_factory=Mock(side_effect=[first,second]),
                    batch_factory=Mock(return_value=remote))
            _,saved,_=model.load_run(folder)
            self.assertEqual(saved['batches'][0]['job_id'],'saved-before-interrupt')
            self.assertEqual(saved['batches'][1]['status'],'submitting')
            self.assertEqual(saved['submission_only_passes'][0]['status'],'interrupted')
            remote.close.assert_called_once();job.result.assert_not_called()
            with patch.object(run.original_hardware,'make_service',side_effect=AssertionError('must fail offline')):
                with self.assertRaisesRegex(ValueError,'No automatic resubmission'):
                    submit_remaining.submit_remaining(folder)

    def test_submit_remaining_uses_original_runner_lock_and_integrity_check(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            folder=self.prepare(tmp,config());original=(folder/'manifest.json').read_bytes()
            with run.execution_lock(folder/'execution.lock'):
                with self.assertRaises(OSError):submit_remaining.submit_remaining(folder)
            with patch.object(run,'audit_execution_code',side_effect=ValueError('frozen code changed')):
                with patch.object(run.original_hardware,'make_service',side_effect=AssertionError('must fail offline')):
                    with self.assertRaisesRegex(ValueError,'frozen code changed'):
                        submit_remaining.submit_remaining(folder)
            self.assertEqual((folder/'manifest.json').read_bytes(),original)

    def test_submit_remaining_results_collected_by_original_runner(self):
        cfg=config();b=backend();cfg['hardware']['backend']=b.name
        remote=Mock();remote.session_id='submit-then-collect';jobs={}
        def factory(**kwargs):
            index=len(jobs);job=Mock();job.job_id.return_value=f'waiting-{index}'
            job.result.return_value=runtime_result(model.records(cfg,model.batches(cfg)[index]))
            jobs[f'waiting-{index}']=job;sampler=Mock();sampler.run.return_value=job;return sampler
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            folder=self.prepare(tmp,cfg)
            submit_remaining.submit_remaining(folder,backend=b,sampler_factory=factory,
                batch_factory=Mock(return_value=remote))
            for job in jobs.values():job.result.assert_not_called()
            service=Mock();service.job.side_effect=jobs.__getitem__
            forbidden=Mock(side_effect=AssertionError('collection must not submit'))
            saved=run.execute(folder,service=service,collect_only=True,sampler_factory=forbidden,batch_factory=forbidden)
            self.assertEqual(saved['status'],'collected');self.assertEqual(service.job.call_count,2)
            self.assertTrue(all(b['status']=='collected' for b in saved['batches']))
            self.assertTrue(all((folder/b['result_file']).exists() for b in saved['batches']))
            for job in jobs.values():job.result.assert_called_once()
            forbidden.assert_not_called()

    def duplicate_parent(self,tmp):
        cfg=config();cfg['sampling']['trajectories']=6;b=backend();cfg['hardware']['backend']=b.name
        folder=self.prepare(tmp,cfg);source,manifest,data=model.load_run(folder)
        metadata=model.store.capture_snapshot(b,folder/'live_target')
        for batch in manifest['batches']:
            _,rows=circuits.compile_batch(folder/'native',source,data,batch,b.target,metadata)
            batch.update(status='submitted',job_id=f"original-{batch['index']}",
                runtime_batch_id='original-runtime-batch',execution_mode='batch',
                records_file=f"native/batch_{batch['index']:05d}.json")
            if batch['index']==0:
                job=Mock();job.result.return_value=runtime_result(rows)
                run.collect_job(folder,source,manifest,batch,job)
        manifest['runtime_batches']=[dict(runtime_batch_id='original-runtime-batch',
            job_indices=[0,1,2],status='closed')]
        manifest['submission_only_passes']=[{'parent_history':'preserve'}]
        model.store.atomic_json(folder/'manifest.json',manifest)
        with run.execution_lock(folder/'execution.lock'):pass
        return folder,cfg,b

    def test_duplicate_run_preserves_parent_inputs_results_and_pending_ids(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            parent,cfg,_=self.duplicate_parent(tmp)
            before={p.relative_to(parent):p.read_bytes() for p in parent.rglob('*') if p.is_file()}
            output=Path(tmp)/'duplicates'
            with patch.object(run.original_hardware,'make_service',side_effect=AssertionError('offline only')):
                duplicate_pending.prepare_duplicates(parent,output)
            source,manifest,_=model.load_run(output);run.audit_execution_code(source)
            for name in ('source.json','paths.npz'):
                self.assertEqual((parent/name).read_bytes(),(output/name).read_bytes())
            self.assertEqual(manifest['batches'][0]['status'],'collected')
            self.assertEqual(manifest['batches'][0]['job_id'],'original-0')
            self.assertEqual(manifest['runtime_batches'],[])
            self.assertEqual(manifest['submission_only_passes'],[])
            self.assertEqual(manifest['duplicate_run']['inherited_collected_jobs'],[0])
            self.assertEqual(manifest['duplicate_run']['additional_jobs'],2)
            self.assertEqual(manifest['duplicate_run']['additional_circuits'],82)
            self.assertEqual(manifest['duplicate_run']['additional_shots'],256)
            self.assertEqual((output/'parent_manifest.json').read_bytes(),before[Path('manifest.json')])
            for index in (1,2):
                row=manifest['batches'][index]
                self.assertEqual(row['status'],'not_submitted');self.assertIsNone(row['job_id'])
                self.assertEqual(row['duplicate_of']['job_id'],f'original-{index}')
                self.assertNotIn('runtime_batch_id',row)
                cache=Path('native')/f'batch_{index:05d}.qpy.gz'
                self.assertEqual((parent/cache).read_bytes(),(output/cache).read_bytes())
            self.assertEqual({p.relative_to(parent):p.read_bytes() for p in parent.rglob('*') if p.is_file()},before)
            # Removing the parent's cache cannot remove the duplicate's cache.
            cache=Path('native/batch_00001.qpy.gz');(parent/cache).unlink()
            self.assertEqual((output/cache).read_bytes(),before[cache])

    def test_duplicate_cached_circuits_submit_collect_and_analyze_without_recompilation(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            parent,cfg,b=self.duplicate_parent(tmp);original=(parent/'manifest.json').read_bytes()
            output=duplicate_pending.prepare_duplicates(parent,Path(tmp)/'duplicates')
            remote=Mock();remote.session_id='duplicate-runtime-batch';jobs={}
            def factory(**kwargs):
                index=1+len(jobs);job=Mock();job.job_id.return_value=f'duplicate-{index}'
                job.result.return_value=runtime_result(model.records(cfg,model.batches(cfg)[index]))
                jobs[f'duplicate-{index}']=job;sampler=Mock();sampler.run.return_value=job;return sampler
            service=Mock();service.job.side_effect=AssertionError('must not touch original jobs')
            with patch.object(circuits,'compile_group',side_effect=AssertionError('must reuse exact cache')):
                saved=submit_remaining.submit_remaining(output,backend=b,service=service,
                    sampler_factory=factory,batch_factory=Mock(return_value=remote),jobs_per_batch=4)
            self.assertEqual(saved['runtime_batches'][0]['job_indices'],[1,2])
            service.job.assert_not_called()
            for job in jobs.values():job.result.assert_not_called();job.cancel.assert_not_called()
            self.assertEqual((parent/'manifest.json').read_bytes(),original)
            service.job.side_effect=jobs.__getitem__
            collected=run.execute(output,service=service,collect_only=True)
            self.assertEqual(collected['status'],'collected')
            report=analysis.analyze(output)
            self.assertEqual(report['workload']['paths'],6)
            self.assertEqual(len(report['batch_receipts']),3)
            self.assertEqual(collected['batches'][0]['job_id'],'original-0')
            self.assertEqual(collected['batches'][1]['job_id'],'duplicate-1')
            self.assertEqual((parent/'manifest.json').read_bytes(),original)
            self.assertTrue((parent/'native/batch_00001.qpy.gz').exists())

    def test_duplicate_preparation_supports_copy_fallback_and_windows_record_paths(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            parent,_,_=self.duplicate_parent(tmp);_,manifest,_=model.load_run(parent)
            for row in manifest['batches']:
                row['records_file']=row['records_file'].replace('/','\\')
                if row.get('result_file'):row['result_file']=row['result_file'].replace('/','\\')
            model.store.atomic_json(parent/'manifest.json',manifest)
            with patch.object(duplicate_pending.os,'link',side_effect=OSError('hard links unavailable')):
                output=duplicate_pending.prepare_duplicates(parent,Path(tmp)/'duplicates')
            _,saved,_=model.load_run(output)
            self.assertEqual(saved['batches'][0]['result_file'],'counts/batch_00000.json')
            self.assertEqual(saved['batches'][1]['records_file'],'native/batch_00001.json')
            self.assertEqual((parent/'paths.npz').read_bytes(),(output/'paths.npz').read_bytes())

    def test_duplicate_preparation_rejects_missing_or_corrupt_cache_before_output(self):
        for corrupt in (False,True):
            with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
                parent,_,_=self.duplicate_parent(tmp);cache=parent/'native/batch_00001.qpy.gz'
                if corrupt:cache.write_bytes(cache.read_bytes()+b'corruption')
                else:cache.unlink()
                output=Path(tmp)/'duplicates'
                with self.assertRaisesRegex(ValueError,'provenance changed|Missing compiled cache'):
                    duplicate_pending.prepare_duplicates(parent,output)
                self.assertFalse(output.exists())

    def test_duplicate_preparation_refuses_existing_nested_or_ambiguous_runs(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            parent,_,_=self.duplicate_parent(tmp)
            with self.assertRaisesRegex(ValueError,'separate'):
                duplicate_pending.prepare_duplicates(parent,parent/'nested')
            existing=Path(tmp)/'existing';existing.mkdir()
            with self.assertRaisesRegex(ValueError,'already exists'):
                duplicate_pending.prepare_duplicates(parent,existing)
            _,manifest,_=model.load_run(parent)
            manifest['batches'][1].update(status='submitting',job_id=None)
            model.store.atomic_json(parent/'manifest.json',manifest)
            with self.assertRaisesRegex(ValueError,'reconcile unsubmitted or ambiguous'):
                duplicate_pending.prepare_duplicates(parent,Path(tmp)/'duplicates')

    def test_duplicate_preparation_cleans_failed_output_and_uses_original_lock(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            parent,_,_=self.duplicate_parent(tmp);output=Path(tmp)/'duplicates'
            original=(parent/'manifest.json').read_bytes()
            with run.execution_lock(parent/'execution.lock'):
                with self.assertRaises(OSError):duplicate_pending.prepare_duplicates(parent,output)
            result=parent/'counts/batch_00000.json';payload=json.loads(result.read_text())
            payload['job_id']='wrong-collected-id'
            payload=model.store.sealed({k:v for k,v in payload.items() if k!='sha256'})
            model.store.atomic_json(result,payload)
            with self.assertRaisesRegex(ValueError,'provenance changed'):
                duplicate_pending.prepare_duplicates(parent,output)
            self.assertFalse(output.exists());self.assertEqual((parent/'manifest.json').read_bytes(),original)

    def test_duplicate_one_exact_job_preserves_other_submitted_jobs_and_reuses_only_selected_cache(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            parent,_,b=self.duplicate_parent(tmp);original=(parent/'manifest.json').read_bytes()
            # An unselected job's QPY is not needed to submit the selected job.
            (parent/'native/batch_00001.qpy.gz').unlink()
            output=duplicate_pending.prepare_duplicates(parent,Path(tmp)/'one-job',job_indices=[2])
            _,manifest,_=model.load_run(output)
            self.assertEqual(manifest['duplicate_run']['additional_jobs'],1)
            self.assertEqual(manifest['duplicate_run']['additional_circuits'],41)
            self.assertEqual(manifest['duplicate_run']['additional_shots'],128)
            self.assertEqual(manifest['duplicate_run']['retained_submitted_jobs'],[{'index':1,'job_id':'original-1'}])
            self.assertEqual(manifest['batches'][1]['status'],'submitted')
            self.assertEqual(manifest['batches'][1]['job_id'],'original-1')
            self.assertEqual(manifest['batches'][2]['status'],'not_submitted')
            remote=Mock();remote.session_id='one-job-group';job=Mock();job.job_id.return_value='new-last-job'
            sampler=Mock();sampler.run.return_value=job;factory=Mock(return_value=sampler)
            with patch.object(circuits,'compile_group',side_effect=AssertionError('must reuse cache')):
                saved=submit_remaining.submit_remaining(output,backend=b,sampler_factory=factory,
                    batch_factory=Mock(return_value=remote),jobs_per_batch=1,max_jobs=1)
            factory.assert_called_once();sampler.run.assert_called_once();job.result.assert_not_called()
            self.assertEqual(saved['runtime_batches'][0]['job_indices'],[2])
            self.assertEqual(saved['batches'][1]['job_id'],'original-1')
            self.assertEqual(saved['batches'][2]['job_id'],'new-last-job')
            self.assertEqual((parent/'manifest.json').read_bytes(),original)

    def test_duplicate_exact_job_rejects_collected_or_missing_indices(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            parent,_,_=self.duplicate_parent(tmp)
            for selected in ([0],[99]):
                output=Path(tmp)/f'refused-{selected[0]}'
                with self.assertRaisesRegex(ValueError,'missing or already collected'):
                    duplicate_pending.prepare_duplicates(parent,output,job_indices=selected)
                self.assertFalse(output.exists())


if __name__=='__main__':unittest.main()
