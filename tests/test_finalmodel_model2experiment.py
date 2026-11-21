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
from FinalModel.Model2Experiment import model,circuits,analysis,run,packing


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


if __name__=='__main__':unittest.main()
