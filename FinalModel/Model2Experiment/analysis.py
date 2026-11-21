"""Population means with paired path and job-local calibration bootstrap.

One-shot twirl variants are valid observations. Resampling the complete noisy
path means includes their shot fluctuations without estimating a variance
from one shot or resampling evolution shots a second time.
"""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
from FinalModel.Model2Experiment import model
from Model3.Experiment5 import mitigation as original

METHODS=('raw','twirled','zne')
CONTROLS=('all_zero','all_one','initial_mixture')


def decode(counts,n,mask=0):
    if (not counts or any(type(c) is not int or c<0 for c in counts.values())
            or sum(counts.values())<1):raise ValueError('invalid outcome counts')
    if not 0<=mask<2**n:raise ValueError('invalid measurement mask')
    if any(len(k)!=n or set(k)-{'0','1'} for k in counts):raise ValueError('incorrect outcome-register bit width')
    return {format(int(k,2)^mask,f'0{n}b'):c for k,c in counts.items()}


def population(counts,n):
    counts=decode(counts,n)
    return sum(c*np.array([int(k,2)>>j&1 for j in range(n)]) for k,c in counts.items())/sum(counts.values())


def batch_features(cfg,records,observations,indices):
    n=cfg['physics']['N'];K=cfg['mitigation']['randomizations'];groups={};seen=set();factors={}
    controls={a:{c:[] for c in CONTROLS} for a in ('raw','twirled')}
    if len(records)!=len(observations):raise ValueError('incomplete batch results')
    for row,obs in zip(records,observations):
        if row['basis']!='z':raise ValueError('population experiment requires Z only')
        counts=decode(obs['outcome_counts'],n,row['mask'])
        if sum(counts.values())!=row['shots']:raise ValueError('unexpected shot count')
        key=(row['kind'],row.get('trajectory',row.get('control')),row['arm'],row.get('factor_index'),row['variant'])
        if key in seen:raise ValueError('duplicate matched record')
        seen.add(key)
        if row['kind']=='control':
            controls[row['arm']][row['control']].append(counts)
        else:
            arm=0 if row['arm']=='raw' else 1+row['factor_index']
            groups.setdefault((row['trajectory'],arm),[]).append(counts)
            if row['arm']=='twirled':
                old=factors.setdefault((row['trajectory'],row['factor_index']),row['actual_factor'])
                if abs(old-row['actual_factor'])>1e-12:raise ValueError('noise factors differ across variants')
    values=np.empty((len(indices),4,n));result=np.empty((len(indices),3,n))
    for i,index in enumerate(indices):
        for arm in range(4):
            samples=groups.get((index,arm),[])
            if len(samples)!=(1 if arm==0 else K):raise ValueError('missing matched variants')
            values[i,arm]=np.mean([population(c,n) for c in samples],axis=0)
        w=original.zne_weights([factors[index,k] for k in range(3)])
        result[i,0]=values[i,0];result[i,1]=values[i,1];result[i,2]=w@values[i,1:]
    if len(groups)!=4*len(indices):raise ValueError('unexpected trajectory')
    for arm,ctrl in controls.items():
        for counts in ctrl.values():
            if len(counts)!=(1 if arm=='raw' else K):raise ValueError('missing preparation controls')
    return result,values,controls


def analyze(folder):
    folder=Path(folder);source,manifest,data=model.load_run(folder);cfg=source['configuration'];n=source['case']['N']
    if any(b['status']!='collected' for b in manifest['batches']):raise ValueError('all jobs must be collected before final analysis')
    B=cfg['analysis']['bootstrap'];rng=np.random.default_rng(cfg['analysis']['seed']);R=cfg['sampling']['trajectories']
    names=METHODS+tuple(m+'_spam_corrected' for m in METHODS)
    points={m:np.zeros(n) for m in names};samples={m:np.zeros((B,n)) for m in names}
    ideal_boot=np.zeros((B,n));scales=np.zeros((3,n));diagnostics=[];receipts=[];valid={m:True for m in METHODS}
    minimum=cfg['analysis']['minimum_calibration_contrast']
    for batch in manifest['batches']:
        record=model.store.read_sealed(folder/Path(batch['result_file'].replace('\\','/')))
        compiled=model.store.read_sealed(folder/Path(batch['records_file'].replace('\\','/')))
        if (record['source_sha256']!=source['sha256'] or record['sha256']!=batch['result_sha256']
                or compiled['source_sha256']!=source['sha256'] or compiled['sha256']!=record['compiled_sha256']
                or compiled['plan_sha256']!=model.store.digest(model.records(cfg,batch))):raise ValueError('batch provenance changed')
        idx=batch['indices'];weight=len(idx)/R
        f,raw,controls=batch_features(cfg,compiled['circuits'],record['observations'],idx)
        W=rng.multinomial(len(idx),np.full(len(idx),1/len(idx)),size=B)/len(idx)
        boot=(W@f.reshape(len(idx),-1)).reshape(B,3,n);mean=f.mean(axis=0)
        ideal_boot+=weight*(W@data['ideal_paths'][idx])
        diag={'job_index':batch['index'],'job_id':batch['job_id'],'calibration':{},'heldout_mixture':{}}
        cal={};draws={}
        for arm in ('raw','twirled'):
            cal[arm]={};draws[arm]={}
            for name in CONTROLS:
                cal[arm][name]=original.group_moments(controls[arm][name],n)[0]
                draws[arm][name]=original.draw_control(controls[arm][name],n,B,rng)
            diag['calibration'][arm]={k:cal[arm][k].tolist() for k in ('all_zero','all_one')}
            diag['heldout_mixture'][arm]={'populations':cal[arm]['initial_mixture'].tolist(),'expected_population':.5}
            try:
                corrected=original.corrected_population(cal[arm]['initial_mixture'],cal[arm]['all_zero'],cal[arm]['all_one'],minimum)
                diag['heldout_mixture'][arm]['spam_corrected_populations']=corrected.tolist()
            except ValueError as exc:diag['heldout_mixture'][arm]['correction_unavailable']=str(exc)
        for k,name in enumerate(METHODS):
            points[name]+=weight*mean[k];samples[name]+=weight*boot[:,k]
            arm='raw' if name=='raw' else 'twirled'
            try:
                corrected=original.corrected_population(mean[k],cal[arm]['all_zero'],cal[arm]['all_one'],minimum)
                corrected_boot=original.corrected_population(boot[:,k],draws[arm]['all_zero'],draws[arm]['all_one'],minimum)
                points[name+'_spam_corrected']+=weight*corrected
                samples[name+'_spam_corrected']+=weight*corrected_boot
            except ValueError as exc:
                valid[name]=False;diag.setdefault('correction_unavailable',{})[name]=str(exc)
        scales+=weight*raw[:,1:].mean(axis=0)
        diagnostics.append(diag);receipts.append({'file':batch['result_file'],'sha256':record['sha256']})
    for name,ok in valid.items():
        if not ok:del points[name+'_spam_corrected'];del samples[name+'_spam_corrected']
    ideal=data['ideal_paths'].mean(axis=0);target=data['target'];digital=data['digital'];profiles={}
    for name,value in points.items():
        error=float(abs(value-target).max());residual=float(abs(value-digital).max())
        twice_se=2*np.std(samples[name],axis=0,ddof=1)
        profiles[name]={'populations':value.tolist(),'bootstrap_ci95':np.quantile(samples[name],[.025,.975],axis=0).tolist(),
            'twice_bootstrap_se':twice_se.tolist(),'maximum_twice_bootstrap_se':float(twice_se.max()),
            'same_path_ideal_MAE':float(abs(value-ideal).mean()),'same_path_ideal_maximum':float(abs(value-ideal).max()),
            'digital_mean_maximum':residual,'population_stationary_maximum':error,
            'observed_target_check':error<=cfg['analysis']['target_tolerance'],
            'observed_digital_residual_check':residual<=cfg['analysis']['statistical_tolerance'],
            'descriptive_two_se_check':bool(twice_se.max()<=cfg['analysis']['statistical_tolerance'])}
    contrasts=[]
    for method,reference in (('twirled','raw'),('zne','twirled'),('zne','raw'),('zne_spam_corrected','zne')):
        if method not in samples:continue
        delta=np.mean(abs(samples[method]-ideal_boot),axis=1)-np.mean(abs(samples[reference]-ideal_boot),axis=1)
        contrasts.append(dict(method=method,reference=reference,metric='same_path_ideal_MAE',
            difference=profiles[method]['same_path_ideal_MAE']-profiles[reference]['same_path_ideal_MAE'],
            bootstrap_ci95=np.quantile(delta,[.025,.975]).tolist()))
    report=model.store.sealed(dict(protocol=model.PROTOCOL,source_sha256=source['sha256'],configuration=cfg,
        workload=manifest['workload'],profiles=profiles,paired_contrasts=contrasts,job_diagnostics=diagnostics,
        exact_digital_mean=digital.tolist(),same_path_ideal=ideal.tolist(),stationary_target=target.tolist(),
        scale_profiles=scales.tolist(),default_zne_weights=original.zne_weights([1,1.25,1.5]).tolist(),batch_receipts=receipts,
        bootstrap={'replicates':B,'seed':cfg['analysis']['seed'],
            'scope':'Paired path bootstrap stratified by observed job; joint control-count resampling shared across noise factors. Each path includes its actual one-shot twirl variants. No second resampling of evolution shots. Pointwise descriptive intervals, not simultaneous; drift and calibration-model bias excluded.'},
        interpretation='Hardware-minus-digital residual includes hardware bias and is not a pure sampling-error estimate. The ideal Aer tolerance does not certify mitigated hardware accuracy. Local affine SPAM correction uses only zero/one controls; half mixture is held out. No clipping, target fitting or favorable-job selection.'))
    output=folder/'analysis';output.mkdir(exist_ok=True);model.store.atomic_json(output/'analysis.json',report)
    write_report(output,report)
    return report


def write_report(output,report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n=report['configuration']['physics']['N'];x=np.arange(1,n+1)
    fig,ax=plt.subplots(figsize=(7,4))
    ax.plot(x,report['same_path_ideal'],':',color='.3',label='Same-path ideal')
    ax.plot(x,report['stationary_target'],'-',color='black',label='Stationary target')
    rows=[]
    for name,p in report['profiles'].items():
        if name in ('raw','twirled','zne','zne_spam_corrected'):
            ax.plot(x,p['populations'],'o-',ms=3,label=name)
            ax.fill_between(x,*p['bootstrap_ci95'],alpha=.1)
        for j in range(n):rows.append({'method':name,'site':j+1,'population':p['populations'][j],
            'ci95_lower':p['bootstrap_ci95'][0][j],'ci95_upper':p['bootstrap_ci95'][1][j],
            'twice_bootstrap_se':p['twice_bootstrap_se'][j],'same_path_ideal':report['same_path_ideal'][j],
            'digital_mean':report['exact_digital_mean'][j],'stationary_target':report['stationary_target'][j]})
    # Corrected values and extrapolations may be outside [0,1]; do not hide them.
    ax.set(xlabel='Site',ylabel='Population');ax.legend(fontsize=8);fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(output/f'populations.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)
    with (output/'populations.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# Model 2 hardware populations','',
        '| Method | Same-path ideal MAE | Maximum target error | Maximum digital residual | Maximum 2 SE |',
        '|---|---:|---:|---:|---:|']
    for name,p in report['profiles'].items():lines.append(f"| {name} | {p['same_path_ideal_MAE']:.6g} | {p['population_stationary_maximum']:.6g} | {p['digital_mean_maximum']:.6g} | {p['maximum_twice_bootstrap_se']:.6g} |")
    lines+=['','![Populations](populations.png)','',report['bootstrap']['scope'],'',report['interpretation']]
    (output/'Results.md').write_text('\n'.join(lines)+'\n')
