"""Finite missing-only recovery of Boltz batch affinity failures."""
import argparse
from collections import Counter,defaultdict
from contextlib import ExitStack
from datetime import datetime,timezone
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from raw_outputs import read,sha,pdbs,affinity,verify_pre_affinity,snapshot,stage_affinity

HERE=Path(__file__).resolve().parent
HOME=Path.home()
RUN=HOME/'screen_boltz_affinity_tail_20261214'
WORK=Path('/n/scratch/users/s/sac2948/screen_boltz_affinity_tail_20261214')
SOURCE=HOME/'screen_boltz_name_repair_tool'
_source=None


def now():return datetime.now(timezone.utc).isoformat()
def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');temp.replace(path)
def lock(path,stack):
    path.parent.mkdir(parents=True,exist_ok=True)
    handle=stack.enter_context(path.open('a'));fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
def verify():
    for name,digest in read(HERE/'manifest.json')['files'].items():
        path=HERE/name
        if path.is_symlink() or HERE not in path.resolve().parents or sha(path)!=digest:
            raise ValueError('Recovery package changed: '+name)
    if sha(SOURCE/'manifest.json')!=read(HERE/'reference.json')['source_tool_manifest_sha256']:
        raise ValueError('Original Boltz tool changed')
def source():
    global _source
    verify()
    if _source is None:
        sys.path.insert(0,str(SOURCE));_source=importlib.import_module('boltz_stage')
    _source.verify_tool();return _source
def live():
    reply=subprocess.run(['squeue','-h','-u','sac2948','-o','%i|%j|%T'],text=True,capture_output=True,timeout=45)
    if reply.returncode:raise RuntimeError('Cannot establish source job state: '+reply.stderr)
    return [line.split('|') for line in reply.stdout.splitlines() if line.strip()]
def original_jobs(s):
    return {str(read(p)['job_id']) for p in s.RUN.glob('*_submission.json')}
def assert_quiescent(s):
    ids=original_jobs(s)
    if any(row[0].strip().split('_')[0] in ids for row in live()):
        raise ValueError('Original Boltz jobs are still live; recovery waits for their completion')
def submit(label,action,dependency=None,slots=None):
    with ExitStack() as stack:
        lock(RUN/'submission.lock',stack)
        receipt=RUN/(label+'_submission.json');intent=RUN/(label+'_submission_intent.json')
        if receipt.exists():return read(receipt)['job_id']
        if intent.exists():raise ValueError('Ambiguous prior submission; inspect '+str(intent))
        gpu=slots is not None
        args=['sbatch','--parsable','--ntasks=1','--job-name=boltz_tail_'+label,
              '--comment=boltz-affinity-tail:'+sha(HERE/'manifest.json')[:16]+':'+label,
              '--partition='+('gpu' if gpu else 'short'),'--cpus-per-task='+('4' if gpu else '1'),
              '--mem='+('32G' if gpu else '8G'),'--time='+('03:00:00' if gpu else '02:00:00'),
              '--output='+str(RUN/'logs'/(label+'_%A_%a.log')),
              '--error='+str(RUN/'logs'/(label+'_%A_%a.log'))]
        if dependency:args.append('--dependency=afterany:'+dependency)
        if gpu:
            if not slots or len(slots)>900:raise ValueError('Unexpected recovery array size')
            args+=['--gres=gpu:1,vram:32G','--exclude=compute-g-17-168',
                   '--array='+','.join(map(str,slots))+'%2']
        args += [str(HERE/'worker.sh'),action]
        write(intent,{'utc':now(),'command':args})
        result=subprocess.run(args,text=True,capture_output=True,timeout=60)
        if result.returncode:raise RuntimeError('Submission rejected; inspect intent: '+result.stderr)
        jid=result.stdout.strip().split(';')[0]
        if not jid.isdigit():raise ValueError('Unexpected sbatch response; inspect intent')
        write(receipt,{'job_id':jid,'utc':now(),'command':args});print(label+': '+jid,flush=True);return jid


def launch():
    s=source();(RUN/'logs').mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        lock(RUN/'launch.lock',stack)
        receipt=read(s.RUN/'report_submission.json')
        if receipt['job_id']!='62667568':raise ValueError('Original final report job differs from reviewed inventory')
        active={r[0].strip().split('_')[0] for r in live()}
        dependency=receipt['job_id'] if receipt['job_id'] in active else None
        if dependency is None:assert_quiescent(s)
        job=submit('audit','audit',dependency)
        print(json.dumps({'audit':job,'waits_for_original_report':dependency,
              'scope':'Adopt complete saved outputs; finish missing affinities on copied complexes; rerun only genuinely incomplete single inputs.',
              'maximum_recovery_GPUs':2,'original_jobs_edited_or_cancelled':False,
              'new_molecule_exclusions':0,'final_AMBER_submitted':False},indent=2),flush=True)


def validate_attempt(s,record,attempt):
    import yaml
    if not attempt.resolve().is_relative_to((s.WORK/'attempts').resolve()):
        raise ValueError('Attempt is outside original run')
    args=read(attempt/'command.json')
    for flag,value in [('--model','boltz2'),('--diffusion_samples','3'),('--max_parallel_samples','1'),
                       ('--output_format','pdb'),('--seed','20261109'),('--cache',str(s.INPUT_CACHE))]:
        if flag not in args or args[args.index(flag)+1]!=value:raise ValueError('Original inference flags differ')
    path=attempt/'inputs'/(record['task_id']+'.yaml')
    expected=s.yaml_input(record,None if '--use_msa_server' in args else s.RUN/'msa'/('native_'+record['protein']+'.csv'))
    if yaml.safe_load(path.read_text())!=expected:raise ValueError('Original inference YAML differs from frozen molecule input')
    return {'command_sha256':sha(attempt/'command.json'),'input_yaml_sha256':sha(path)}


def try_adopt(s,record,output,origin):
    structures,confidence=pdbs(record,output/'predictions'/record['task_id'],s.collect.__globals__['check_pdb'])
    value=affinity(record,output/'predictions'/record['task_id'])
    return s.collect(record,structures,confidence,value,s.RUN/'results'/record['task_id'],origin)


def audit():
    s=source();p=s.load_plan();assert_quiescent(s)
    with ExitStack() as stack:
        lock(RUN/'audit.lock',stack)
        if (RUN/'plan.json').exists():
            load_plan();activate_audited();return
        missing=[];retained=[]
        for i,r in enumerate(p['records'],1):
            folder=s.RUN/'results'/r['task_id']
            if s.completed(folder,r):
                retained.append({'task_id':r['task_id'],'marker_sha256':sha(folder/'completed.json')})
            else:missing.append(r)
            if i==1 or i%500==0 or i==len(p['records']):print('Checked saved results:',i,'/',len(p['records']),flush=True)
        index=defaultdict(list);wanted={r['task_id'] for r in missing}
        for attempt in (s.WORK/'attempts').iterdir():
            if not attempt.is_dir():continue
            for path in (attempt/'inputs').glob('*.yaml'):
                if path.stem in wanted:index[path.stem].append(attempt)
        cases=[];adopted=[];raw_review=[]
        for record in missing:
            task=record['task_id'];choices=[]
            for attempt in sorted(index[task],key=lambda x:x.name,reverse=True):
                output=attempt/'boltz_results_inputs'
                try:
                    proof=validate_attempt(s,record,attempt)
                    try:
                        with ExitStack() as held:
                            lock(s.RUN/'locks'/(task+'.lock'),held)
                            if not s.completed(s.RUN/'results'/task,record):
                                try_adopt(s,record,output,{'kind':'recovery_adopted_complete_raw_outputs',
                                          'source_attempt':str(attempt),**proof})
                        adopted.append(task);choices=[];break
                    except (OSError,ValueError,KeyError) as complete_error:
                        # All three structures, confidences and the exact model-0
                        # intermediate must be valid before affinity-only reuse.
                        structures,_=pdbs(record,output/'predictions'/task,s.collect.__globals__['check_pdb'])
                        if not record['chemistry']['affinity_requested']:raise complete_error
                        geometry=verify_pre_affinity(output/'predictions'/task/('pre_affinity_'+task+'.npz'),structures[0])
                        hashes=snapshot(output,task)
                        choices.append({'record':record,'mode':'affinity_only','raw_output':str(output),
                                        'raw_sha256':hashes,'geometry_proof':geometry,
                                        'original_attempt_proof':proof})
                except (OSError,ValueError,KeyError) as exc:
                    raw_review.append({'task_id':task,'attempt':str(attempt),'reason':str(exc)})
            if task in adopted:continue
            cases.append(choices[0] if choices else {'record':record,'mode':'single_input_cofold',
                         'reason':'No fully validated saved complex+affinity intermediate available; original raw files retained.'})
        if len(cases)>900:raise ValueError('Unexpectedly large tail; inspect audit before GPU submission')
        plan={'created_utc':now(),'source_plan_sha256':sha(s.RUN/'plan.json'),
              'source_tool_manifest_sha256':sha(SOURCE/'manifest.json'),
              'tool_manifest_sha256':sha(HERE/'manifest.json'),'cases':cases,'retained':retained,
              'adopted_complete_raw_tasks':adopted,'raw_review':raw_review,
              'canary_index':next((i for i,c in enumerate(cases) if c['mode']=='affinity_only'),0) if cases else None,
              'case_count':len(cases),'maximum_GPUs':2,'final_AMBER_submitted':False}
        write(RUN/'plan.json',plan);write(RUN/'plan_sha256.json',{'sha256':sha(RUN/'plan.json')})
        write(RUN/'audit_summary.json',{'utc':now(),'saved_results_retained':len(retained),
              'complete_raw_predictions_adopted':len(adopted),'remaining_predictions':len(cases),
              'recovery_modes':dict(Counter(c['mode'] for c in cases)),
              'original_results_removed':False,'original_jobs_modified':False})
        print(json.dumps(read(RUN/'audit_summary.json'),indent=2),flush=True)
        activate_audited()


def load_plan():
    s=source();s.load_plan();p=read(RUN/'plan.json')
    if (sha(RUN/'plan.json')!=read(RUN/'plan_sha256.json')['sha256']
            or p['tool_manifest_sha256']!=sha(HERE/'manifest.json')
            or p['source_plan_sha256']!=sha(s.RUN/'plan.json')):
        raise ValueError('Frozen recovery/source plan changed')
    return s,p


def activate_audited():
    _,p=load_plan()
    if not p['cases']:submit('combined_report','report');return
    canary=submit('canary','work',slots=[p['canary_index']])
    submit('gate','gate',dependency=canary)


def work(slot):
    import yaml
    s,p=load_plan();assert_quiescent(s)
    case=p['cases'][slot];record=case['record'];task=record['task_id']
    with ExitStack() as stack:
        lock(s.RUN/'locks'/(task+'.lock'),stack)
        if s.completed(s.RUN/'results'/task,record):return
        msa=s.RUN/'msa'/('native_'+record['protein']+'.csv')
        if not s.msa_ok(msa,record['sequence']) or sha(msa)!=read(msa.with_suffix('.proof.json'))['sha256']:
            raise ValueError('Frozen native protein alignment changed')
        device=s.gpu_health()
        attempt=WORK/'attempts'/(str(slot)+'_'+os.environ.get('SLURM_JOB_ID','local')+'_'+str(time.time_ns()))
        inputs=attempt/'inputs';inputs.mkdir(parents=True)
        yaml_data=s.yaml_input(record,msa)
        (inputs/(task+'.yaml')).write_text(yaml.safe_dump(yaml_data,sort_keys=False))
        output=stage_affinity(case,attempt) if case['mode']=='affinity_only' else attempt/'boltz_results_inputs'
        args=[str(Path(sys.executable).parent/'boltz'),'predict',str(inputs),
              '--out_dir',str(attempt),'--cache',str(s.INPUT_CACHE),'--accelerator','gpu',
              '--model','boltz2','--diffusion_samples','3','--max_parallel_samples','1',
              '--output_format','pdb','--seed','20261109']
        write(attempt/'command.json',args)
        with (attempt/'boltz.log').open('w') as log:
            result=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT)
        if case['mode']=='affinity_only':
            for name,digest in case['raw_sha256'].items():
                if sha(output/name)!=digest:raise ValueError('Affinity-only recovery modified a saved structure or processed input: '+name)
            text=(attempt/'boltz.log').read_text(errors='replace')
            if 'Running structure prediction for' in text:
                raise ValueError('Affinity-only recovery unexpectedly entered structure prediction')
        result_data=try_adopt(s,record,output,{'kind':'missing_only_recovery','mode':case['mode'],
                    'source_plan_sha256':p['source_plan_sha256'],'recovery_plan_sha256':sha(RUN/'plan.json'),
                    'attempt':str(attempt),'command_sha256':sha(attempt/'command.json'),
                    'input_yaml':yaml_data,'inference_command':args,
                    'GPU':device,'process_returncode':result.returncode,
                    'raw_complex_reused':case['mode']=='affinity_only'})
        write(RUN/'worker_results'/(str(slot)+'.json'),{'task_id':task,'mode':case['mode'],
              'status':result_data['status'],'utc':now(),'process_returncode':result.returncode})


def gate():
    s,p=load_plan();case=p['cases'][p['canary_index']]
    saved=s.completed(s.RUN/'results'/case['record']['task_id'],case['record'])
    if not saved:
        write(RUN/'canary_gate.json',{'status':'BLOCKED_REAL_RECOVERY_OUTPUT_MISSING','utc':now()})
        raise ValueError('Recovery canary has no validated committed output; no tail array submitted')
    write(RUN/'canary_gate.json',{'status':'PASSED_REAL_SINGLE_INPUT_RECOVERY','utc':now(),
                                 'mode':case['mode'],'task_id':case['record']['task_id']})
    slots=[i for i,c in enumerate(p['cases']) if not s.completed(s.RUN/'results'/c['record']['task_id'],c['record'])]
    tail=submit('retry','work',slots=slots) if slots else None
    submit('combined_report','report',dependency=tail)


def report():
    s,p=load_plan();assert_quiescent(s)
    for original in p['retained']:
        if sha(s.RUN/'results'/original['task_id']/'completed.json')!=original['marker_sha256']:
            raise ValueError('A previously completed prediction marker changed')
    if (s.RUN/'summary.json').exists() and not (RUN/'original_summary_before_recovery.json').exists():
        write(RUN/'original_summary_before_recovery.json',read(s.RUN/'summary.json'))
    s.report()
    summary=read(s.RUN/'summary.json')
    write(RUN/'combined_report.json',{'utc':now(),'status':summary['status'],
          'original_completed_predictions_preserved':len(p['retained']),
          'complete_raw_predictions_adopted':len(p['adopted_complete_raw_tasks']),
          'recovery_modes':dict(Counter(c['mode'] for c in p['cases'])),
          'source_report':summary,'AMBER_submitted':False})


def status():
    out={'run':str(RUN),'jobs':{p.stem.removesuffix('_submission'):read(p)['job_id'] for p in RUN.glob('*_submission.json')}}
    for name in ['audit_summary.json','canary_gate.json','combined_report.json']:
        if (RUN/name).exists():out[name]=read(RUN/name)
    print(json.dumps(out,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['launch','audit','work','gate','report','status'])
    args=parser.parse_args()
    if args.action=='work':work(int(os.environ['SLURM_ARRAY_TASK_ID']))
    else:{'launch':launch,'audit':audit,'gate':gate,'report':report,'status':status}[args.action]()
