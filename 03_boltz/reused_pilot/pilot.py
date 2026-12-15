"""Isolated RepA follow-up: exact GNINA poses, Boltz pilot, and small AMBER timing pilot."""
import argparse
import base64
from collections import Counter
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import time
import zlib

import numpy as np
import yaml
from rdkit import Chem

from pose_geometry import align_receptors, inspect_pose, transform_ligand, ligand_rmsd_in_protein_frame
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'vendor'))
from amber_inline import export_pose
import amber_workflow as amber

PARENTS=['RepA_e83_single','RepA_r43_n99_e115_dimer']
AA=dict(zip('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split(),'ARNDCQEGHILKMFPSTWYV'))
def now():return datetime.now(timezone.utc).isoformat()
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def csv_rows(path):
    with Path(path).open() as handle:return list(csv.DictReader(handle))
def csv_write(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def command(*args):
    result=subprocess.run(list(map(str,args)),text=True,capture_output=True)
    if result.returncode:raise RuntimeError(f'{args[0]} failed ({result.returncode}): {result.stderr.strip()} {result.stdout.strip()}')
    return result.stdout.strip()
def canonical(mol):return Chem.MolToSmiles(Chem.RemoveHs(mol),isomericSmiles=True)


def verified_wave(wave):
    p=read(wave/'plan.json');root=Path(p['root'])
    for name,sha in p['code_sha256'].items():
        if digest(wave/name)!=sha:raise ValueError('Early-wave code/input changed: '+name)
    for name,sha in p['input_hashes'].items():
        if digest(name)!=sha:raise ValueError('Original run fingerprint changed: '+name)
    if read(wave/'cache_import_completed.json')['status']!='cache_import_completed':raise ValueError('Early import incomplete')
    if p['targets']!=read(root/'ensemble_targets.json'):raise ValueError('Receptor metadata differs')
    for t in p['targets']:
        if digest(t['md_receptor'])!=t['receptor_sha256']:raise ValueError('MD conformer changed')
        if digest(root/'results'/t['name']/'receptor.pdbqt')!=p['receptors'][t['name']]:raise ValueError('Docking receptor changed')
    return p,root


def unpack_named(archive,names,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    with tarfile.open(archive) as tar:
        for name in names:
            found=[m for m in tar.getmembers() if m.name==name]
            if len(found)!=1 or not found[0].isfile():raise ValueError('Missing/ambiguous preparation member '+name)
            (out/name).write_bytes(tar.extractfile(found[0]).read())


def export_cached_pose(wave,root,wp,target,group,cid,out,hash_cache):
    rp=read(root/'plan.json');runtime=read(root/'runtime.json')
    def hashed(path):
        key=str(path)
        if key not in hash_cache:hash_cache[key]=digest(path)
        return hash_cache[key]
    chunks=range(group*rp['gnina_group'],min((group+1)*rp['gnina_group'],runtime['chunks']))
    expected={'plan':digest(root/'plan.json'),'target':target,'engine':'gnina',
        'wrapper':digest(wave/'frozen_scripts/dock_gnina.py'),
        'receptor':wp['receptors'][target['name']],
        'chunks':{str(i):hashed(root/'chunks'/f'{i:05d}.csv') for i in chunks},
        'prepared':{str(i):hashed(root/'prepared'/f'{i:05d}.tar.gz') for i in chunks}}
    database=wave/'engine_root/checkpoints/gnina'/target['name']/f'{group:05d}'/'molecules.sqlite'
    with sqlite3.connect(database.resolve().as_uri()+'?mode=ro') as db:
        db.execute('BEGIN');identities=db.execute('SELECT value FROM identity').fetchall()
        if len(identities)!=1 or json.loads(identities[0][0])!=expected:raise ValueError('Pose checkpoint identity mismatch')
        item=db.execute('SELECT result,files FROM molecules WHERE id=?',(cid,)).fetchone()
    if item is None:raise ValueError('Missing declared successful pose: '+cid)
    result=json.loads(item[0]);files=json.loads(zlib.decompress(item[1]))
    allowed={cid+s for s in ['_result.json','_log.txt','_docked.pdbqt']}
    if set(files)!=allowed or result['id']!=cid or result['status']!='docked' or not np.isfinite(float(result['affinity'])):
        raise ValueError('Invalid successful cached pose')
    out.mkdir(parents=True,exist_ok=True)
    for name,text in files.items():(out/name).write_bytes(base64.b64decode(text,validate=True))
    if read(out/(cid+'_result.json'))!=result or not (out/(cid+'_docked.pdbqt')).stat().st_size:
        raise ValueError('Cached molecule files disagree with result')
    write(out/'source.json',{'database':str(database),'result_sha256':hashlib.sha256(item[0].encode()).hexdigest(),
        'pose_blob_sha256':hashlib.sha256(item[1]).hexdigest(),'identity':expected})
    return result


def verify(folder):
    p=read(Path(folder)/'plan.json')
    if Path(p['directory']).resolve()!=Path(folder).resolve():raise ValueError('Pilot directory moved')
    for name,sha in p['hashes'].items():
        if digest(Path(folder)/name)!=sha:raise ValueError('Frozen pilot input changed: '+name)
    return p


def export(wave,out,selection,amber_per_pocket=2):
    wave,out,selection=map(lambda p:Path(p).expanduser().resolve(),[wave,out,selection])
    if (out/'plan.json').exists():
        completed=verify(out)
        if completed['selection']!=read(selection):raise ValueError('Completed pilot uses a different selection')
        return completed
    if out.exists() and (not (out/'export_started.json').exists() or read(out/'export_started.json')!={'wave':str(wave),'selection_sha256':digest(selection)}):
        raise ValueError('Unrecognized output directory')
    wp,root=verified_wave(wave);choice=read(selection);rows=choice['selection']
    if choice['count_per_pocket']!=10 or len(rows)!=20 or set(r['parent'] for r in rows)!=set(PARENTS):raise ValueError('Expected the approved 10 molecules per pocket')
    if any(v!=10 for v in Counter(r['parent'] for r in rows).values()):raise ValueError('Wrong pocket counts')
    if len({(r['parent'],r['id']) for r in rows})!=20:raise ValueError('Duplicate pilot entry')
    if any(not re.fullmatch(r'[A-Za-z0-9_-]+',r['id']) for r in rows):raise ValueError('Unsafe compound ID')
    if amber_per_pocket not in (0,2):raise ValueError('Initial AMBER timing pilot allows zero or two molecules per pocket')
    config=yaml.safe_load((root/'code/config.yaml').read_text());sequence=config['proteins']['RepA']['sequence']
    runtime=read(root/'runtime.json');rp=read(root/'plan.json');library=csv_rows(root/'library/compounds.csv')
    if len(library)!=runtime['count'] or digest(root/'library/compounds.csv')!=runtime['library_sha256']:raise ValueError('Library differs')
    positions={r['id']:(i,r['smiles']) for i,r in enumerate(library)}
    out.mkdir(parents=True,exist_ok=True);write(out/'export_started.json',{'wave':str(wave),'selection_sha256':digest(selection)})
    (out/'selection.json').write_bytes(selection.read_bytes())
    for name in ['pilot.py','pose_geometry.py','worker.sh','make_pymol.py']:
        shutil.copyfile(HERE/name,out/name)
    shutil.copytree(HERE/'vendor',out/'vendor',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (out/'logs').mkdir(exist_ok=True);(out/'pymol').mkdir(exist_ok=True)
    model_rows=[];geometry=[];pairs=[];md=[];hash_cache={};pocket_targets={}
    for parent in PARENTS:
        source=wave/'early_results'/next(r['source_csv_name'] for r in rows if r['parent']==parent)
        expected_sha=next(r['source_csv_sha256'] for r in rows if r['parent']==parent)
        if digest(source)!=expected_sha:raise ValueError('Early result table differs from the approved selection')
        lookup={r['id']:r for r in csv_rows(source)}
        targets=sorted([t for t in wp['targets'] if t['parent']==parent],key=lambda t:t['name'])
        if len(targets)!=3:raise ValueError('Expected all three receptor conformers')
        pocket_targets[parent]=targets;receptors=[]
        for i,t in enumerate(targets):
            dest=out/'receptors'/parent/f'c{i:02d}.pdb';dest.parent.mkdir(parents=True,exist_ok=True)
            groups=amber.validate_pdb(t['md_receptor']);chains={}
            for residue in groups:chains.setdefault(residue['key'][0],[]).append(AA[amber.canonical_name(residue['name'])])
            copies=1 if parent==PARENTS[0] else 2
            if len(chains)!=copies or any(''.join(v)!=sequence for v in chains.values()):raise ValueError('Receptor differs from native RepA sequence/state')
            shutil.copyfile(t['md_receptor'],dest);receptors.append(dest)
        aligned=align_receptors(receptors,out/'pymol'/parent)
        parent_rows=[r for r in rows if r['parent']==parent]
        md_ids={parent_rows[0]['id'],next(r['id'] for r in parent_rows if r['selection_reason'].startswith('cnn'))} if amber_per_pocket else set()
        for r in parent_rows:
            cid=r['id'];original=lookup[cid]
            if any(str(r[k])!=original[k] for k in original):raise ValueError('Selected molecular identity/scores differ')
            position,smiles=positions[cid]
            if canonical(Chem.MolFromSmiles(smiles))!=canonical(Chem.MolFromSmiles(r['smiles'])):raise ValueError('Prepared library chemistry differs')
            chunk=position//rp['batch_size'];group=chunk//rp['gnina_group'];prepared=out/'prepared'/cid
            unpack_named(root/'prepared'/f'{chunk:05d}.tar.gz',[cid+'.mol',cid+'.gnina.pdbqt'],prepared)
            transformed=[]
            for i,t in enumerate(targets):
                state=original[f'c{i:02d}_status'];pose=out/'poses'/parent/cid/f'c{i:02d}'
                if state!='docked':
                    geometry.append({'parent':parent,'id':cid,'conformer':f'c{i:02d}','status':state});transformed.append(None);continue
                result=export_cached_pose(wave,root,wp,t,group,cid,pose,hash_cache)
                for metric in ['affinity','cnn_pose_score','cnn_affinity']:
                    if not np.isfinite(float(result[metric])) or float(result[metric])!=float(original[f'c{i:02d}_'+metric]):
                        raise ValueError('Pose and exported score disagree: '+metric)
                export_pose(pose/(cid+'_docked.pdbqt'),prepared/(cid+'.gnina.pdbqt'),prepared/(cid+'.mol'),pose/'ligand.sdf',pose/'mapping.json')
                metrics=inspect_pose(receptors[i],pose/'ligand.sdf',t['center'],t['size'])
                geometry.append({'parent':parent,'id':cid,'conformer':f'c{i:02d}','status':'docked',
                    'empirical_energy':result['affinity'],'cnn_pose_score':result['cnn_pose_score'],'cnn_affinity':result['cnn_affinity'],**metrics})
                aligned_ligand=out/'pymol'/parent/(cid+f'_c{i:02d}.sdf')
                transformed.append(transform_ligand(pose/'ligand.sdf',aligned_ligand,np.array(aligned[i]['rotation']),np.array(aligned[i]['translation'])))
                if cid in md_ids:md.append({'id':parent+'__'+cid+f'__c{i:02d}','parent':parent,'compound':cid,'conformer':f'c{i:02d}',
                    'receptor':str(receptors[i]),'ligand_sdf':str(pose/'ligand.sdf'),'charge':read(pose/'mapping.json')['net_charge'],
                    'center':t['center'],'size':t['size'],'copies':copies})
            for i in range(3):
                for j in range(i+1,3):
                    if transformed[i] is not None and transformed[j] is not None:
                        pairs.append({'parent':parent,'id':cid,'first':f'c{i:02d}','second':f'c{j:02d}',
                            'ligand_heavy_atom_RMSD_after_protein_fit_A':ligand_rmsd_in_protein_frame(transformed[i],transformed[j])})
            entry=parent+'__'+cid;folder=out/'boltz_inputs';folder.mkdir(exist_ok=True);ligand_id='B' if copies==1 else 'C'
            data={'version':1,'sequences':[{'protein':{'id':'A' if copies==1 else ['A','B'],'sequence':sequence}},
                {'ligand':{'id':ligand_id,'smiles':smiles}}],'properties':[{'affinity':{'binder':ligand_id}}]}
            (folder/(entry+'.yaml')).write_text(yaml.safe_dump(data,sort_keys=False))
            atom_count=Chem.AddHs(Chem.MolFromSmiles(smiles)).GetNumAtoms()
            model_rows.append({'entry':entry,'parent':parent,'id':cid,'copies':copies,'atom_count_including_H':atom_count,
                'boltz_status':'ready' if atom_count<=128 else 'skipped_existing_atom_gate','source_selection':r})
    csv_write(out/'pose_geometry.csv',geometry);csv_write(out/'ligand_pose_comparisons.csv',pairs)
    csv_write(out/'selected_molecules.csv',rows)
    visual={'rows':geometry,'alignments':{p:align_receptors([out/'receptors'/p/f'c{i:02d}.pdb' for i in range(3)],out/'pymol'/p) for p in PARENTS}}
    write(out/'pymol/index.json',visual);shutil.copyfile(out/'make_pymol.py',out/'pymol/open_in_pymol.py')
    shutil.copyfile(out/'pose_geometry.csv',out/'pymol/pose_geometry.csv');shutil.copyfile(out/'ligand_pose_comparisons.csv',out/'pymol/ligand_pose_comparisons.csv')
    shutil.copyfile(out/'selected_molecules.csv',out/'pymol/selected_molecules.csv')
    (out/'pymol/README.txt').write_text(
        'RepA early-GNINA pilot: 10 molecules per pocket\n'
        'Five energy-selected and five CNN-affinity-selected, favoring distinct RDKit families.\n'
        'These are early-cohort ranks, not the final full-screen shortlist.\n\n'
        'In the PyMOL command line, run this file using its full local path:\n'
        'run /path/to/RepA_pilot_pose_review/open_in_pymol.py\n'
        'pilot_list\n'
        'pilot_show RepA_e83_single, iccb_0153678\n\n'
        'The three panels contain existing GNINA poses, not newly docked PyMOL results.\n'
        'Entire receptors are fitted on matching CA atoms; ligands receive the same transform.\n'
        'Ligands are not independently fitted. Chain identities are held fixed.\n'
        'One missing dimer-conformer pose is retained as missing.\n'
        'Compare ligand location, local contacts, clashes, and conformer-dependent scores.\n'
        'pose_geometry.csv and ligand_pose_comparisons.csv contain diagnostic measurements.\n'
        'Distance/contact thresholds are inspection aids, not automatic binding judgments.\n')
    with tarfile.open(out/'pymol_review.tar.gz','w:gz') as tar:tar.add(out/'pymol',arcname='RepA_pilot_pose_review')
    frozen=[p for p in out.rglob('*') if p.is_file() and not any(x in p.parts for x in ['__pycache__','logs']) and p.name not in ['export_started.json','pymol_review.tar.gz']]
    p={'directory':str(out),'created_utc':now(),'source_wave':str(wave),'source_root':str(root),'selection':choice,
        'models':model_rows,'md':md,'native_sequence':sequence,'boltz_diffusion_samples':3,'max_boltz_workers':2,'max_md_workers':2,
        'AMBER_protocol':{'replicates':1,'heat_ps':100,'equilibrate_ps':100,'production_ns':.2,'save_interval_ps':10},
        'scope':'Boltz cofolding and short AMBER execution/timing pilot; no large-scale MD submitted',
        'AMBER_note':'One energy and one CNN candidate per pocket, all available receptor conformers; not a converged scientific ranking',
        'geometry_note':'One rigid CA fit of the entire receptor with chain identities fixed; ligand coordinates undergo the identical transform, without ligand fitting',
        'hashes':{str(path.relative_to(out)):digest(path) for path in frozen}}
    write(out/'plan.json',p)
    print(json.dumps({'entries':len(model_rows),'boltz_ready':sum(r['boltz_status']=='ready' for r in model_rows),
        'actual_GNINA_poses':sum(r['status']=='docked' for r in geometry),'missing_conformer_results':sum(r['status']!='docked' for r in geometry),
        'AMBER_timing_complexes':len(md),'PyMOL_download':str(out/'pymol_review.tar.gz')},indent=2),flush=True)
    return p


def work(folder,stage,slot):
    folder=Path(folder).resolve();p=verify(folder);start=time.monotonic()
    item=(p['models'] if stage=='boltz' else p['md'])[slot];entry=item['entry'] if stage=='boltz' else item['id']
    output=folder/stage/entry;output.mkdir(parents=True,exist_ok=True)
    if (output/'completed.json').exists():print('Already completed:',entry,flush=True);return
    status={'entry':entry,'stage':stage,'started_utc':now(),'job':os.environ.get('SLURM_JOB_ID'),'status':'running'};write(output/'status.json',status)
    try:
        if stage=='boltz':
            if item['boltz_status']!='ready':raise ValueError(item['boltz_status'])
            binary=str(Path.home()/'.conda/envs/repe/bin/boltz');help_text=command(binary,'predict','--help')
            for flag in ['--diffusion_samples','--max_parallel_samples','--output_format','--seed']:
                if flag not in help_text:raise ValueError('Installed Boltz does not support '+flag)
            attempt=output/('attempt_'+os.environ.get('SLURM_JOB_ID',str(time.time_ns())))
            args=[binary,'predict',folder/'boltz_inputs'/(entry+'.yaml'),'--out_dir',attempt,'--accelerator','gpu',
                '--model','boltz2','--use_msa_server','--diffusion_samples','3','--max_parallel_samples','1',
                '--output_format','pdb','--seed','20261109']
            write(output/'command.json',list(map(str,args)))
            with (output/'boltz.log').open('w') as log:subprocess.run(list(map(str,args)),check=True,stdout=log,stderr=subprocess.STDOUT)
            predictions=attempt/('boltz_results_'+entry)/'predictions'/entry
            aff=read(predictions/('affinity_'+entry+'.json'));models=[]
            if not np.isfinite(float(aff['affinity_pred_value'])) or not 0<=float(aff['affinity_probability_binary'])<=1:
                raise ValueError('Invalid Boltz affinity outputs')
            for i in range(3):
                structure=predictions/(entry+f'_model_{i}.pdb');confidence=read(predictions/(f'confidence_{entry}_model_{i}.json'))
                if not structure.is_file() or not structure.stat().st_size:raise ValueError('Missing Boltz structure sample')
                if not 0<=float(confidence['confidence_score'])<=1:raise ValueError('Invalid Boltz confidence')
                models.append({'sample':i,'structure':str(structure),'confidence':confidence})
            result={'id':item['id'],'parent':item['parent'],'affinity_raw':aff,'models':models,
                'affinity_units':'affinity_pred_value is log10(IC50 in micromolar); probability_binary is a model binder score. Neither is an experimental result.',
                'note':'Independent cofolding without a pocket constraint or receptor-conformer template; inspect predicted ligand location before comparing to the intended pocket'}
        elif stage=='md':
            for name in ['pdb4amber','tleap','antechamber','parmchk2','cpptraj','MMPBSA.py','pmemd.cuda']:
                if not shutil.which(name):raise ValueError('Missing AMBER executable '+name)
            screen={'active_protein':'RepA','active_receptor_state':'monomer' if item['copies']==1 else 'dimer','active_pocket':'pilot',
                'proteins':{'RepA':{'sequence':p['native_sequence'],
                    'pockets':{'pilot':{'receptor_pdb':item['receptor'],'receptor_state':'monomer' if item['copies']==1 else 'dimer',
                        'center':dict(zip('xyz',item['center'])),'box_size':dict(zip('xyz',item['size']))}}}}}
            # The native sequence was independently verified during pose export.
            screen['proteins']['RepA']['sequence']=p['native_sequence']
            (output/'screen.yaml').write_text(yaml.safe_dump(screen,sort_keys=False))
            settings={'screen_config':str(output/'screen.yaml'),'preparation_reviewed':True,'sequence_policy':'preserve_input',
                'md_engine':'pmemd.cuda','seed':20261109+slot,'replicates':1,'conformers_per_pocket':3,
                'heat_ps':100,'equilibrate_ps':100,'production_ns':.2,'timestep_ps':.002,'save_interval_ps':10,
                'cluster_discard_fraction':.2,'pocket_margin_angstrom':5,'water_buffer_angstrom':12,
                'mmgbsa_salt_molar':.15,'mmgbsa_interval':1,'complexes_csv':None}
            (output/'settings.yaml').write_text(yaml.safe_dump(settings,sort_keys=False));settings=amber.load_settings(output/'settings.yaml')
            root=output/'run';system=root/'complexes'/entry/'system';times={}
            t=time.monotonic();amber.prepare_system(settings,system,item['receptor'],item['ligand_sdf'],item['charge']);times['prepare_seconds']=time.monotonic()-t
            for step in ['min','heat','equilibrate','production']:
                t=time.monotonic();amber.md_stage(settings,root/'complexes'/entry/'rep0',system,step,0);times[step+'_seconds']=time.monotonic()-t
            t=time.monotonic();amber.mmgbsa(settings,root,entry);times['mmgbsa_seconds']=time.monotonic()-t
            result={'parent':item['parent'],'compound':item['compound'],'conformer':item['conformer'],
                'timing':times,'production_ns':.2,'mmgbsa':read(root/'complexes'/entry/'mmgbsa.json'),
                'scope':'Execution/timing pilot only; one short trajectory does not establish convergence or final hit rank'}
        else:raise ValueError('Unknown worker stage')
        result.update(wall_seconds=time.monotonic()-start,completed_utc=now());write(output/'result.json',result)
        status.update(status='completed',wall_seconds=result['wall_seconds']);write(output/'status.json',status);write(output/'completed.json',status)
    except BaseException as error:
        status.update(status='failed',error=str(error),wall_seconds=time.monotonic()-start);write(output/'status.json',status);raise


def submit(folder):
    folder=Path(folder).resolve();p=verify(folder)
    with (folder/'submission.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        state=read(folder/'submission.json') if (folder/'submission.json').exists() else {'jobs':{},'released':[]}
        for stage,items,workers in [('boltz',p['models'],2),('md',p['md'],2)]:
            if not items:continue
            if stage not in state['jobs']:
                slots=[i for i,r in enumerate(items) if stage!='boltz' or r['boltz_status']=='ready']
                if not slots:continue
                tag='repa-followup-'+digest(folder/'plan.json')[:16]+':'+stage
                existing=command('squeue','-h','-r','-u',str(os.getuid()),'-o','%i|%250k|%T|%R').splitlines()
                matches=[r.split('|') for r in existing if r.split('|')[1]==tag]
                adopted={r[0].split('_')[0] for r in matches}
                if len(adopted)>1 or any(r[2]!='PENDING' or 'JobHeldUser' not in r[3] for r in matches):raise ValueError('Ambiguous/active uncommitted submission')
                args=['sbatch','--parsable','--hold','--comment='+tag,'--job-name=followup_RepA_'+stage,'--partition=gpu',
                    '--gres=gpu:1,vram:32G','--cpus-per-task=4','--mem=32G','--time=12:00:00',
                    '--array='+','.join(map(str,slots))+'%'+str(workers),'--output='+str(folder/'logs'/(stage+'_%A_%a.log')),
                    '--error='+str(folder/'logs'/(stage+'_%A_%a.log')),str(folder/'worker.sh'),str(folder),stage]
                jid=next(iter(adopted)) if adopted else command(*args).split(';')[0]
                if not jid.isdigit():raise ValueError('Unexpected sbatch response')
                state['jobs'][stage]={'job_id':jid,'command':args,'slots':slots};write(folder/'submission.json',state)
                print(stage+': '+jid,flush=True)
        if 'report' not in state['jobs']:
            dependency='afterany:'+':'.join(r['job_id'] for r in state['jobs'].values())
            tag='repa-followup-'+digest(folder/'plan.json')[:16]+':report'
            existing=command('squeue','-h','-r','-u',str(os.getuid()),'-o','%i|%250k|%T|%R').splitlines()
            matches=[r.split('|') for r in existing if r.split('|')[1]==tag]
            if len(matches)>1 or any(r[2]!='PENDING' or 'JobHeldUser' not in r[3] for r in matches):raise ValueError('Ambiguous report adoption')
            args=['sbatch','--parsable','--hold','--comment='+tag,'--job-name=followup_RepA_report','--partition=short',
                '--cpus-per-task=1','--mem=4G','--time=00:30:00','--dependency='+dependency,
                '--output='+str(folder/'logs/report_%j.log'),'--error='+str(folder/'logs/report_%j.log'),
                str(folder/'worker.sh'),str(folder),'report']
            jid=matches[0][0] if matches else command(*args).split(';')[0]
            if not jid.isdigit():raise ValueError('Unexpected report sbatch response')
            state['jobs']['report']={'job_id':jid,'command':args};write(folder/'submission.json',state);print('report: '+jid,flush=True)
        for stage,receipt in state['jobs'].items():
            if stage not in state['released']:
                prior=stage in state.setdefault('release_requested',[])
                if not prior:state['release_requested'].append(stage);write(folder/'submission.json',state)
                active=command('squeue','-h','-r','-j',receipt['job_id'],'-o','%T|%R').splitlines()
                if not prior or any('JobHeldUser' in r for r in active):command('scontrol','release',receipt['job_id'])
                state['released'].append(stage);write(folder/'submission.json',state)
        state['complete']=True;write(folder/'submission.json',state)
        print('Submitted Boltz pilot and small AMBER timing pilot; original screens untouched.',flush=True)


def report(folder):
    folder=Path(folder).resolve();p=verify(folder);rows=[]
    for stage,items in [('boltz',p['models']),('md',p['md'])]:
        for item in items:
            entry=item['entry'] if stage=='boltz' else item['id'];directory=folder/stage/entry
            result=read(directory/'result.json') if (directory/'completed.json').is_file() else None
            status=read(directory/'status.json') if (directory/'status.json').exists() else {}
            row={'stage':stage,'entry':entry,'parent':item['parent'],'status':'completed' if result else 'not_completed',
                 'reported_worker_status':status.get('status','not_observed'),'wall_seconds':result['wall_seconds'] if result else None,
                 'error':status.get('error','')}
            if result and stage=='boltz':
                row.update(result['affinity_raw']);row['predicted_structures']=len(result['models'])
            if result and stage=='md':
                row.update(result['timing']);row['production_ns']=result['production_ns'];row['mmgbsa_mean_kcal_mol']=result['mmgbsa']['mean_kcal_mol']
            rows.append(row)
    csv_write(folder/'pilot_results.csv',rows)
    timing=[]
    for parent in PARENTS:
        good=[r for r in rows if r['parent']==parent and r['stage']=='md' and r['status']=='completed']
        if good:
            timing.append({'parent':parent,'completed_complexes':len(good),
                'median_production_seconds_per_ns':float(np.median([r['production_seconds']/r['production_ns'] for r in good])),
                'median_preparation_seconds':float(np.median([r['prepare_seconds'] for r in good])),
                'median_MMGBSA_seconds_for_pilot_snapshots':float(np.median([r['mmgbsa_seconds'] for r in good]))})
    write(folder/'pilot_summary.json',{'status_counts':dict(Counter(r['stage']+':'+r['status'] for r in rows)),
        'timing':timing,
        'interpretation':'Short AMBER results are execution/timing observations, not a converged ranking. Boltz predicts independently of docking-site/conformer constraints.',
        'ready_for_bulk_rescoring':False})
    print(json.dumps(read(folder/'pilot_summary.json'),indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    q=sub.add_parser('export');q.add_argument('--wave',required=True);q.add_argument('--out',required=True);q.add_argument('--selection',required=True);q.add_argument('--amber-per-pocket',type=int,default=2)
    q=sub.add_parser('submit');q.add_argument('--directory',required=True)
    q=sub.add_parser('report');q.add_argument('--directory',required=True)
    q=sub.add_parser('work');q.add_argument('--directory',required=True);q.add_argument('--stage',choices=['boltz','md'],required=True);q.add_argument('--slot',type=int,required=True)
    args=parser.parse_args()
    if args.action=='export':export(args.wave,args.out,args.selection,args.amber_per_pocket)
    elif args.action=='submit':submit(args.directory)
    elif args.action=='report':report(args.directory)
    else:work(args.directory,args.stage,args.slot)


if __name__=='__main__':main()
