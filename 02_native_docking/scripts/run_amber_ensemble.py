#!/usr/bin/env python3
"""Build/reuse a receptor ensemble, then screen every conformer without a manual handoff."""
import argparse
from copy import deepcopy
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess

import yaml
from amber_workflow import load_settings, require_review, screen_inputs, validate_pdb
from screen_config import resolve_screen, validate_pocket_name
from amber_inline import read_hits, write_hits

REPO = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_if_changed(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text() != value:
        path.write_text(value)


def portable_config(config, base):
    config = deepcopy(config)
    for protein in config['proteins'].values():
        for item in [protein, *protein.get('pockets', {}).values(), *protein.get('receptor_states', {}).values()]:
            if item.get('receptor_pdb'):
                item['receptor_pdb'] = str((base / item['receptor_pdb']).resolve())
    config['compounds_csv'] = str((base / config['compounds_csv']).resolve())
    return config


def local_artifact(value, directory):
    path = Path(value)
    candidates = [path if path.is_absolute() else directory/path, directory/path.name]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise ValueError(f'Ensemble artifact missing: {value}. Expected it under {directory}.')


def validate_manifest(path, screen):
    manifest = json.loads(Path(path).read_text())
    if (manifest.get('protein'), manifest.get('state')) != (screen['protein_name'], screen['receptor_state']):
        raise ValueError('Existing ensemble belongs to a different protein/form')
    if manifest.get('pocket_name', screen['pocket_name']) != screen['pocket_name']:
        raise ValueError('Existing ensemble belongs to a different pocket')
    rows = manifest.get('conformers', [])
    if not rows or len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Ensemble must contain unique representative conformers')
    for row in rows:
        validate_pocket_name(row['id'])
        local_artifact(row['pdb'], Path(path).parent)
        local_artifact(row['screen_config'], Path(path).parent)
    return manifest


def physical_settings(settings):
    return {key:value for key,value in settings.items() if key not in ('screen_config', 'complexes_csv')}


def reusable(root, screen, settings):
    """Only reuse a complete ensemble with matching source and protocol provenance."""
    manifest_path=root/'ensemble/manifest.json'
    provenance_path=root/'receptor/provenance.json'
    if not manifest_path.is_file() or not provenance_path.is_file():
        return False
    try:
        manifest=validate_manifest(manifest_path,screen)
        geometry=manifest.get('source_pocket')
        if geometry is None:
            # Older exports recorded the center displacement per representative.
            row=manifest['conformers'][0]
            exported=yaml.safe_load(local_artifact(row['screen_config'],manifest_path.parent).read_text())
            pocket=exported['proteins'][screen['protein_name']]['pockets'][row['id']]
            shift=row['center_shift_angstrom']
            geometry={'center':{axis:pocket['center'][axis]-shift[i] for i,axis in enumerate('xyz')},
                      'box_size':pocket['box_size']}
        expected={key:screen['pocket'][key] for key in ('center','box_size')}
        for key in expected:
            if any(abs(float(geometry[key][axis])-float(expected[key][axis]))>1e-5 for axis in 'xyz'):
                return False
        provenance=json.loads(provenance_path.read_text())
        if provenance['source_sha256'] != digest(screen['receptor_pdb']):
            return False
        if physical_settings(provenance['settings']) != physical_settings(settings):
            return False
        if len(manifest['conformers']) != settings['conformers_per_pocket']:
            return False
        for rep in range(settings['replicates']):
            done=json.loads((root/f'apo/rep{rep}/production.done.json').read_text())
            if done.get('status')!='completed':
                return False
        return True
    except (ValueError, KeyError, OSError):
        return False


def run_command(command):
    print('Running: '+' '.join(map(str,command)),flush=True)
    subprocess.run(list(map(str,command)),cwd=REPO,check=True)


def ensemble_shortlist(screens, maximum, output):
    """Merge within-conformer MMGBSA ranks fairly without pooling energies.

    Visit rank 1 from each conformer, then rank 2, etc. The manifest order
    breaks ties; each compound ID reaches Boltz once, irrespective of repeats.
    """
    if maximum < 1:
        raise ValueError('Total Boltz molecule limit must be positive')
    groups = []
    identities = {}
    for item in screens:
        rows = read_hits(item['ranked_hits'], strict_ids=True)
        for row in rows:
            if not math.isfinite(float(row['mmgbsa_mean_kcal_mol'])):
                raise ValueError('Nonfinite MMGBSA result in ensemble shortlist')
            if row['id'] in identities and identities[row['id']] != row['smiles']:
                raise ValueError('Conflicting molecule identities between conformers')
            identities[row['id']] = row['smiles']
        rows.sort(key=lambda row: (float(row['mmgbsa_mean_kcal_mol']), row['id']))
        groups.append((item['conformer'], rows))
    selected, seen = [], set()
    for rank in range(max((len(rows) for _, rows in groups), default=0)):
        for conformer, rows in groups:
            if rank >= len(rows) or rows[rank]['id'] in seen:
                continue
            row = dict(rows[rank], source_conformer=conformer, within_conformer_rank=rank+1)
            selected.append(row)
            seen.add(row['id'])
            if len(selected) == maximum:
                write_hits(output, selected)
                return selected
    write_hits(output, selected)
    return selected


def run_pipeline(screen_config, settings_file, md_max, boltz_max, cores=1, dry_run=False):
    if min(cores, boltz_max, md_max)<1:
        raise ValueError('Use positive core and molecule limits')
    settings_file=Path(settings_file).resolve()
    settings=load_settings(settings_file)
    settings['screen_config']=str(Path(screen_config).resolve())
    config,screen,base=screen_inputs(settings)
    root=REPO/screen['results_dir']/'amber_pilot'
    automation=root/'automation'
    manifest_path=root/'ensemble/manifest.json'
    print(f"Target: {screen['protein_name']}/{screen['receptor_state']}/{screen['pocket_name']}",flush=True)
    print(f'Ensemble location: {manifest_path}',flush=True)
    if not dry_run:
        require_review(settings)
        validate_pdb(screen['receptor_pdb'])
        if not shutil.which(settings['md_engine']):
            raise ValueError(f"Missing AMBER engine: {settings['md_engine']}. Activate it in an allocated compute session.")
    # Preserve user files; snapshot the selected target and protocol for this run.
    config=portable_config(config,base)
    config['stop_after']='boltz'
    config['docking_cascade']={'enabled':False}
    snapshot=automation/'screen.yaml'
    protocol_path=automation/'settings.yaml'
    write_if_changed(snapshot,yaml.safe_dump(config,sort_keys=False))
    protocol=yaml.safe_load(settings_file.read_text())
    protocol.update(screen_config=str(snapshot.resolve()),complexes_csv=None)
    write_if_changed(protocol_path,yaml.safe_dump(protocol,sort_keys=False))
    flags=['--cores',str(cores),'--resources','gpu=1','boltz_slots=1']
    if dry_run:
        flags+=['-n']
    use_existing=reusable(root,screen,settings)
    if not use_existing:
        command=['snakemake','-s','amber/Snakefile','--config',f'settings_file={protocol_path.resolve()}',*flags]
        # If files exist without usable provenance, explicitly rebuild the selected
        # ensemble rather than trusting unrelated/incomplete artifacts.
        if manifest_path.exists():
            command+=['--forcerun','amber_prepare_receptor','amber_apo_minimize','amber_apo_dynamics','amber_cluster','amber_export']
        run_command(command)
        if dry_run:
            print('Dry run only: no new ensemble has been generated. Docking/MD/Boltz jobs will expand after the real ensemble finishes.',flush=True)
            return {'status':'dry_run_waiting_for_ensemble','manifest':str(manifest_path),'screens':[]}
    else:
        print('Reusing completed ensemble with matching receptor and protocol provenance.',flush=True)
    if not manifest_path.is_file():
        raise ValueError(f'Ensemble step returned without producing {manifest_path}; check its logs. A dry run does not generate this file.')
    manifest=validate_manifest(manifest_path,screen)
    if not dry_run and not reusable(root,screen,settings):
        raise ValueError('Generated ensemble lacks matching protocol/source/completion provenance; refusing to dock')
    screens=[]
    for row in manifest['conformers']:
        exported_path=local_artifact(row['screen_config'],manifest_path.parent)
        old=yaml.safe_load(exported_path.read_text())
        name=row['id']
        # Recover exported box geometry, but use this run's library and settings.
        pocket=deepcopy(old['proteins'][screen['protein_name']]['pockets'][name])
        pocket['receptor_pdb']=str(local_artifact(row['pdb'],manifest_path.parent))
        if pocket.get('receptor_state') != screen['receptor_state']:
            raise ValueError('Conformer state does not match the selected ensemble')
        current=deepcopy(config)
        current['proteins'][screen['protein_name']]['pockets'][name]=pocket
        current['active_pocket']=name
        current['active_receptor_state']=screen['receptor_state']
        current.setdefault('boltz',{}).pop('preselected_hits_csv', None)
        # Rank all MD candidates here, without running any Boltz jobs yet.
        current['boltz']['max_compounds']=md_max
        current.setdefault('amber_rescore',{}).update(enabled=True,max_compounds=md_max,
            settings_file=str(protocol_path.resolve()))
        current['amber_rescore'].setdefault('pose_engine','vina')
        selected=resolve_screen(current,REPO)
        run_config=automation/f'{name}_with_amber.yaml'
        write_if_changed(run_config,yaml.safe_dump(current,sort_keys=False))
        ranked=REPO/selected['results_dir']/'amber_rescore/boltz_input_hits.csv'
        command=['snakemake',str(ranked.relative_to(REPO)),'--configfile',str(run_config.resolve()),*flags]
        run_command(command)
        if not dry_run and not ranked.is_file():
            raise ValueError(f'Conformer screen returned without its ranked hits: {ranked}')
        screens.append({'conformer':name,'config':str(run_config.resolve()),'ranked_hits':str(ranked.resolve())})
    report={'status':'dry_run_waiting_for_rescoring' if dry_run else 'completed',
            'manifest':str(manifest_path), 'screens':screens,
            'boltz_molecule_limit':boltz_max,
            'boltz_conformers_per_molecule':config.get('boltz',{}).get('diffusion_samples',1),
            'aggregation':'Round-robin within-conformer MMGBSA ranks; deduplicate IDs; no pooled affinity ranking',
            'physical_quality':'No convergence or activity claim. Input/execution checks do not replace trajectory assessment.'}
    if dry_run:
        print('Dry run only: one shared Boltz shortlist will be selected after all conformers finish docking and MD/MMGBSA. '
              f'Limit: {boltz_max} unique molecules total, {report["boltz_conformers_per_molecule"]} Boltz conformers each.',flush=True)
        write_if_changed(automation/'dry_run_plan.json',json.dumps(report,indent=2)+'\n')
        return report
    shared=automation/'boltz_shared_hits.csv'
    chosen=ensemble_shortlist(screens,boltz_max,shared)
    report['boltz_molecules_selected']=len(chosen)
    final=REPO/screen['results_dir']/'amber_ensemble/boltz_final_results.csv'
    if chosen:
        combined=deepcopy(config)
        combined.setdefault('amber_rescore',{})['enabled']=False
        combined.setdefault('boltz',{}).update(max_compounds=boltz_max,preselected_hits_csv=str(shared.resolve()))
        combined_path=automation/'boltz_shared.yaml'
        write_if_changed(combined_path,yaml.safe_dump(combined,sort_keys=False))
        run_command(['snakemake',str(final.relative_to(REPO)),'--configfile',str(combined_path.resolve()),*flags])
        if not final.is_file():
            raise ValueError(f'Boltz stage returned without its final result: {final}')
        report['boltz_results']=str(final.resolve())
    else:
        print('No consensus molecules passed MD/MMGBSA; no Boltz predictions requested.',flush=True)
        report['boltz_results']=None
    write_if_changed(automation/'completed.json',json.dumps(report,indent=2)+'\n')
    with (automation/'ensemble_screen_results.csv').open('w',newline='') as fh:
        writer=csv.DictWriter(fh,fieldnames=['conformer','config','ranked_hits'])
        writer.writeheader();writer.writerows(screens)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--screen-config',default='config.yaml')
    parser.add_argument('--settings',default='amber/config.yaml')
    parser.add_argument('--md-max',type=int,default=10)
    parser.add_argument('--boltz-max',type=int,default=1,help='Total unique molecules across all conformers')
    parser.add_argument('--cores',type=int,default=1)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    run_pipeline(args.screen_config,args.settings,args.md_max,args.boltz_max,args.cores,args.dry_run)


if __name__=='__main__':
    main()
