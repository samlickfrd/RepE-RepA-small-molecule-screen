"""Bind RepE screening to inspected repair evidence and check MD representatives."""
import json
from pathlib import Path
import shutil
import math
import yaml


def digest(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def apply_repair(targets, config, directory):
    for target in targets:
        if target['protein']!='RepE':
            continue
        state=target['state']
        if state not in ('monomer','dimer'):
            raise ValueError('Unsupported RepE receptor state')
        target['receptor']=f'data/repe_repair/{state}/selected.pdb'
        target['repair_review']=f'data/repe_repair/{state}/launch_review.json'
        if not (Path(directory)/target['repair_review']).is_file():
            raise ValueError(f'RepE {state} repair is not approved; inspected evidence is required')
        config['proteins']['RepE']['pockets'][target['pocket']]['receptor_pdb']=target['receptor']
        validate_review(target,directory)


def validate_review(target,directory):
    path=Path(directory)/target['repair_review']
    review=json.loads(path.read_text())
    if review.get('status')!='inspected_supports_unrestrained_ensemble_check' or review.get('approved_for_receptor_ensemble') is not True:
        raise ValueError('RepE repair lacks an inspected receptor-ensemble review')
    for name,checksum in review['files_sha256'].items():
        relative=Path(name)
        if relative.is_absolute() or '..' in relative.parts or digest(path.parent/relative)!=checksum:
            raise ValueError('RepE repair evidence differs from the inspected files')
    if digest(Path(directory)/target['receptor'])!=review['selected_receptor_sha256']:
        raise ValueError('RepE receptor differs from the inspected repair')
    inputs=json.loads((path.parent/'repair_inputs.json').read_text())
    if inputs['form']!=target['state']:
        raise ValueError('RepE review belongs to another receptor state')
    stability=json.loads((path.parent/'stability_evidence/stability_summary.json').read_text())
    if stability['status']!='heat_equilibration_completed_pending_inspection' or stability['endpoint_geometry_issues']:
        raise ValueError('RepE heating/equilibration evidence is incomplete or has geometry issues')
    return review,path.parent


def freeze_review(target,root,directory):
    if target.get('repair_review'):
        review,folder=validate_review(target,directory)
        destination=root/'inputs'/f"{target['name']}_repair"
        destination.mkdir()
        for name in [*review['files_sha256'],'launch_review.json']:
            output=destination/name;output.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(folder/name,output)
        target['repair_review']=str((destination/'launch_review.json').relative_to(root))


def check_representatives(root,plan,target,md_root):
    if target['protein']!='RepE':
        return
    from check_repe_amber import align_to_crystal
    from repe_structure import geometry,read_pdb
    from run_amber_ensemble import local_artifact,validate_manifest
    from amber_cascade_o2 import ensemble_paths
    from screen_o2 import write_json
    review,folder=validate_review(target,root)
    _,settings,screen,_=ensemble_paths(root,target)
    manifest=validate_manifest(md_root/'ensemble/manifest.json',screen)
    inputs=json.loads((folder/'repair_inputs.json').read_text())
    records=[]; failed=[]
    for record in manifest['conformers']:
        pdb=local_artifact(record['pdb'],md_root/'ensemble')
        cfg=local_artifact(record['screen_config'],md_root/'ensemble')
        from screen_config import resolve_screen
        current=resolve_screen(yaml.safe_load(cfg.read_text()),cfg.parent)
        pocket=current['pocket']
        box={'center':[pocket['center'][a] for a in 'xyz'],'size':[pocket['box_size'][a] for a in 'xyz']}
        report=geometry(pdb,folder/'template.pdb',inputs['sequences'],{target['name']:box},core_tolerance=math.inf)
        alignment=align_to_crystal(read_pdb(pdb),folder/'template.pdb')
        reasons=[]
        if report['issues']:
            reasons.append('new_geometry_issues')
        if alignment['aligned_backbone_rmsd_angstrom']>plan['repe_representative_qc']['maximum_resolved_backbone_rmsd_A']:
            reasons.append('resolved_backbone_RMSD_requires_review')
        if report['new_residues_inside_pocket_boxes'][target['name']]:
            reasons.append('modeled_residues_enter_docking_box')
        records.append({'id':record['id'],'pdb_sha256':digest(pdb),'geometry':report,'alignment':alignment,'review_flags':reasons})
        if reasons:
            failed.append(record['id'])
    report={'status':'requires_review' if failed else 'representative_checks_passed',
            'conformers':records,'flagged_conformers':failed,
            'limits':'Automated geometry/pocket checks do not establish MD convergence, native loop structure or activity'}
    write_json(md_root/'ensemble/repe_representative_review.json',report)
    if failed:
        raise ValueError('RepE MD representatives require inspection before docking: '+', '.join(failed))
