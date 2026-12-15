#!/usr/bin/env python3
"""Isolated AMBER preparation/minimization check; never launches a screen or MD ensemble."""
import argparse
from collections import OrderedDict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import yaml
from amber_workflow import load_settings, prepare_system, md_stage, canonical_name, rigid_fit
from repe_structure import read_pdb, write_pdb, geometry, normalize_equivalent_names, atom_map

REPO = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def setup(form, output):
    bundle = REPO / 'data/repe_repair' / form
    source, template = bundle/'selected.pdb', bundle/'template.pdb'
    inputs = json.loads((bundle/'repair_inputs.json').read_text())
    selection = json.loads((bundle/'candidate_validation.json').read_text())
    if (selection['status'] != 'geometry_passed_pending_AMBER'
            or selection['source_sha256'] != digest(template)
            or inputs['source_sha256'] != digest(template)
            or selection['selected']['candidate_sha256'] != digest(source)):
        raise ValueError('Selected repair or template differs from the audited geometry report')
    report = geometry(source, template, inputs['sequences'], inputs['pocket_boxes'])
    if report['status'] != 'geometry_passed_pending_AMBER':
        raise ValueError('Selected repair failed the geometry recheck')
    rows = read_pdb(source)
    sulfurs = [r['atoms']['SG'] for r in rows if r['name'] == 'CYS']
    if any(np.linalg.norm(a-b)<3 for i,a in enumerate(sulfurs) for b in sulfurs[i+1:]):
        raise ValueError('Possible disulfide requires explicit preparation')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    sequence = next(iter(inputs['sequences'].values()))
    # Validation-specific settings; native Boltz sequence and active config are untouched.
    screen = {'active_protein':'RepE', 'active_pocket':'repair_check',
              'active_receptor_state':form, 'proteins':{'RepE':{
                  'sequence':sequence, 'receptor_pdb':str(source),
                  'pockets':{'repair_check':{'receptor_state':form,
                      'center':dict.fromkeys('xyz',0), 'box_size':dict.fromkeys('xyz',20)}}}}}
    screenfile = output/'screen.yaml'
    screenfile.write_text(yaml.safe_dump(screen,sort_keys=False))
    settings = yaml.safe_load((REPO/'amber/config.yaml').read_text())
    settings.update(screen_config=str(screenfile),preparation_reviewed=True,
                    replicates=1,conformers_per_pocket=1,complexes_csv=None)
    settingsfile = output/'amber.yaml'
    settingsfile.write_text(yaml.safe_dump(settings,sort_keys=False))
    assumptions = ['Protein-only model; missing residues are modeled hypotheses',
                   'Preserve R118P in monomer and native R118 in dimer',
                   'Free termini, standard Amber protonation; no pH optimization',
                   'Reduced CYS; no SG pair closer than 3 A',
                   'ff19SB/OPC water and neutralizing counterions',
                   'Restrained minimization only; no heating, production MD, docking or Boltz']
    (output/'input_review.json').write_text(json.dumps({
        'form':form,'candidate_sha256':digest(source),'source_sha256':digest(template),
        'geometry':report,'assumptions':assumptions,
        'approved_for_production_MD':False},indent=2)+'\n')
    return load_settings(settingsfile),source,template,inputs


def align_to_crystal(rows, template):
    """Fit resolved backbone only, applying one proper rigid transform to all atoms.

    Do not fit rebuilt loops or independently fit domains/chains: their movement
    must remain visible. Solvation can translate the entire protein.
    """
    original, mobile = atom_map(read_pdb(template)), atom_map(rows)
    keys = [key for key in original if key[2] in ('N','CA','C','O')]
    if len(keys)<3 or any(key not in mobile for key in keys):
        raise ValueError('Missing resolved backbone atoms needed for crystal-frame alignment')
    first=np.array([mobile[key] for key in keys]); target=np.array([original[key] for key in keys])
    if np.linalg.matrix_rank(target-target.mean(axis=0))<2:
        raise ValueError('Degenerate backbone alignment')
    rotation,shift=rigid_fit(first,target)
    for row in rows:
        row['atoms']=OrderedDict((name,xyz @ rotation+shift) for name,xyz in row['atoms'].items())
    distances=np.linalg.norm(first @ rotation+shift-target,axis=1)
    return {'fit_atoms':len(keys),'selection':'template-resolved N, CA, C, O; single rigid fit for entire receptor',
            'raw_backbone_maximum_displacement_angstrom':float(np.linalg.norm(first-target,axis=1).max()),
            'aligned_backbone_rmsd_angstrom':float(np.sqrt(np.mean(distances**2))),
            'aligned_backbone_maximum_displacement_angstrom':float(distances.max()),
            'rotation_row_vectors':rotation.tolist(),'translation_angstrom':shift.tolist()}


def export_minimized(system, restart, source, template, destination):
    import parmed as pmd
    structure = pmd.load_file(str(system/'system.prmtop'),xyz=str(restart))
    reference = read_pdb(source)
    rows = []
    for number, original in enumerate(reference):
        residue = structure.residues[number]
        if canonical_name(residue.name) != original['name']:
            raise ValueError('Minimized topology no longer matches the receptor sequence')
        atoms = OrderedDict((atom.name,structure.coordinates[atom.idx].copy())
                            for atom in residue.atoms if atom.atomic_number>1)
        rows.append({**original,'atoms':atoms})
    write_pdb(rows,destination.with_name(destination.stem+'_unaligned.pdb'))
    alignment=align_to_crystal(rows,template)
    normalize_equivalent_names(rows,reference)
    write_pdb(rows,destination)
    return alignment


def inspect_minimization(form, output):
    output=Path(output).resolve()
    bundle=REPO/'data/repe_repair'/form
    source,template=bundle/'selected.pdb',bundle/'template.pdb'
    inputs=json.loads((bundle/'repair_inputs.json').read_text())
    review=json.loads((output/'input_review.json').read_text())
    if (review['form']!=form or review['candidate_sha256']!=digest(source)
            or review['source_sha256']!=digest(template)):
        raise ValueError('Saved minimization belongs to another form/candidate/template')
    system=output/'receptor'; directory=output/'minimization'
    provenance=json.loads((system/'provenance.json').read_text())
    done=json.loads((directory/'min.done.json').read_text())
    if provenance['source_sha256']!=digest(source) or done['status']!='completed':
        raise ValueError('Minimization provenance does not confirm this source completed')
    minimized=output/'minimized_protein.pdb'
    alignment=export_minimized(system,directory/'min.rst7',source,template,minimized)
    # Minimized atoms can move. Compare pockets in the crystal frame and report
    # aligned core movement, rather than treating box translation as deformation.
    report=geometry(minimized,template,inputs['sequences'],inputs['pocket_boxes'],core_tolerance=math.inf)
    passed=report['status']=='geometry_passed_pending_AMBER'
    report.update(status='minimization_passed_pending_inspection' if passed else 'rejected_after_minimization',
                  approved_for_production_MD=False, input_sha256=digest(source),
                  minimized_sha256=digest(minimized), alignment=alignment,
                  limits=['Modeled loops/termini are hypotheses, not experimentally resolved coordinates',
                          'AMBER minimization completed; inspect aligned structure and heating/equilibration stability before production'],
                  next_step='Inspect aligned minimized loops/pockets and backbone RMSD, then heating/equilibration stability before production screening')
    reportfile=output/'validation.json'
    if reportfile.exists():
        backup=output/('validation.previous.'+digest(reportfile)[:12]+'.json')
        if not backup.exists():
            backup.write_bytes(reportfile.read_bytes())
    reportfile.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'status':report['status'],'output':str(output),'issues':len(report['issues']),
                      'alignment':alignment,'new_residues_inside_pocket_boxes':report['new_residues_inside_pocket_boxes']}))
    return passed


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--form',choices=['monomer','dimer'],required=True)
    parser.add_argument('--out',required=True,help='Fresh output directory; existing runs are retained')
    parser.add_argument('--recheck',action='store_true',help='Re-export and inspect an existing completed minimization; no AMBER rerun')
    args=parser.parse_args()
    output=Path(args.out).resolve()
    if not args.recheck:
        settings,source,_,_=setup(args.form,output)
        system=output/'receptor'; directory=output/'minimization'
        prepare_system(settings,system,source)
        md_stage(settings,directory,system,'min',0)
    if not inspect_minimization(args.form,output):
        raise SystemExit(1)


if __name__=='__main__':
    main()
