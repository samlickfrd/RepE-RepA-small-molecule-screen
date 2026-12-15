#!/usr/bin/env python3
"""Reproduce the reviewed combination/refinement of RepE dimer loop candidates.

This is specific to the audited A/B 251-residue 2Z9O repair. It does not activate
any receptor. Use scientific Python for the separate geometry validator.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(source_a,source_b,inputs_file,out):
    out=Path(out).resolve(); inputs=json.loads(Path(inputs_file).read_text())
    template=Path(inputs_file).parent/'template.pdb'
    if inputs['form']!='dimer' or inputs['chains']!=['A','B'] or digest(template)!=inputs['source_sha256']:
        raise ValueError('Expected the audited A/B RepE dimer inputs and template')
    out.mkdir(parents=True,exist_ok=False)
    for source,name in [(source_a,'chain_a_candidate.pdb'),(source_b,'chain_b_candidate.pdb'),
                        (template,'template.pdb'),(inputs_file,'repair_inputs.json')]:
        shutil.copyfile(source,out/name)
    lines=[]
    for chain,name in [('A','chain_a_candidate.pdb'),('B','chain_b_candidate.pdb')]:
        records=[line for line in (out/name).read_text().splitlines() if line.startswith('ATOM  ') and line[21:22]==chain]
        residues={int(line[22:26]) for line in records}
        if residues!=set(range(1,252)):
            raise ValueError('Both candidate chains must be complete and numbered 1..251')
        lines+=records+['TER']
    (out/'combined.pdb').write_text('\n'.join(lines+['END'])+'\n')
    report={'method':'Combine chain A and chain B loop hypotheses while preserving their shared template frame',
            'chain_a_sha256':digest(out/'chain_a_candidate.pdb'),'chain_b_sha256':digest(out/'chain_b_candidate.pdb'),
            'combined_sha256':digest(out/'combined.pdb'),'template_sha256':digest(out/'template.pdb'),
            'refinement_selection':'Only missing chain B residues 47..56 may move',
            'extra_restraint':'Non-proline B46-B47 peptide omega: trans, Gaussian SD 5 degrees',
            'approved_for_production_MD':False}
    (out/'combination_provenance.json').write_text(json.dumps(report,indent=2)+'\n')


def refine(out):
    import math
    from modeller import Environ,Selection,Alignment,log,forms,features,physical
    from modeller.scripts import complete_pdb
    from modeller.optimizers import ConjugateGradients,actions
    out=Path(out).resolve(); info=json.loads((out/'combination_provenance.json').read_text())
    if digest(out/'combined.pdb')!=info['combined_sha256'] or digest(out/'template.pdb')!=info['template_sha256']:
        raise ValueError('Combined candidate or template changed')
    if (out/'refined.pdb').exists():
        raise FileExistsError('Keep prior refinements; use a new output folder')
    log.verbose(); env=Environ(rand_seed=-2024)
    env.libs.topology.read(file='$(LIB)/top_heav.lib');env.libs.parameters.read(file='$(LIB)/par.lib')
    model=complete_pdb(env,str(out/'combined.pdb'))
    model.rename_segments(segment_ids=['A','B'],renumber_residues=[1,1])
    all_atoms=Selection(model)
    model.restraints.make(all_atoms,restraint_type='stereo',spline_on_site=False)
    alignment=Alignment(env);alignment.append_model(model,align_codes='combined',atom_files=str(out/'combined.pdb'))
    model.restraints.make(all_atoms,aln=alignment,restraint_type='omega_dihedral',spline_on_site=False,dih_lib_only=True)
    model.restraints.add(forms.Gaussian(group=physical.omega_dihedral,
        feature=features.Dihedral(model.atoms['CA:46:B'],model.atoms['C:46:B'],model.atoms['N:47:B'],model.atoms['CA:47:B']),
        mean=-math.pi,stdev=math.radians(5)))
    selected=Selection(model.residue_range('47:B','56:B'))
    with (out/'cg_trace.txt').open('w') as trace:
        ConjugateGradients(output='REPORT').optimize(selected,max_iterations=2000,min_atom_shift=0.00001,
                                                   actions=actions.Trace(20,trace))
    model.write(file=str(out/'refined.pdb'))
    score=all_atoms.assess_dope()
    report={'candidates':[{'file':'refined.pdb','failure':None,'DOPE_score':score}],
            'source_sha256':info['template_sha256'],'method':info,'seed':-2024,
            'assessment_scope':'Full-model DOPE; not comparable with earlier loop-only DOPE scores',
            'status':'require_geometry_and_AMBER_validation','approved_for_production_MD':False}
    (out/'model_candidates.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='action',required=True)
    p=commands.add_parser('prepare');p.add_argument('--source-a',required=True);p.add_argument('--source-b',required=True)
    p.add_argument('--inputs',required=True);p.add_argument('--out',required=True)
    p=commands.add_parser('refine');p.add_argument('--out',required=True)
    args=parser.parse_args()
    if args.action=='prepare':prepare(args.source_a,args.source_b,args.inputs,args.out)
    else:refine(args.out)
