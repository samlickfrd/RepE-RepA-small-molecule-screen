#!/usr/bin/env python3
"""Build candidate RepE loops using a separately installed, licensed MODELLER.

Only standard-library modules are imported before MODELLER, allowing the official
Mac installation to run under Apple's Python while validation uses a scientific env.
No candidate is activated as a docking/MD receptor by this script.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path


def build(directory, models=3, loops=5, seed=-1023, refinement='slow'):
    if min(models,loops)<1 or not -50000<=seed<=-2 or refinement not in ('fast','slow'):
        raise ValueError('Positive model/loop counts and a MODELLER seed from -50000 to -2 are required')
    directory=Path(directory).resolve()
    inputs=json.loads((directory/'repair_inputs.json').read_text())
    if hashlib.sha256((directory/'template.pdb').read_bytes()).hexdigest()!=inputs['source_sha256']:
        raise ValueError('Template differs from the audited source')
    if (directory/'model_candidates.json').exists() or list(directory.glob('completed*.pdb')):
        raise ValueError('Use a fresh repair directory to preserve previous candidates')
    from modeller import Environ, Selection, log
    from modeller.automodel import LoopModel, refine, assess
    class RepairRepE(LoopModel):
        def special_patches(self,alignment):
            self.rename_segments(segment_ids=inputs['chains'],renumber_residues=[1]*len(inputs['chains']))
        def select_atoms(self):
            selected=[self.residue_range(f'{a}:{chain}',f'{b}:{chain}') for chain,a,b in inputs['loop_regions']]
            selected.extend(self.atoms[f'{atom}:{number}:{chain}'] for chain,number,atom in inputs['additional_atoms_to_build'])
            return Selection(*selected)
        def select_loop_atoms(self):
            return self.select_atoms()
    original=Path.cwd()
    try:
        os.chdir(directory)
        log.verbose()
        environment=Environ(rand_seed=seed)
        environment.io.atom_files_directory=['.']
        model=RepairRepE(environment,alnfile='alignment.ali',knowns='template',sequence='completed',
                        assess_methods=(assess.DOPE,),loop_assess_methods=(assess.DOPE,))
        model.starting_model=1;model.ending_model=models
        model.md_level=getattr(refine,refinement)
        model.loop.starting_model=1;model.loop.ending_model=loops
        model.loop.md_level=getattr(refine,refinement)
        model.make()
        candidates=[{'file':row.get('name'),'failure':str(row['failure']) if row.get('failure') else None,
                     'DOPE_score':row.get('DOPE score')} for row in model.loop.outputs]
        report={'candidates':candidates,'seed':seed,'models':models,'loops_per_model':loops,'refinement':refinement,
                'source_sha256':inputs['source_sha256'],'mutation_policy':inputs['mutation_policy'],
                'status':'candidates_generated_require_geometry_and_AMBER_checks','approved_for_production_MD':False}
        (directory/'model_candidates.json').write_text(json.dumps(report,indent=2)+'\n')
        return report
    finally:
        os.chdir(original)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir',required=True)
    parser.add_argument('--models',type=int,default=3)
    parser.add_argument('--loops',type=int,default=5)
    parser.add_argument('--seed',type=int,default=-1023)
    parser.add_argument('--refinement',choices=['fast','slow'],default='slow')
    args=parser.parse_args()
    build(args.work_dir,args.models,args.loops,args.seed,args.refinement)
