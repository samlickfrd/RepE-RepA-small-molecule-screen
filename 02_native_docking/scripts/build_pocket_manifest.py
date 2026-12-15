"""Export configured pocket coordinates for the bundled PyMOL renderer."""
import json
from pathlib import Path
import yaml

ROOT=Path(__file__).resolve().parents[1]
config=yaml.safe_load((ROOT/'config.yaml').read_text())
sites=[]
choices={'RepE':['dimerization','linker_monomer','linker_dimer_B','dna_ntd_monomer'],
         'RepA':['e83_single','r43_n99_e115_dimer']}
for protein,names in choices.items():
    for name in names:
        p=config['proteins'][protein]['pockets'][name]
        state=p['receptor_state']
        sites.append({'name':protein+'_'+name,'protein':protein,'pocket':name,'state':state,
                      'receptor':p.get('receptor_pdb') or config['proteins'][protein]['receptor_pdb'],
                      'center':[p['center'][a] for a in 'xyz'],'size':[p['box_size'][a] for a in 'xyz'],
                      'description':p.get('description','Existing residue-118 interface site.'),
                      'DNA_context':('PyMol/RepE_monomer.cif' if state=='monomer' else 'PyMol/RepE_dimer.cif') if protein=='RepE' else None})
(ROOT/'PyMol/pocket_manifest.json').write_text(json.dumps(sites,indent=2)+'\n')
print(f'Exported {len(sites)} pocket views.')
