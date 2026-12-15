"""Resolve L20 tail issue."""
from pathlib import Path
from itertools import product
import json
import numpy as np
from Bio.PDB import PDBParser, PDBIO
from Bio.PDB.vectors import Vector, calc_dihedral
from scipy.spatial.distance import cdist

HERE=Path(__file__).resolve().parent
source=HERE.parent/'repa_o2_results/receptors/repa_two_chain_model_1.pdb'
model=PDBParser(QUIET=True).get_structure('repa',source)[0]
report={'source':str(source),'method':'Choose Lys240 chi1–chi4 rotamers from -60, 60, 180 degrees by minimum heavy-atom van der Waals overlap; all backbone and all other residues fixed. Not energy minimization.','changes':[]}
vdw={'C':1.7,'N':1.55,'O':1.52,'S':1.8}
for chain in model:
    residue=chain[240]
    assert residue.resname=='LYS'
    names=['N','CA','CB','CG','CD','CE','NZ']
    original=np.array([residue[n].coord for n in names],dtype=float)
    other=[a for a in model.get_atoms() if a.parent is not residue and a.element not in ('H','D')]
    others=np.array([a.coord for a in other])
    limits=np.array([vdw[residue[n].element] for n in names[3:]])[:,None]+np.array([vdw.get(a.element,1.7) for a in other])[None,:]-.4
    best=None
    for targets in product([-60.,60.,180.],repeat=4):
        coords=original.copy()
        for chi,target in enumerate(targets):
            first=chi
            current=float(calc_dihedral(*(Vector(c) for c in coords[first:first+4])))
            #rotate about central bond
            theta=np.deg2rad(target)-current
            origin=coords[first+2].copy()
            axis=coords[first+2]-coords[first+1];axis/=np.linalg.norm(axis)
            v=coords[first+3:]-origin
            coords[first+3:]=origin+v*np.cos(theta)+np.cross(axis,v)*np.sin(theta)+np.outer(v@axis,axis)*(1-np.cos(theta))
            actual=float(calc_dihedral(*(Vector(c) for c in coords[first:first+4])))
            assert abs(np.arctan2(np.sin(actual-np.deg2rad(target)),np.cos(actual-np.deg2rad(target))))<1e-5
        d=cdist(coords[3:],others)
        penalty=float(np.square(np.maximum(limits-d,0)).sum())
        displacement=float(np.square(coords-original).sum())
        key=(penalty,displacement)
        if best is None or key<best[0]:best=(key,coords,targets,float(d.min()))
    key,coords,targets,minimum=best
    if minimum<2.0:
        raise RuntimeError(f'No acceptable rotamer for {chain.id}:240; closest atom {minimum:.3f} Å')
    for n,c in zip(names[3:],coords[3:]):residue[n].coord=c
    report['changes'].append({'residue':chain.id+':240','moved_atoms':names[3:],'chi_degrees':targets,
        'minimum_distance_to_other_residue_atoms_A':minimum,'overlap_penalty':key[0],
        'original_NZ_to_same_chain_W297_O_A':float(np.linalg.norm(original[-1]-chain[297]['O'].coord)),
        'new_NZ_to_same_chain_W297_O_A':float(np.linalg.norm(coords[-1]-chain[297]['O'].coord))})
output=HERE/'repa_two_chain_model_1_tail_rotamers.pdb'
io=PDBIO();io.set_structure(model);io.save(str(output))
#verify all other atoms unchanged
check=PDBParser(QUIET=True).get_structure('check',output)[0]
raw=PDBParser(QUIET=True).get_structure('raw',source)[0]
changed=[]
for chain in raw:
    for residue in chain:
        for atom in residue:
            delta=np.linalg.norm(atom.coord-check[chain.id][residue.id][atom.name].coord)
            if delta>0.002:
                assert residue.id[1]==240 and atom.name in ['CG','CD','CE','NZ']
                changed.append(f'{chain.id}:{residue.id[1]}:{atom.name}')
report['verified_changed_atoms']=changed
assert len(changed)==8
(HERE/'tail_rotamer_repair.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report['changes'],indent=2))
