"""Protein-frame comparisons preserve ligand placement; ligands are never independently fitted."""
import json
from pathlib import Path
import numpy as np
from rdkit import Chem


def atoms(path):
    values=[]
    for line in Path(path).read_text().splitlines():
        if not line.startswith('ATOM  ') or line[16] not in (' ','A'):continue
        if line[76:78].strip()=='H' or line[12:16].strip().startswith('H'):continue
        values.append((line,(line[21],line[22:27],line[12:16].strip()),np.array([float(line[30:38]),float(line[38:46]),float(line[46:54])])))
    return values


def fit(mobile,reference):
    a=np.asarray(mobile);b=np.asarray(reference)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=3 or len(a)<3:raise ValueError('Mismatched protein fit')
    x=a-a.mean(axis=0);y=b-b.mean(axis=0);u,_,vt=np.linalg.svd(x.T@y)
    q=np.eye(3);q[-1,-1]=np.linalg.det(u@vt);rot=u@q@vt;shift=b.mean(axis=0)-a.mean(axis=0)@rot
    return rot,shift,float(np.sqrt(np.mean(np.sum((a@rot+shift-b)**2,axis=1))))


def transform_pdb(source,destination,rot,shift):
    lines=[]
    for line in Path(source).read_text().splitlines():
        if line.startswith(('ATOM  ','HETATM')):
            xyz=np.array([float(line[30:38]),float(line[38:46]),float(line[46:54])])@rot+shift
            line=line[:30]+''.join(f'{v:8.3f}' for v in xyz)+line[54:]
        lines.append(line)
    Path(destination).write_text('\n'.join(lines)+'\n')


def align_receptors(receptors,out):
    out=Path(out);out.mkdir(exist_ok=True);reference=atoms(receptors[0])
    ref={key:xyz for _,key,xyz in reference if key[2]=='CA'};result=[]
    for receptor in receptors:
        ca={key:xyz for _,key,xyz in atoms(receptor) if key[2]=='CA'}
        if set(ca)!=set(ref):raise ValueError('Conformer chain/residue identities differ')
        keys=sorted(ref);rot,shift,rmsd=fit([ca[k] for k in keys],[ref[k] for k in keys])
        destination=out/Path(receptor).name;transform_pdb(receptor,destination,rot,shift)
        result.append({'source':str(receptor),'aligned':str(destination),'rotation':rot.tolist(),'translation':shift.tolist(),'protein_ca_rmsd_A':rmsd})
    return result


def inspect_pose(receptor,ligand,center,size):
    protein=atoms(receptor);mol=Chem.SDMolSupplier(str(ligand),removeHs=False)[0]
    if mol is None or not mol.GetConformer().Is3D():raise ValueError('Expected an actual 3D ligand pose')
    xyz=np.asarray(mol.GetConformer().GetPositions());heavy=xyz[[a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum()>1]]
    p=np.array([x[2] for x in protein]);dist=np.linalg.norm(p[:,None,:]-heavy[None,:,:],axis=2)
    residues=sorted({x[1][0]+':'+x[1][1].strip() for x,d in zip(protein,dist.min(axis=1)) if d<=4.0})
    inside=np.all(np.abs(heavy-np.asarray(center))<=np.asarray(size)/2,axis=1)
    return {'minimum_protein_ligand_heavy_atom_distance_A':float(dist.min()),
        'heavy_atom_pairs_below_1_5A':int(np.sum(dist<1.5)),
        'heavy_atom_pairs_below_2A':int(np.sum(dist<2.0)),
        'ligand_heavy_atom_fraction_inside_box':float(inside.mean()),'contact_residues_within_4A':';'.join(residues),
        'ligand_centroid_distance_from_box_center_A':float(np.linalg.norm(heavy.mean(axis=0)-center))}


def transform_ligand(source,destination,rot,shift):
    mol=Chem.SDMolSupplier(str(source),removeHs=False)[0]
    xyz=np.asarray(mol.GetConformer().GetPositions())@rot+shift
    for i,position in enumerate(xyz):mol.GetConformer().SetAtomPosition(i,position.tolist())
    with Chem.SDWriter(str(destination)) as writer:writer.write(mol)
    return mol


def ligand_rmsd_in_protein_frame(first,second):
    a=Chem.RemoveHs(first);b=Chem.RemoveHs(second)
    if Chem.MolToSmiles(a,isomericSmiles=True)!=Chem.MolToSmiles(b,isomericSmiles=True):raise ValueError('Pose chemistry differs')
    matches=b.GetSubstructMatches(a,uniquify=False,useChirality=True,maxMatches=1001)
    if not matches or len(matches)>1000:raise ValueError('Ambiguous/excessive symmetry mapping')
    x=np.asarray(a.GetConformer().GetPositions());y=np.asarray(b.GetConformer().GetPositions())
    return min(float(np.sqrt(np.mean(np.sum((x-y[list(match)])**2,axis=1)))) for match in matches)
