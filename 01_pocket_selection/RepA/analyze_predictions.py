#!/usr/bin/env python3
"""Inspect RepA."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from Bio.PDB import MMCIFParser, PDBIO, Select, Superimposer
from scipy.spatial.distance import cdist


class ProteinOnly(Select):
    def accept_residue(self,residue):
        return residue.id[0]==' ' and 'CA' in residue
    def accept_atom(self,atom):
        return atom.element not in ('H','D') and atom.altloc in (' ','A')


def heavy(residues):
    return [a for r in residues for a in r if a.element not in ('H','D')]


def xyz(atoms):
    return np.array([a.coord for a in atoms]).reshape(-1,3)


def spheres(path):
    return np.array([[float(line[30:38]),float(line[38:46]),float(line[46:54])]
                     for line in path.read_text().splitlines() if line.startswith(('ATOM  ','HETATM'))])


def jaccard(a,b):
    return len(a&b)/len(a|b) if a|b else None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fpocket',default='/opt/anaconda3/bin/fpocket')
    args=parser.parse_args()
    out=ROOT/'assessment';out.mkdir(exist_ok=True)
    receptors=ROOT/'receptors';receptors.mkdir(exist_ok=True)
    summaries=[];all_pockets=[];interfaces={};structures={}
    for state in ('single_chain','two_chain'):
        directory=ROOT/'predictions'/('boltz_results_repa_'+state)/'predictions'/('repa_'+state)
        for path in sorted(directory.glob('*_model_*.cif')):
            model=MMCIFParser(QUIET=True).get_structure(path.stem,path)[0]
            structures[path.stem]=model
            residues=[r for r in model.get_residues() if r.id[0]==' ' and 'CA' in r]
            chains=[c for c in model if any('CA' in r for r in c)]
            assert len(chains)==(1 if state=='single_chain' else 2)
            assert all(len([r for r in c if 'CA' in r])==316 for c in chains)
            rank=int(re.search(r'_model_(\d+)',path.stem).group(1))
            confidence=json.loads((directory/('confidence_'+path.stem+'.json')).read_text())
            plddt=np.load(directory/('plddt_'+path.stem+'.npz'))['plddt'].reshape(-1)
            if plddt.max()<=1.01:plddt=plddt*100
            assert len(plddt)==len(residues)
            per_res={f'{r.parent.id}:{r.id[1]}':float(v) for r,v in zip(residues,plddt)}
            (out/(path.stem+'_residue_confidence.json')).write_text(json.dumps(per_res,indent=2)+'\n')
            interface=set();min_partner=None
            if len(chains)==2:
                left=heavy([r for r in chains[0] if 'CA' in r]);right=heavy([r for r in chains[1] if 'CA' in r])
                distance=cdist(xyz(left),xyz(right));min_partner=float(distance.min())
                interface.update(f'{a.parent.parent.id}:{a.parent.id[1]}' for i,a in enumerate(left) if distance[i].min()<=4.5)
                interface.update(f'{a.parent.parent.id}:{a.parent.id[1]}' for i,a in enumerate(right) if distance[:,i].min()<=4.5)
                interfaces[path.stem]=interface
            summary={'model':path.stem,'state':state,'rank':rank,'confidence':confidence,
                     'mean_residue_plddt_0_100':round(float(plddt.mean()),2),
                     'fraction_residues_plddt_below_70':round(float((plddt<70).mean()),3),
                     'interface_residues_4_5A':sorted(interface),
                     'min_interchain_atom_distance_A':round(min_partner,3) if min_partner is not None else None}
            pae_path=directory/('pae_'+path.stem+'.npz')
            if pae_path.exists():
                pae=np.load(pae_path)['pae']
                if len(chains)==2:
                    cross=np.concatenate([pae[:316,316:].ravel(),pae[316:,:316].ravel()])
                    summary['median_interchain_PAE_A']=round(float(np.median(cross)),2)
                fig,ax=plt.subplots(figsize=(6,5));im=ax.imshow(pae,vmin=0,vmax=30,cmap='viridis_r')
                ax.set(title=path.stem+' — predicted aligned error',xlabel='Residue/token',ylabel='Aligned residue/token')
                if len(chains)==2:ax.axvline(315.5,color='white',lw=.8);ax.axhline(315.5,color='white',lw=.8)
                fig.colorbar(im,ax=ax,label='PAE (Å)');fig.tight_layout();fig.savefig(out/(path.stem+'_pae.png'),dpi=150);plt.close(fig)
            io=PDBIO();io.set_structure(model);pdb=receptors/(path.stem+'.pdb');io.save(str(pdb),ProteinOnly())
            log=subprocess.run([args.fpocket,'-f',str(pdb)],capture_output=True,text=True)
            (out/(path.stem+'_fpocket.log')).write_text(log.stdout+log.stderr)
            info=pdb.with_name(pdb.stem+'_out')/(pdb.stem+'_info.txt')
            if log.returncode or not info.exists():
                summary['pocket_detection_error']='No usable fpocket output; inspect log.'
                summaries.append(summary);continue
            atoms=heavy(residues);atom_xyz=xyz(atoms)
            chunks=re.split(r'Pocket\s+(\d+)\s*:',info.read_text())
            for i in range(1,len(chunks),2):
                number=int(chunks[i]);metrics={}
                for line in chunks[i+1].splitlines():
                    if ':' in line:
                        key,value=line.split(':',1)
                        try:metrics[key.strip()]=float(value.strip())
                        except ValueError:pass
                sphere_path=info.parent/'pockets'/f'pocket{number}_vert.pqr'
                cloud=spheres(sphere_path);dist=cdist(atom_xyz,cloud).min(1)
                lining={f'{a.parent.parent.id}:{a.parent.id[1]}' for j,a in enumerate(atoms) if dist[j]<=5}
                lining_plddt=np.array([per_res[k] for k in lining]);center=cloud.mean(0)
                all_pockets.append({'model':path.stem,'state':state,'pocket':number,
                    'score':metrics.get('Score'),'druggability_score':metrics.get('Druggability Score'),
                    'volume_A3':metrics.get('Volume'),'n_spheres':len(cloud),
                    'sphere_center_A':center.round(3).tolist(),
                    'suggested_box_size_A':(np.maximum(np.ptp(cloud,axis=0)+8,16)).round(1).tolist(),
                    'lining_residues_5A':sorted(lining),'mean_lining_plddt_0_100':round(float(lining_plddt.mean()),2),
                    'fraction_lining_plddt_below_70':round(float((lining_plddt<70).mean()),3),
                    'interface_overlap_residues':sorted(lining&interface),
                    'study_positions_in_lining':sorted(k for k in lining if int(k.split(':')[1]) in [43,46,78,83,93,99,102,115]),
                    'sphere_file':str(sphere_path.relative_to(ROOT)),
                    'DNA_overlap_assessed':False})
            summaries.append(summary)
    if not summaries:
        raise SystemExit('No completed model coordinates found; prediction has not completed.')
    comparisons=[]
    for first,a in interfaces.items():
        for second,b in interfaces.items():
            if first<second:
                swapped={('B' if k.split(':')[0]=='A' else 'A')+':'+k.split(':')[1] for k in b}
                overlaps=[v for v in [jaccard(a,b),jaccard(a,swapped)] if v is not None]
                comparisons.append({'first':first,'second':second,
                    'interface_residue_Jaccard_best_homodimer_chain_assignment':max(overlaps) if overlaps else None})
    #record geometries
    for pocket in all_pockets:
        source=set(pocket['lining_residues_5A'])
        other_models=sorted({p['model'] for p in all_pockets if p['state']==pocket['state'] and p['model']!=pocket['model']})
        pocket['best_lining_overlap_in_other_models']={m:max(jaccard(source,set(p['lining_residues_5A'])) or 0
             for p in all_pockets if p['model']==m) for m in other_models}
    (out/'model_confidence.json').write_text(json.dumps(summaries,indent=2)+'\n')
    (out/'pockets.json').write_text(json.dumps(all_pockets,indent=2)+'\n')
    (out/'interface_consistency.json').write_text(json.dumps(comparisons,indent=2)+'\n')
    for s in summaries:print(s['model'],'pLDDT',s['mean_residue_plddt_0_100'],'pTM',s['confidence'].get('ptm'),'ipTM',s['confidence'].get('iptm'))
    print('Cavities detected:',len(all_pockets))


if __name__=='__main__':main()
