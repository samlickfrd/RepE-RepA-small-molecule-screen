"""Additional geometry checks."""
import json
from itertools import combinations
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from Bio.PDB import PDBParser, Superimposer
from Bio.SeqUtils import seq1
from scipy.spatial.distance import cdist

OUT=ROOT/'assessment'
models={p.stem:PDBParser(QUIET=True).get_structure(p.stem,p)[0]
        for p in (ROOT/'receptors').glob('*.pdb')}
reference=''.join((ROOT/'data/repA_pSC101_reference.fasta').read_text().splitlines()[1:])
confidence={name:json.loads((OUT/(name+'_residue_confidence.json')).read_text()) for name in models}
for name,model in models.items():
    for chain in model:
        assert ''.join(seq1(r.resname) for r in chain)==reference, (name,chain.id)

def coordinates(chain, ids):
    return np.array([chain[i]['CA'].coord for i in ids])

def fit(fixed,moving,ids):
    sup=Superimposer()
    sup.set_atoms([fixed[i]['CA'] for i in ids],[moving[i]['CA'] for i in ids])
    rot,trans=sup.rotran
    delta=np.linalg.norm(coordinates(moving,range(1,317))@rot+trans-coordinates(fixed,range(1,317)),axis=1)
    return sup.rms,delta,rot,trans

windows={'N_terminal_11_120':range(11,121),'central_133_225':range(133,226),'C_terminal_250_316':range(250,317)}
comparisons=[]
for mono_name in sorted(n for n in models if 'single' in n):
    for dimer_name in sorted(n for n in models if 'two' in n):
        for chain in models[dimer_name]:
            for label,window in windows.items():
                ids=[i for i in window if confidence[mono_name]['A:'+str(i)]>=70 and confidence[dimer_name][chain.id+':'+str(i)]>=70]
                rms,delta,_,_=fit(models[mono_name]['A'],chain,ids)
                comparisons.append({'single_chain_model':mono_name,'two_chain_model':dimer_name,'chain':chain.id,
                    'fit_window':label,'fit_residue_count':len(ids),'fit_CA_RMSD_A':round(rms,3),
                    'median_CA_displacement_A_by_window':{k:round(float(np.median(delta[np.array(list(v))-1])),3) for k,v in windows.items()},
                    'per_residue_CA_displacement_A':delta.round(3).tolist()})
(OUT/'single_vs_two_chain_geometry.json').write_text(json.dumps(comparisons,indent=2)+'\n')

summaries=json.loads((OUT/'model_confidence.json').read_text())
common=set.intersection(*(set(s['interface_residues_4_5A']) for s in summaries if s['state']=='two_chain'))
pae_windows={}
for name in models:
    state='single_chain' if 'single' in name else 'two_chain'
    folder=ROOT/'predictions'/('boltz_results_repa_'+state)/'predictions'/('repa_'+state)
    pae=np.load(folder/('pae_'+name+'.npz'))['pae']
    entries={}
    for k,window in windows.items():
        ids=np.array(list(window))-1
        entries[k]={'within_A_median_PAE_A':round(float(np.median(pae[np.ix_(ids,ids)])),3)}
        if state=='two_chain':
            entries[k]['across_chains_median_PAE_A']=round(float(np.median(np.concatenate([pae[np.ix_(ids,ids+316)].ravel(),pae[np.ix_(ids+316,ids)].ravel()]))),3)
    pae_windows[name]=entries
(OUT/'geometry_checks.json').write_text(json.dumps({'sequence_verified_all_chains':True,
    'common_interface_residues_4_5A_all_samples':sorted(common),
    'PAE_by_analysis_window':pae_windows},indent=2)+'\n')

#rank reproducability
pockets=json.loads((OUT/'pockets.json').read_text())
def swap(lining):
    return {('B' if k.startswith('A:') else 'A')+':'+k.split(':')[1] for k in lining}
def jac(a,b): return len(a&b)/len(a|b) if a|b else 0
for p in pockets:
    src=set(p['lining_residues_5A']);matches={}
    for name in models:
        if name==p['model']:continue
        state='single_chain' if 'single' in name else 'two_chain'
        if state!=p['state']:continue
        options=[]
        for other in pockets:
            if other['model']!=name:continue
            target=set(other['lining_residues_5A'])
            overlap=max(jac(src,target),jac(src,swap(target))) if state=='two_chain' else jac(src,target)
            options.append((overlap,other))
        best,other=max(options,key=lambda pair:pair[0])
        matches[name]={'pocket':other['pocket'],'lining_Jaccard_best_chain_assignment':round(best,3),'druggability_score':other['druggability_score']}
    p['matching_cavities_allowing_chain_swap']=matches
    p['common_dimer_interface_overlap_residues']=sorted(src&common)
(OUT/'pockets_refined.json').write_text(json.dumps(pockets,indent=2)+'\n')

fig,axes=plt.subplots(2,2,figsize=(12,8))
colors=plt.cm.tab10.colors
for j,state in enumerate(['single_chain','two_chain']):
    ax=axes[0,j]
    for idx,name in enumerate(sorted(n for n in models if state in n)):
        for chain in models[name]:
            ax.plot(range(1,317),[confidence[name][chain.id+':'+str(i)] for i in range(1,317)],
                    color=colors[idx],lw=1.1,alpha=.9 if chain.id=='A' else .45,
                    label=f'sample {idx}, chain {chain.id}')
    ax.axhline(70,color='grey',ls='--',lw=.8)
    ax.set(title=state.replace('_',' ')+' confidence',xlabel='RepA residue',ylabel='pLDDT (0–100)',ylim=(0,101))
    ax.legend(fontsize=7,ncol=2)
ax=axes[1,0]
for n in range(3):
    name='repa_two_chain_model_'+str(n)
    chain=models[name]['A']
    ids=[i for i in range(11,121) if confidence['repa_single_chain_model_0']['A:'+str(i)]>=70 and confidence[name]['A:'+str(i)]>=70]
    rms,delta,_,_=fit(models['repa_single_chain_model_0']['A'],chain,ids)
    ax.plot(range(1,317),delta,lw=1,label=f'two-chain sample {n}, A')
ax.set(title='Displacement after fitting N-terminal window',xlabel='RepA residue',ylabel='Cα displacement (Å)')
ax.legend(fontsize=8)
ax=axes[1,1]
for n in range(3):
    s=next(s for s in summaries if s['model']=='repa_two_chain_model_'+str(n))
    ids=[int(k.split(':')[1]) for k in s['interface_residues_4_5A'] if k.startswith('A:')]
    ax.scatter(ids,[n]*len(ids),marker='|',s=120,label=f'sample {n}')
ax.set(title='Interchain contacts within 4.5 Å (chain A)',xlabel='RepA residue',yticks=[0,1,2],ylabel='Two-chain sample',ylim=(-.5,2.5))
for a in axes.flat:
    for pos in [43,46,78,83,93,99,102,115]:a.axvline(pos,color='grey',alpha=.12,lw=.6)
fig.tight_layout();fig.savefig(OUT/'repa_model_assessment.png',dpi=170);plt.close(fig)
print('Verified sequence in every chain; wrote geometry comparisons, pocket matches, and assessment plot.')
for row in comparisons:
    if row['single_chain_model'].endswith('_0') and row['chain']=='A':
        print(row['two_chain_model'],row['fit_window'],row['fit_CA_RMSD_A'],row['median_CA_displacement_A_by_window'])
print('Common interface residues per chain:',len(common)//2)
