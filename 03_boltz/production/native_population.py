"""Native table normalization, copied unchanged from the verified cohort preparer."""
import csv,hashlib,math,re
from collections import Counter
from pathlib import Path
CONFS=('c00','c01','c02')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(1024**2),b''):h.update(block)
 return h.hexdigest()
def rows(p):
 with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def unique(data,label):
 indexed={r['id']:r for r in data}
 if len(indexed)!=len(data):raise ValueError('Duplicate IDs: '+label)
 return indexed
def source_files(root,parent):
    names=[Path('results')/parent/n for n in ['gnina_final_results.csv','gnina_input_hits.csv']]
    names += [Path('results')/(parent+'__'+c)/'gnina_final_results.csv' for c in CONFS]
    return {str(p):sha(root/p) for p in names}

def population(root,parent,library,exclusions):
    """Use all three successful conformer rows; pooled CNN follows energy only."""
    pooled=unique(rows(root/'results'/parent/'gnina_final_results.csv'),'pooled')
    hits=unique(rows(root/'results'/parent/'gnina_input_hits.csv'),'Vina shortlist')
    if set(pooled)!=set(hits):raise ValueError('Final GNINA and selected population differ')
    if set(pooled)&set(exclusions):raise ValueError('Reviewed excluded molecule entered GNINA')
    native={c:unique(rows(root/'results'/(parent+'__'+c)/'gnina_final_results.csv'),c) for c in CONFS}
    if any(set(t)!=set(pooled) for t in native.values()):raise ValueError('Conformer population differs')
    data=[];unscorable=[]
    for cid in sorted(pooled):
        if not re.fullmatch(r'iccb_[0-9]+',cid) or cid not in library:raise ValueError('Unknown or unsafe compound ID')
        if hits[cid]['smiles']!=library[cid]['smiles']:raise ValueError('Vina source chemistry differs')
        r={'id':cid,'smiles':library[cid]['smiles']};good=[]
        for c in CONFS:
            n=native[c][cid];r[c+'_status']=n['status']
            for key in ['affinity','cnn_affinity','cnn_pose_score']:
                value=float(n[key]) if n['status']=='docked' else None
                if value is not None and not math.isfinite(value):raise ValueError('Nonfinite successful GNINA score')
                r[c+'_'+key]=value
            if n['status']=='docked':good.append(c)
        p=pooled[cid]
        if not good:
            if p['status']=='docked':raise ValueError('Pooled success has no successful conformer')
            unscorable.append(cid);continue
        e=min(good,key=lambda c:(r[c+'_affinity'],c))
        n=min(good,key=lambda c:(-r[c+'_cnn_affinity'],c))
        if (p['status']!='docked' or p['best_conformer']!=parent+'__'+e or
                float(p['affinity'])!=r[e+'_affinity'] or int(p['successful_conformers'])!=len(good)):
            raise ValueError('Pooled energy/conformer coverage disagrees with native rows')
        for key in ['cnn_affinity','cnn_pose_score']:
            if float(p[key])!=r[e+'_'+key]:raise ValueError('Energy-winning pose CNN value differs')
        r.update(gnina_best_affinity=r[e+'_affinity'],energy_best_conformer=e,
                 best_cnn_affinity=r[n+'_cnn_affinity'],cnn_best_conformer=n,
                 successful_conformers=len(good))
        data.append(r)
    stats={'selected_for_GNINA':len(hits),'rankable_molecules':len(data),
           'unrankable_molecule_ids':unscorable,
           'conformer_status_counts':{c:dict(Counter(r['status'] for r in native[c].values())) for c in CONFS}}
    return data,stats

