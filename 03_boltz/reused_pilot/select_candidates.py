"""Prepare reviewable alternative follow-up cohorts without changing the screen."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'repa_gnina_similarity_20261108/results'
RAW=Path('/Users/sam/Downloads/RepA_early_GNINA_20261108')
NAMES={'E83':'RepA_e83_single','Dimer':'RepA_r43_n99_e115_dimer'}
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:list(csv.DictReader(p.open()))


def select(rows,energy,cnn,mode,count):
    if mode not in ('energy','cnn','balanced') or count<1:raise ValueError('Invalid selection')
    order=sorted(rows,key=lambda r:int(r['energy_rank' if mode=='energy' else 'cnn_rank']))
    if mode!='balanced':return [dict(r,selection_reason=mode+'_rank') for r in order[:count]]
    # Balanced is an explicit alternative, not silently substituted for pure ranks.
    selected=[];seen=set();families=set()
    for label,ranked,maximum in [('energy',energy,(count+1)//2),('cnn',cnn,count//2)]:
        added=0
        for r in ranked:
            if r['id'] in seen or r['joint_family'] in families:continue
            selected.append(dict(r,selection_reason=label+'_rank_with_distinct_joint_family'))
            seen.add(r['id']);families.add(r['joint_family']);added+=1
            if added==maximum:break
    if len(selected)!=count:raise ValueError('Insufficient diverse candidates in the available top lists')
    return selected


def build(mode,count,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Use an empty selection output directory')
    selected=[];sources={};provenance=json.loads((SOURCE/'analysis_manifest.json').read_text())
    for pocket,name in NAMES.items():
        path=SOURCE/(pocket+'_early10000_scoring_context.csv');rows=read(path)
        energy=read(SOURCE/(pocket+'_energy_top1000_similarity.csv'))
        cnn=read(SOURCE/(pocket+'_cnn_top1000_similarity.csv'))
        for p in [path,SOURCE/(pocket+'_energy_top1000_similarity.csv'),SOURCE/(pocket+'_cnn_top1000_similarity.csv')]:sources[str(p)]=sha(p)
        raw=RAW/(name+'_EARLY_GNINA.csv')
        expected=provenance['sources_sha256'][str(raw)]
        if raw.exists() and sha(raw)!=expected:raise ValueError('Original downloaded cohort changed')
        for rank,r in enumerate(select(rows,energy,cnn,mode,count),1):
            selected.append({**r,'parent':name,'pilot_order_within_pocket':rank,'source_csv_name':raw.name,'source_csv_sha256':expected})
    assert len(selected)==count*2 and len({(r['parent'],r['id']) for r in selected})==len(selected)
    fields=list(dict.fromkeys(k for r in selected for k in r))
    with (out/'selected.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(selected)
    decision={'status':'REVIEWABLE_SELECTION_NOT_SUBMITTED','ranking':mode,'count_per_pocket':count,
        'pocket_entries':len(selected),'unique_chemical_ids':len({r['id'] for r in selected}),
        'scope':'Early completed GNINA cohort; not final full-screen top ranks',
        'sources_sha256':sources,'selection_sha256':sha(out/'selected.csv'),
        'ties':'Original score ranks order ties by compound ID',
        'balanced_policy':'Half energy / half CNN affinity, greedily different joint Butina families; no claim of pairwise dissimilarity',
        'selection':selected}
    (out/'selection.json').write_text(json.dumps(decision,indent=2)+'\n')
    print(json.dumps({k:decision[k] for k in ['status','ranking','count_per_pocket','pocket_entries','unique_chemical_ids']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['energy','cnn','balanced'],required=True)
    p.add_argument('--count',type=int,default=10);p.add_argument('--out',required=True);a=p.parse_args();build(a.mode,a.count,a.out)
