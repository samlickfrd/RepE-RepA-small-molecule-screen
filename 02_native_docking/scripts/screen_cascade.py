"""Rank successful Vina results and record the exact GNINA input population."""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from screen_config import load_compounds_csv


def successful(rows):
    good=[]
    for row in rows:
        if row.get('status')!='docked':continue
        try:value=float(row['affinity'])
        except (TypeError,ValueError,KeyError):continue
        if math.isfinite(value):good.append(row)
    return good


def select_vina_fraction(vina_csv, compounds_csv, output, percent=10):
    percent=float(percent)
    if not math.isfinite(percent) or not 0<percent<=100:
        raise ValueError('GNINA percentage must be greater than zero and at most 100')
    compounds=load_compounds_csv(compounds_csv)
    with Path(vina_csv).open() as handle:rows=list(csv.DictReader(handle))
    ids=[row['id'] for row in rows]
    if len(set(ids))!=len(ids) or set(ids)!=set(compounds):
        raise ValueError('Vina result IDs must match this complete input library exactly')
    ranked=sorted(successful(rows),key=lambda r:(float(r['affinity']),r['id']))
    if rows and not ranked:
        raise ValueError('No successful finite Vina docking scores; inspect failures before selecting GNINA inputs')
    selected=ranked[:math.ceil(len(ranked)*percent/100)]
    target=Path(output);target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=['id','smiles','vina_affinity','vina_rank'])
        writer.writeheader()
        for rank,row in enumerate(selected,1):
            writer.writerow({'id':row['id'],'smiles':compounds[row['id']],
                             'vina_affinity':row['affinity'],'vina_rank':rank})
    info={'vina_rows':len(rows),'vina_successful':len(ranked),'gnina_selected':len(selected),
          'top_percent':percent,'denominator':'successful Vina dockings with finite affinity',
          'selection':'ceil(success_count * percent / 100); lowest Vina affinity first; ID breaks ties',
          'vina_sha256':hashlib.sha256(Path(vina_csv).read_bytes()).hexdigest(),
          'compounds_sha256':hashlib.sha256(Path(compounds_csv).read_bytes()).hexdigest(),
          'selected_sha256':hashlib.sha256(target.read_bytes()).hexdigest()}
    target.with_suffix('.selection.json').write_text(json.dumps(info,indent=2)+'\n')
    return info


def docking_summary(vina_csv, gnina_csv, output, target=None, receptor_md=False):
    with Path(vina_csv).open() as f:vina=list(csv.DictReader(f))
    with Path(gnina_csv).open() as f:gnina=list(csv.DictReader(f))
    result={'target':target,'terminal_stage':'gnina','MD_executed':bool(receptor_md),'receptor_MD_executed':bool(receptor_md),
            'complex_MD_executed':False,'Boltz_executed':False,
            'vina_attempted':len(vina),'vina_successful':len(successful(vina)),
            'gnina_attempted':len(gnina),'gnina_successful':len(successful(gnina)),
            'vina_status_counts':dict(Counter(row.get('status') for row in vina)),
            'gnina_status_counts':dict(Counter(row.get('status') for row in gnina))}
    result['status']='completed' if result['gnina_successful'] else 'no_successful_gnina_dockings'
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    Path(output).write_text(json.dumps(result,indent=2)+'\n')
    if vina and not result['vina_successful']:raise ValueError('All Vina dockings failed')
    if gnina and not result['gnina_successful']:raise ValueError('All GNINA dockings failed')
    return result
