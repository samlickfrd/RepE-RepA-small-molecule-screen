#!/usr/bin/env python3
"""Prepare unique screening IDs and traceable, salt-stripped molecular identities."""
import argparse
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
from rdkit import Chem,rdBase
from rdkit.Chem.SaltRemover import SaltRemover


def prepare(source, directory):
    source,directory=Path(source),Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    checksum=hashlib.sha256(source.read_bytes()).hexdigest()
    screen=directory/'compounds.csv'
    mapping=directory/'source_mapping.csv'
    report=directory/'library_summary.json'
    if any(p.exists() for p in (screen,mapping,report)):
        raise ValueError('Choose a fresh output directory; existing library artifacts are preserved')
    remover=SaltRemover()
    counts=Counter()
    originals=Counter()
    identities={}
    with source.open() as src,screen.open('w',newline='') as out,mapping.open('w',newline='') as provenance:
        reader=csv.DictReader(src)
        if not {'id','smiles'}<=set(reader.fieldnames or []):
            raise ValueError('Input must contain id and smiles columns')
        writer=csv.DictWriter(out,fieldnames=['id','smiles']);writer.writeheader()
        mapper=csv.DictWriter(provenance,fieldnames=['source_row','original_id','original_smiles','screen_id','screen_smiles','status','salt_stripped'])
        mapper.writeheader()
        for number,row in enumerate(reader,1):
            counts['source_rows']+=1
            originals[row['id']]+=1
            raw=row['smiles'].strip()
            status='invalid_smiles';clean='';name='';changed=False
            with rdBase.BlockLogs():mol=Chem.MolFromSmiles(raw) if raw else None
            if mol is not None and mol.GetNumAtoms():
                initial=Chem.MolToSmiles(Chem.RemoveHs(mol),isomericSmiles=True)
                mol=Chem.RemoveHs(remover.StripMol(mol,dontRemoveEverything=True))
                clean=Chem.MolToSmiles(mol,isomericSmiles=True)
                changed=initial!=clean
                if any(a.GetAtomicNum()==0 for a in mol.GetAtoms()):
                    status='requires_review_dummy_atoms'
                elif len(Chem.GetMolFrags(mol))!=1:
                    status='requires_review_multiple_fragments'
                elif clean in identities:
                    status='duplicate_molecule';name=identities[clean]
                else:
                    status='included';name=f'iccb_{number:07d}'
                    identities[clean]=name
                    writer.writerow({'id':name,'smiles':clean})
                    if Chem.AddHs(mol).GetNumAtoms()>128:counts['included_above_boltz_128_atom_gate']+=1
            counts[status]+=1
            counts['rows_salt_stripped']+=int(changed)
            mapper.writerow({'source_row':number,'original_id':row['id'],'original_smiles':row['smiles'],
                             'screen_id':name,'screen_smiles':clean,'status':status,'salt_stripped':changed})
            if number%25000==0:print(f'Validated {number:,} source rows; {counts["included"]:,} unique molecules',flush=True)
    result={'source':str(source.resolve()),'source_sha256':checksum,'rdkit_version':rdBase.rdkitVersion,'counts':dict(counts),
            'original_unique_ids':len(originals),'original_duplicate_id_rows':sum(n-1 for n in originals.values()),
            'screen_sha256':hashlib.sha256(screen.read_bytes()).hexdigest(),
            'policy':'Original row IDs preserved in mapping; screening ID uses source row. RDKit canonical isomeric SMILES after the existing SaltRemover policy; exact molecular duplicates merged with all source rows retained. No tautomer/protonation enumeration, property/PAINS filtering, or docking-score selection.',
            'large_molecules':'Kept for docking; >128 total atoms after H addition are counted, not silently excluded. Boltz atom gate remains active.',
            'status':'library_prepared_not_screened'}
    report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',default='data/iccb_compounds.csv')
    parser.add_argument('--out',required=True)
    args=parser.parse_args();prepare(args.source,args.out)
