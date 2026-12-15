#!/usr/bin/env python3
"""Generate fixed-crystal-core MODELLER inputs for RepE monomer and/or dimer."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import yaml
from repe_structure import AA, atom_map, required_atoms, read_pdb

REPO = Path(__file__).resolve().parents[1]
SOURCES = {'monomer':('data/1rep_protein_only.pdb',['C']),
           'dimer':('data/2z9o_completed_sidechains.pdb',['A','B'])}


def ranges(numbers):
    result=[]
    for number in sorted(numbers):
        if result and number==result[-1][1]+1:
            result[-1][1]=number
        else:
            result.append([number,number])
    return result


def prepare(directory, forms=('monomer','dimer'), repository=REPO):
    repository=Path(repository).resolve()
    native=yaml.safe_load((repository/'config.yaml').read_text())['proteins']['RepE']['sequence']
    if len(native)!=251 or set(native)-set(AA.values()) or native[117]!='R':
        raise ValueError('Expected the configured 251-residue native RepE sequence with R118')
    if not forms or len(set(forms))!=len(forms) or set(forms)-set(SOURCES):
        raise ValueError('Choose monomer and/or dimer once each')
    payloads=[]
    for form in forms:
        relative,chains=SOURCES[form]
        source=repository/relative
        rows=read_pdb(source)
        if list(dict.fromkeys(r['chain'] for r in rows))!=chains:
            raise ValueError('Unexpected chains in RepE template')
        sequence=native[:117]+'P'+native[118:] if form=='monomer' else native
        sequences={chain:sequence for chain in chains}
        observed={(r['chain'],r['number']):r for r in rows}
        for (chain,number),row in observed.items():
            if not 1<=number<=251 or AA[row['name']]!=sequences[chain][number-1]:
                raise ValueError(f'Unexpected template sequence at {chain}:{number}')
        missing={chain:[i for i in range(1,252) if (chain,i) not in observed] for chain in chains}
        extra_atoms=[]
        for row in rows:
            extra_atoms.extend([[row['chain'],row['number'],name] for name in sorted(required_atoms(row['name'])-set(row['atoms']))])
        gapped=[''.join(AA[observed[(chain,i)]['name']] if (chain,i) in observed else '-' for i in range(1,252)) for chain in chains]
        start=min(r['number'] for r in rows if r['chain']==chains[0])
        end=max(r['number'] for r in rows if r['chain']==chains[-1])
        alignment=(f'>P1;template\nstructureX:template:{start}:{chains[0]}:{end}:{chains[-1]}::::\n'+
                   '/'.join(gapped)+'*\n>P1;completed\nsequence:::::::::\n'+
                   '/'.join(sequences[chain] for chain in chains)+'*\n')
        boxes={row['name']:{'center':row['center'],'size':row['size']} for row in
               json.loads((repository/'PyMol/pocket_manifest.json').read_text()) if row['protein']=='RepE' and row['state']==form}
        payload={'form':form,'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                 'sequences':sequences,'chains':chains,'missing_residues':missing,
                 'loop_regions':[[chain,a,b] for chain in chains for a,b in ranges(missing[chain])],
                 'additional_atoms_to_build':extra_atoms,'pocket_boxes':boxes,
                 'mutation_policy':'Preserve crystallographic R118P' if form=='monomer' else 'Preserve native R118 in both chains',
                 'fixed_atoms':'All experimentally/template-resolved heavy atoms; only absent residues/atoms may move',
                 'status':'inputs_prepared_not_modeled','approved_for_production_MD':False}
        payloads.append((form,source,alignment,payload))
    directory=Path(directory).resolve()
    directory.mkdir(parents=True,exist_ok=False)
    for form,source,alignment,payload in payloads:
        out=directory/form;out.mkdir()
        shutil.copy2(source,out/'template.pdb')
        (out/'alignment.ali').write_text(alignment)
        (out/'repair_inputs.json').write_text(json.dumps(payload,indent=2)+'\n')
        print(f"{form}: {sum(map(len,payload['missing_residues'].values()))} missing residues, "
              f"{len(payload['additional_atoms_to_build'])} additional heavy atoms; {out}")
    return directory


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True)
    parser.add_argument('--form',choices=['monomer','dimer','both'],default='both')
    args=parser.parse_args()
    prepare(args.out,('monomer','dimer') if args.form=='both' else (args.form,))
