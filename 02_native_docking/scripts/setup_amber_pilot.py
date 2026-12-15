#!/usr/bin/env python3
"""Create an isolated 100-compound RepA E83 execution pilot; never edit config.yaml."""
import argparse
from copy import deepcopy
import csv
import json
from pathlib import Path
import random

import yaml
from amber_workflow import validate_pdb, canonical_name, load_settings
from run_amber_ensemble import portable_config, digest, write_if_changed

ROOT = Path(__file__).resolve().parents[1]
AA = dict(zip('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split(),
              'ARNDCQEGHILKMFPSTWYV'))


def setup(root=ROOT):
    root = Path(root).resolve()
    directory = root/'results/pilots/repa_e83_100'
    config = yaml.safe_load((root/'config.yaml').read_text())
    config = portable_config(config, root)
    protein = config['proteins']['RepA']
    pocket = deepcopy(protein['pockets']['e83_single'])
    source = Path(pocket['receptor_pdb'])
    groups = validate_pdb(source)
    sequence = ''.join(AA[canonical_name(row['name'])] for row in groups)
    if sequence != protein['sequence'] or {r['key'][0] for r in groups} != {'A'}:
        raise ValueError('Pilot receptor must match the complete single-chain RepA sequence')
    # Fixed model assumptions for this execution test: protein only, free termini,
    # standard Amber protonation, reduced CYS; no structural cofactors supplied.
    cysteines = [r for r in groups if r['name'] == 'CYS']
    for i, left in enumerate(cysteines):
        for right in cysteines[i+1:]:
            if 'SG' not in left['atoms'] or 'SG' not in right['atoms']:
                raise ValueError('Missing cysteine sulfur; review the pilot receptor')
            if sum((left['atoms']['SG']-right['atoms']['SG'])**2) < 3.0**2:
                raise ValueError('Possible disulfide requires explicit preparation review')
    dataset = root/'data/benchmark_repe_1000.csv'
    with dataset.open() as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    if len(rows) < 100 or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Pilot source must have at least 100 unique compound IDs')
    rows = random.Random(20261022).sample(rows, 100)
    directory.mkdir(parents=True, exist_ok=True)
    from io import StringIO
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=['id','smiles'])
    writer.writeheader(); writer.writerows({'id':r['id'],'smiles':r['smiles']} for r in rows)
    compounds = directory/'compounds.csv'
    write_if_changed(compounds, buffer.getvalue())
    name = 'e83_single_pilot100'
    protein['pockets'][name] = pocket
    config.update(active_protein='RepA', active_receptor_state='monomer', active_pocket=name,
                  compounds_csv=str(compounds))
    config.setdefault('boltz',{}).update(max_compounds=2, diffusion_samples=2)
    config['boltz'].pop('preselected_hits_csv',None)
    config.setdefault('amber_rescore',{}).update(enabled=True, max_compounds=2, pose_engine='vina')
    screen_path = directory/'screen.yaml'
    settings_path = directory/'amber.yaml'
    config['amber_rescore']['settings_file'] = str(settings_path)
    settings = yaml.safe_load((root/'amber/config.yaml').read_text())
    settings.update(screen_config=str(screen_path), preparation_reviewed=True,
                    replicates=1, conformers_per_pocket=2, heat_ps=100,
                    equilibrate_ps=100, production_ns=0.2, save_interval_ps=10,
                    md_engine='pmemd.cuda', complexes_csv=None, seed=20261022)
    write_if_changed(screen_path,yaml.safe_dump(config,sort_keys=False))
    write_if_changed(settings_path,yaml.safe_dump(settings,sort_keys=False))
    load_settings(settings_path)
    review = {'purpose':'Execution pilot only; not converged MD or a final scientific ranking',
              'receptor':str(source), 'receptor_sha256':digest(source), 'residues':len(groups),
              'sequence_matches_native':True, 'backbone_continuity_checked':True,
              'assumptions':['Protein-only predicted model; no DNA/cofactors/waters supplied',
                             'Free termini and standard Amber protonation; no pH optimization',
                             'Reduced cysteines; no SG pair within 3 A',
                             'ff19SB/OPC, neutralizing ions; 1 replicate; short MD'],
              'source_dataset':str(dataset), 'source_sha256':digest(dataset),
              'selection_seed':20261022, 'molecules':100,
              'md_candidates_per_receptor_conformer':2,
              'boltz_total_molecules':2,'boltz_predicted_conformers_per_molecule':2}
    write_if_changed(directory/'pilot_provenance.json',json.dumps(review,indent=2)+'\n')
    print(f'Pilot config: {screen_path}\nPilot protocol: {settings_path}',flush=True)
    return screen_path, settings_path


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    setup()
