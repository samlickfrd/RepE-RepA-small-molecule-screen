"""Freeze exact 1000-molecule cohorts for GNINA -> Boltz-2 -> AMBER."""
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone
from native_population import population, source_files, rows, unique, sha
from selection import select_molecules

HERE = Path(__file__).resolve().parent
BASE = Path('/n/scratch/users/s/sac2948')
OUT = Path.home()/'screen_boltz_first_names_20261211'
ROOTS = {'RepA_e83_single': 'repa_md3_20261023',
         'RepA_r43_n99_e115_dimer': 'repa_md3_20261023',
         'RepE_dimerization': 'repe_r118_md3_20261024',
         'RepE_dna_ntd_monomer': 'repe_other_monomer_md3_20261024',
         'RepE_linker_monomer': 'repe_other_monomer_md3_20261024',
         'RepE_linker_dimer_B': 'repe_dimer_linker_md3_20261025'}
COPIES = {'RepA_e83_single': 1, 'RepA_r43_n99_e115_dimer': 2,
          'RepE_dimerization': 2, 'RepE_dna_ntd_monomer': 1,
          'RepE_linker_monomer': 1, 'RepE_linker_dimer_B': 2}
PROTOCOL = {'model': 'boltz2', 'diffusion_samples': 3, 'seed': 20261109,
            'max_parallel_samples': 1, 'output_format': 'pdb',
            'templates': None, 'pocket_constraints': None,
            'affinity_policy': 'Request affinity when Boltz standardization preserves source chemistry (allowing resonance normalization) and the ligand is within its atom limit. Otherwise cofold the original source chemistry without affinity; retain every selected molecule.',
            'protein_sequence_policy': 'Native full-length sequence, as in the original Boltz pilot',
            'final_AMBER_pose_source': 'Validated Boltz-predicted complex; highest-confidence valid sample',
            'final_AMBER_method': 'Minimization plus single-structure MM/GBSA; no MD sampling'}


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def table(path, data):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    tmp.replace(path)


def task_identity(protein, copies, sequence, smiles):
    # Exact input identity. Do not merge stereoisomers, protonation states,
    # protein copy counts, or merely similar source SMILES.
    fields = {'protein': protein, 'copies': copies, 'sequence': sequence,
              'smiles': smiles, 'protocol': PROTOCOL}
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def verified_sources(base, home):
    reference = read(HERE/'reference.json')
    policy_file = base/'global_exclusion_277015_20261106/plan.json'
    if sha(policy_file) != reference['global_policy_sha256']:
        raise ValueError('Original global screen policy changed')
    policy = read(policy_file)
    config_file = base/'repa_md3_20261023/code/config.yaml'
    if sha(config_file) != reference['config_sha256']:
        raise ValueError('Original native protein configuration changed')
    import yaml
    config = yaml.safe_load(config_file.read_text())
    sequences = {name: config['proteins'][name]['sequence'] for name in ['RepA', 'RepE']}
    if (len(sequences['RepA']) != 316 or len(sequences['RepE']) != 251
            or sequences['RepE'][117] != 'R'):
        raise ValueError('Expected native RepA/RepE sequence identity differs')
    proofs = {}
    for parent, root_name in ROOTS.items():
        root = base/root_name
        record = next(r['row'] for r in policy['runs'] if Path(r['root']).name == root_name)
        for name, key in [('plan.json', 'plan_sha256'), ('runtime.json', 'runtime_sha256'),
                          ('ensemble_targets.json', 'targets_sha256')]:
            if sha(root/name) != record[key]:
                raise ValueError('Native context changed: ' + str(root/name))
        if sha(root/'library/compounds.csv') != reference['source_library_sha256']:
            raise ValueError('Original source library changed')
        actual = source_files(root, parent)
        if parent in reference['completed_tables_sha256']:
            expected = reference['completed_tables_sha256'][parent]
            proof = {'basis': 'Completed native GNINA tables checked against rescued snapshot'}
        else:
            path = home/'repe_gnina_cutoff_20261210/finalization.json'
            saved = read(path)
            if (sha(path) != read(path.parent/'finalization_sha256.json')['sha256']
                    or sha(path) != reference['reviewed_linker_dimer_cutoff']['proof_sha256']
                    or saved['status'] != 'FINALIZED_WITH_REVIEWED_GNINA_CUTOFF'
                    or saved['parent'] != parent or not saved['Vina_and_selection_unchanged']):
                raise ValueError('Reviewed linker-dimer finalization proof differs')
            expected = saved['final_tables_sha256']
            if expected != reference['reviewed_linker_dimer_cutoff']['final_tables_sha256']:
                raise ValueError('Reviewed linker-dimer tables differ from O2 readiness inventory')
            proof = {'basis': 'Reviewed GNINA cutoff with retained successful conformer scores',
                     'proof_sha256': sha(path), 'uncompleted_attempts': saved['uncompleted_attempts']}
        if actual != expected:
            raise ValueError('Final GNINA source tables changed: ' + parent)
        proofs[parent] = {'tables_sha256': actual, 'completion': proof}
    return policy, sequences, proofs


def prepare(base=BASE, home=None, out=OUT):
    from rdkit import Chem
    home = home or Path.home()
    policy, sequences, proofs = verified_sources(base, home)
    out.mkdir(parents=True, exist_ok=True)
    with (out/'cohort.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        existing = out/'cohort_manifest.json'
        if existing.exists():
            manifest = read(existing)
            if (manifest['protocol'] != PROTOCOL or manifest['source_proofs'] != proofs
                    or manifest['selection_code_sha256'] != sha(HERE/'selection.py')
                    or manifest['normalization_code_sha256'] != sha(HERE/'native_population.py')):
                raise ValueError('Existing cohort belongs to different inputs or policy')
            for name, digest in manifest['output_sha256'].items():
                if sha(out/name) != digest:
                    raise ValueError('Frozen cohort output changed: ' + name)
            return manifest
        library = unique(rows(base/'repa_md3_20261023/library/compounds.csv'), 'source library')
        tasks = {}
        counts = {}
        outputs = []
        for parent, root_name in ROOTS.items():
            root = base/root_name
            data, stats = population(root, parent, library, policy['policies'])
            chosen, counts[parent] = select_molecules(data, 'exact1000')
            counts[parent]['GNINA_population'] = stats
            protein = 'RepA' if parent.startswith('RepA') else 'RepE'
            sequence, copies = sequences[protein], COPIES[parent]
            for record in chosen:
                ligand = Chem.MolFromSmiles(record['smiles'])
                if ligand is None:
                    raise ValueError('Selected source SMILES invalid: ' + record['id'])
                atoms = Chem.RemoveHs(ligand).GetNumAtoms()
                key = task_identity(protein, copies, sequence, record['smiles'])
                task_id = 'cofold_' + key[:24]
                record.update(parent=parent, protein=protein, protein_copies=copies,
                              cofold_task_id=task_id, affinity_atom_count=atoms)
                if key not in tasks:
                    tasks[key] = {'task_id': task_id, 'identity_sha256': key,
                                  'protein': protein, 'copies': copies, 'sequence': sequence,
                                  'smiles': record['smiles'], 'affinity_atom_count': atoms,
                                  'pocket_molecule_links': []}
                tasks[key]['pocket_molecule_links'].append({'parent': parent, 'id': record['id']})
            folder = out/'cohorts'/parent
            folder.mkdir(parents=True, exist_ok=True)
            table(folder/'molecules.csv', chosen)
            outputs.append(str((folder/'molecules.csv').relative_to(out)))
        if verified_sources(base, home)[2] != proofs:
            raise ValueError('Source tables changed while cohorts were prepared')
        records = sorted(tasks.values(), key=lambda t: t['task_id'])
        if len({r['task_id'] for r in records}) != len(records):
            raise ValueError('Task identifier collision')
        write(out/'cofold_tasks.json', records)
        outputs.append('cofold_tasks.json')
        manifest = {'status': 'EXACT1000_COHORTS_FROZEN_BOLTZ_NOT_YET_LAUNCHED',
                    'created_utc': datetime.now(timezone.utc).isoformat(),
                    'authorization_date': '2026-12-11', 'counts': counts,
                    'pocket_molecule_entries': 6000, 'unique_cofold_inputs': len(records),
                    'identical_input_reuse_saved_predictions': 6000 - len(records),
                    'protocol': PROTOCOL, 'source_proofs': proofs,
                    'selection_code_sha256': sha(HERE/'selection.py'),
                    'normalization_code_sha256': sha(HERE/'native_population.py'),
                    'output_sha256': {name: sha(out/name) for name in outputs},
                    'known_final_AMBER_review': 'Retain silicon-containing iccb_0188830 if selected; automatic AMBER parameterization may remain unscored under the approved disposition.',
                    'RepE_sequence_note': 'Boltz uses native R118; earlier monomer docking receptors contained R118P. Scores from these stages have distinct structural provenance.',
                    'AMBER_submitted': False, 'Boltz_submitted': False,
                    'legacy_results_modified': False}
        write(existing, manifest)
        return manifest


if __name__ == '__main__':
    manifest = prepare()
    print(json.dumps({k: manifest[k] for k in ['status', 'pocket_molecule_entries',
          'unique_cofold_inputs', 'identical_input_reuse_saved_predictions']}, indent=2))
