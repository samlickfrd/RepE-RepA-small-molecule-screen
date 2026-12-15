"""Exercise the installed, unmodified Boltz YAML parser before any GPU jobs."""
import argparse
import json
from pathlib import Path
import sys
# Boltz's parser accesses AllChem.Descriptors; load the public descriptor
# submodule before Boltz imports AllChem, matching the full CLI import path.
from rdkit.Chem import Descriptors
from boltz_inputs import yaml_input


def local_loader_only():
    """Local CPU test harness: replace only Boltz's Torch-heavy file-loader module.

    Its load_molecules function is executed unchanged from installed source.
    The parser, CCD files, RDKit, data classes and geometry checks are real.
    Production O2 preflight never uses this harness.
    """
    import ast
    import importlib.metadata
    import pickle
    import types
    from rdkit.Chem import Mol
    source = Path(importlib.metadata.distribution('boltz').locate_file('boltz/data/mol.py'))
    function = next(n for n in ast.parse(source.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'load_molecules')
    module = types.ModuleType('boltz.data.mol')
    module.__dict__.update(Path=Path, Mol=Mol, pickle=pickle)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), module.__dict__)
    sys.modules['boltz.data.mol'] = module


def check(records, cache, output):
    import yaml
    from boltz.data.parse.yaml import parse_yaml
    from boltz.data import const
    output.mkdir(parents=True, exist_ok=True)
    proofs = []
    for record in records:
        path = output/(record['task_id']+'.yaml')
        path.write_text(yaml.safe_dump(yaml_input(record), sort_keys=False))
        target = parse_yaml(path, ccd={}, mol_dir=cache/'mols', boltz2=True)
        atoms = target.structure.atoms
        residues = target.structure.residues
        chains = target.structure.chains
        nonprotein = [chain for chain in chains if chain['mol_type'] == const.chain_type_ids['NONPOLYMER']]
        if len(nonprotein) != 1:
            raise ValueError('Expected exactly one ligand entity in parser preflight')
        chain = nonprotein[0]
        ligand_residues = residues[chain['res_idx']:chain['res_idx']+chain['res_num']]
        parsed_names = [str(a['name']) for residue in ligand_residues
                        for a in atoms[residue['atom_idx']:residue['atom_idx']+residue['atom_num']]]
        if parsed_names != [a['name'] for a in record['chemistry']['heavy_atom_names']]:
            raise ValueError('Installed parser atom names differ from frozen AMBER mapping')
        if (len(chains) != record['copies']+1 or target.record.affinity is not None
                and not record['chemistry']['affinity_requested']):
            raise ValueError('Installed parser copy count/affinity policy differs')
        if record['chemistry']['affinity_requested'] and target.record.affinity is None:
            raise ValueError('Requested affinity property was lost')
        proofs.append({'task_id': record['task_id'], 'ccd_code': record['chemistry'].get('ccd_code'),
                       'parsed_heavy_atoms': len(parsed_names), 'atom_names_match': True,
                       'protein_copies': record['copies']})
    return proofs


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    proofs = check(json.loads(args.records.read_text()), args.cache, args.output)
    report = {'status': 'PASSED_INSTALLED_UNMODIFIED_BOLTZ_PARSER', 'records': proofs}
    (args.output/'verification.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
