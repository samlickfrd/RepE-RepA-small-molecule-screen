"""Audit installed Boltz input chemistry without loading Torch or model weights."""
import ast
import csv
import hashlib
import importlib.metadata
import re
from pathlib import Path
from typing import Optional


def installed_standardizer():
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from chembl_structure_pipeline.exclude_flag import exclude_flag
    from chembl_structure_pipeline.standardizer import standardize_mol
    source = Path(importlib.metadata.distribution('boltz').locate_file('boltz/data/parse/schema.py'))
    function = next(n for n in ast.parse(source.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'standardize')
    namespace = dict(Optional=Optional, Chem=Chem, rdMolStandardize=rdMolStandardize,
                     exclude_flag=exclude_flag, standardize_mol=standardize_mol)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
    return namespace['standardize'], hashlib.sha256(source.read_bytes()).hexdigest()


def chemistry(smiles, standardizer):
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    source = Chem.MolFromSmiles(smiles)
    if source is None:
        raise ValueError('Invalid selected source SMILES')
    canonical = lambda m: Chem.MolToSmiles(Chem.RemoveHs(m), isomericSmiles=True)
    source_key = canonical(source)
    atoms = Chem.RemoveHs(Chem.AddHs(source)).GetNumAtoms()
    effective_smiles = smiles
    affinity = False
    reason = 'source_chemistry_retained_structure_only'
    audit = {'source_canonical_smiles': source_key, 'source_SMILES': smiles,
             'source_formula': rdMolDescriptors.CalcMolFormula(source),
             'source_formal_charge': Chem.GetFormalCharge(source)}
    try:
        standardized = standardizer(smiles)
        candidate = Chem.MolFromSmiles(standardized)
        if candidate is None:
            raise ValueError('Boltz standardizer returned invalid chemistry')
        normalized = lambda m: canonical(rdMolStandardize.Normalize(m))
        if canonical(candidate) == source_key:
            reason = 'source_chemistry_unchanged'
            affinity = True
        elif (normalized(candidate) == normalized(source)
              and rdMolDescriptors.CalcMolFormula(candidate) == audit['source_formula']
              and Chem.GetFormalCharge(candidate) == audit['source_formal_charge']):
            reason = 'resonance_representation_normalized'
            affinity = True
        else:
            reason = 'Boltz_affinity_standardizer_would_change_source_chemistry'
        audit['Boltz_standardized_SMILES'] = standardized
        if affinity:
            effective_smiles = standardized
    except Exception as exc:
        audit['standardizer_error'] = str(exc)
        reason = 'Boltz_affinity_standardizer_rejected_source_chemistry'
    if atoms > 128:
        affinity = False
        effective_smiles = smiles
        reason = 'ligand_above_affinity_atom_limit'
    # Names follow the installed Boltz 2.2.1 schema: AddHs, CanonicalRankAtoms,
    # then atom element + canonical rank. Save the mapping for final AMBER.
    template = Chem.AddHs(Chem.MolFromSmiles(effective_smiles))
    from ccd_inputs import names_for
    labels, needs_ccd = names_for(template)
    names = [{'source_atom_index': atom.GetIdx(), 'name': label,
              'atomic_number': atom.GetAtomicNum(), 'formal_charge': atom.GetFormalCharge()}
             for atom, label in zip(template.GetAtoms(), labels) if atom.GetAtomicNum() != 1]
    if any(len(a['name']) > 4 for a in names):
        raise ValueError('Selected ligand requires unsupported PDB atom-name length')
    extra = {}
    if needs_ccd:
        extra = {'ccd_code': 'Q'+hashlib.sha256(effective_smiles.encode()).hexdigest()[:3].upper(),
                 'input_representation': 'CCD_with_short_atom_labels'}
    return {**audit, **extra, 'affinity_requested': affinity, 'affinity_handling': reason,
            'effective_SMILES': effective_smiles, 'affinity_atom_count': atoms,
            'heavy_atom_names': names}


def msa_ok(path, sequence):
    with Path(path).open(newline='') as handle:
        reader = csv.DictReader(handle)
        if not {'key', 'sequence'} <= set(reader.fieldnames or []):
            return False
        first = next(reader, None)
    return bool(first) and re.sub('[a-z.\\-]', '', first['sequence']) == sequence


def yaml_input(record, msa=None):
    ids = ['A', 'B'] if record['copies'] == 2 else 'A'
    protein = {'id': ids, 'sequence': record['sequence']}
    if msa is not None:
        protein['msa'] = str(msa)
    ligand_id = 'C' if record['copies'] == 2 else 'B'
    ligand = {'id': ligand_id}
    if record['chemistry'].get('ccd_code'):
        ligand['ccd'] = record['chemistry']['ccd_code']
    else:
        ligand['smiles'] = record['smiles']
    result = {'version': 1, 'sequences': [{'protein': protein}, {'ligand': ligand}]}
    if record['chemistry']['affinity_requested']:
        result['properties'] = [{'affinity': {'binder': ligand_id}}]
    return result
