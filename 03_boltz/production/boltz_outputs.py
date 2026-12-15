"""Validate cofold coordinates and retain a chemically verified AMBER pose."""
import io
import json
import math
from pathlib import Path
import tarfile
from cohorts import sha, write

AA = dict(zip(['ALA','ARG','ASN','ASP','CYS','GLN','GLU','GLY','HIS','ILE',
               'LEU','LYS','MET','PHE','PRO','SER','THR','TRP','TYR','VAL'],
              'ARNDCQEGHILKMFPSTWYV'))


def check_pdb(path, record):
    from rdkit import Chem
    from rdkit.Geometry import Point3D
    chains = {}
    ligand = {}
    protein_lines = []
    ligand_chain = 'C' if record['copies'] == 2 else 'B'
    for line in path.read_text().splitlines():
        kind = line[:6].strip()
        if kind not in ['ATOM', 'HETATM']:
            continue
        coords = tuple(float(line[i:i+8]) for i in [30, 38, 46])
        if not all(math.isfinite(x) for x in coords):
            raise ValueError('Nonfinite cofold coordinates')
        chain, atom = line[21], line[12:16].strip()
        if kind == 'ATOM':
            protein_lines.append(line)
            if atom == 'CA':
                key = line[22:27]
                residues = chains.setdefault(chain, {})
                if key in residues:
                    raise ValueError('Duplicate protein CA')
                residues[key] = AA[line[17:20]]
        elif chain == ligand_chain and line[17:20] == 'LIG':
            if atom in ligand:
                raise ValueError('Duplicate ligand atom name')
            ligand[atom] = coords
        else:
            raise ValueError('Unexpected nonprotein chain in cofold')
    expected_chains = {'A', 'B'} if record['copies'] == 2 else {'A'}
    if set(chains) != expected_chains or any(''.join(v.values()) != record['sequence'] for v in chains.values()):
        raise ValueError('Cofold protein sequence/copy count differs')
    names = record['chemistry']['heavy_atom_names']
    if set(ligand) != {a['name'] for a in names}:
        raise ValueError('Cofold ligand atom names differ from frozen chemical template')
    template = Chem.AddHs(Chem.MolFromSmiles(record['chemistry']['effective_SMILES']))
    # Use Boltz's actual name properties to map retained heavy atoms. Never infer
    # bonds from coordinate distance or trust PDB bond-order information.
    for atom in template.GetAtoms():
        atom.SetIntProp('original_index', atom.GetIdx())
    mol = Chem.RemoveHs(template)
    by_index = {r['source_atom_index']: r['name'] for r in names}
    conformer = Chem.Conformer(mol.GetNumAtoms())
    conformer.Set3D(True)
    for atom in mol.GetAtoms():
        name = by_index[atom.GetIntProp('original_index')]
        atom.SetProp('boltz_atom_name', name)
        conformer.SetAtomPosition(atom.GetIdx(), Point3D(*ligand[name]))
    mol.RemoveAllConformers()
    mol.AddConformer(conformer)
    geometry = Chem.Mol(mol)
    for atom in geometry.GetAtoms():
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        if atom.HasProp('_CIPCode'):
            atom.ClearProp('_CIPCode')
    for bond in geometry.GetBonds():
        bond.SetStereo(Chem.BondStereo.STEREONONE)
        bond.SetBondDir(Chem.BondDir.NONE)
    Chem.AssignStereochemistryFrom3D(geometry, confId=0, replaceExistingTags=True)
    Chem.AssignStereochemistry(geometry, cleanIt=True, force=True)
    stereo_ok = (geometry.HasSubstructMatch(mol, useChirality=True)
                 and geometry.GetNumAtoms() == mol.GetNumAtoms())
    qc = {'protein_sequence_and_copies_verified': True,
          'ligand_atom_mapping_verified': True,
          'source_specified_stereochemistry_retained': bool(stereo_ok),
          'geometry_isomeric_SMILES': Chem.MolToSmiles(geometry, isomericSmiles=True),
          'protein_chains': sorted(chains), 'ligand_chain': ligand_chain}
    return qc, geometry, '\n'.join(protein_lines) + '\nEND\n'


def collect(record, structures, confidences, affinity, destination, provenance):
    """Commit all samples and one highest-confidence stereochemically valid pose."""
    from rdkit import Chem
    if len(structures) != 3 or len(confidences) != 3:
        raise ValueError('Expected three complete Boltz samples')
    if record['chemistry']['affinity_requested']:
        for key in ['affinity_pred_value', 'affinity_probability_binary']:
            if not math.isfinite(float(affinity[key])):
                raise ValueError('Nonfinite Boltz affinity')
        if not 0 <= float(affinity['affinity_probability_binary']) <= 1:
            raise ValueError('Invalid Boltz binder probability')
    models = []
    geometries = {}
    protein_pdbs = {}
    for index in range(3):
        score = float(confidences[index]['confidence_score'])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Invalid structure confidence')
        qc, ligand, protein = check_pdb(Path(structures[index]), record)
        models.append({'sample': index, 'file': f'sample_{index}.pdb',
                       'sha256': sha(Path(structures[index])), 'confidence': confidences[index],
                       'QC': qc})
        geometries[index], protein_pdbs[index] = ligand, protein
    valid = [m for m in models if m['QC']['source_specified_stereochemistry_retained']]
    chosen = min(valid, key=lambda m: (-float(m['confidence']['confidence_score']), m['sample'])) if valid else None
    result = {'task_id': record['task_id'], 'identity_sha256': record['identity_sha256'],
              'protein': record['protein'], 'copies': record['copies'], 'sequence': record['sequence'],
              'source_SMILES': record['smiles'], 'chemistry': record['chemistry'],
              'pocket_molecule_links': record['pocket_molecule_links'],
              'models': models, 'affinity_raw': affinity,
              'selected_sample_for_AMBER': chosen['sample'] if chosen else None,
              'AMBER_pose_ready': bool(chosen),
              'status': 'BOLTZ_COMPLETE_AMBER_POSE_READY' if chosen else 'BOLTZ_COMPLETE_AMBER_STEREOCHEMISTRY_REVIEW',
              'origin': provenance}
    destination.mkdir(parents=True, exist_ok=True)
    packed = destination/'complexes.tar.gz'
    temporary = destination/'complexes.tar.gz.tmp'
    with tarfile.open(temporary, 'w:gz') as tar:
        for index, path in enumerate(structures):
            tar.add(path, arcname=f'sample_{index}.pdb', recursive=False)
        extras = {'result.json': json.dumps(result, indent=2).encode(),
                  'chemistry.json': json.dumps(record['chemistry'], indent=2).encode()}
        if chosen:
            index = chosen['sample']
            # Add hydrogens onto the validated Boltz heavy-atom coordinates;
            # this molecule is an input for later AMBER, not an AMBER result.
            ligand = Chem.AddHs(geometries[index], addCoords=True)
            extras['selected_ligand.sdf'] = (Chem.MolToMolBlock(ligand) + '\n$$$$\n').encode()
            extras['selected_protein.pdb'] = protein_pdbs[index].encode()
        for name, data in extras.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    # Read every compressed member before publishing the completion marker.
    with tarfile.open(temporary) as tar:
        for member in tar:
            if not member.isfile() or Path(member.name).name != member.name:
                raise ValueError('Unsafe committed result archive')
            tar.extractfile(member).read()
    temporary.replace(packed)
    write(destination/'result.json', result)
    write(destination/'completed.json', {'task_id': record['task_id'],
          'result_sha256': sha(destination/'result.json'), 'archive_sha256': sha(packed)})
    return result


def completed(folder, record):
    marker = folder/'completed.json'
    if not marker.is_file():
        return None
    proof = json.loads(marker.read_text())
    result = json.loads((folder/'result.json').read_text())
    if (proof['task_id'] != record['task_id'] or result['identity_sha256'] != record['identity_sha256']
            or sha(folder/'result.json') != proof['result_sha256']
            or sha(folder/'complexes.tar.gz') != proof['archive_sha256']):
        raise ValueError('Saved cofold result identity/checksum differs')
    return result
