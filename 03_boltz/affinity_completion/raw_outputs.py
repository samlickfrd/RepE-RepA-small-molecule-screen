"""Inspect and stage exact saved Boltz complexes for single-input affinity recovery."""
import json
import math
from pathlib import Path
import re
import shutil
import hashlib


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def pdbs(record, prediction, checker):
    task = record['task_id']
    structures = [prediction/(task+f'_model_{i}.pdb') for i in range(3)]
    confidences = [read(prediction/('confidence_'+task+f'_model_{i}.json')) for i in range(3)]
    for path, confidence in zip(structures, confidences):
        checker(path, record)
        score = float(confidence['confidence_score'])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Invalid saved confidence')
    return structures, confidences


def affinity(record, prediction):
    if not record['chemistry']['affinity_requested']:
        return None
    data = read(prediction/('affinity_'+record['task_id']+'.json'))
    if not all(math.isfinite(float(data[k])) for k in ['affinity_pred_value','affinity_probability_binary']):
        raise ValueError('Invalid saved affinity')
    if not 0 <= float(data['affinity_probability_binary']) <= 1:
        raise ValueError('Invalid saved binder probability')
    return data


def verify_pre_affinity(path, pdb):
    """Require the original full-precision intermediate to match model-0 PDB."""
    import numpy as np
    expected = {}
    for line in Path(pdb).read_text().splitlines():
        if line[:6].strip() in ['ATOM','HETATM']:
            key = (line[21], int(line[22:26]), line[12:16].strip())
            if key in expected:
                raise ValueError('Duplicate saved PDB atom')
            expected[key] = np.array([float(line[i:i+8]) for i in [30,38,46]])
    with np.load(path, allow_pickle=True) as saved:
        atoms, residues, chains = saved['atoms'], saved['residues'], saved['chains']
        actual = {}
        for chain in chains:
            for residue in residues[chain['res_idx']:chain['res_idx']+chain['res_num']]:
                for atom in atoms[residue['atom_idx']:residue['atom_idx']+residue['atom_num']]:
                    if not atom['is_present']:
                        continue
                    key = (str(chain['name']), int(residue['res_idx'])+1, str(atom['name']))
                    if key in actual:
                        raise ValueError('Duplicate saved intermediate atom')
                    actual[key] = atom['coords']
    if set(actual) != set(expected) or not expected:
        raise ValueError('Affinity intermediate atom population differs from model 0')
    if any(not np.all(np.isfinite(v)) or np.max(np.abs(v-expected[k])) > 0.00055
           for k,v in actual.items()):
        raise ValueError('Affinity intermediate coordinates differ from model 0')
    return {'atoms':len(actual),'coordinates_match_model_0_to_PDB_rounding':True,
            'pre_affinity_sha256':sha(path),'model_0_sha256':sha(pdb)}


def processed_files(output, task):
    files = [output/'processed'/kind/(task+suffix) for kind,suffix in
             [('records','.json'),('structures','.npz'),('constraints','.npz'),('mols','.pkl')]]
    record = read(files[0])
    if record['id'] != task or not record.get('affinity'):
        raise ValueError('Saved processed record is not the requested affinity input')
    for chain in record['chains']:
        msa = chain['msa_id']
        if msa == -1:
            continue
        if not isinstance(msa,str) or not re.fullmatch(r'[A-Za-z0-9_]+',msa):
            raise ValueError('Unsafe or unresolved saved processed MSA reference')
        files.append(output/'processed/msa'/(msa+'.npz'))
    if record.get('templates'):
        raise ValueError('Unexpected templates in the unconstrained source protocol')
    for path in files:
        if not path.is_file():
            raise ValueError('Saved processed input missing: '+str(path))
    return sorted(set(files))


def snapshot(output, task):
    prediction = output/'predictions'/task
    files = processed_files(output,task)
    files += [prediction/(task+f'_model_{i}.pdb') for i in range(3)]
    files += [prediction/('confidence_'+task+f'_model_{i}.json') for i in range(3)]
    files += [prediction/('pre_affinity_'+task+'.npz')]
    return {str(path.relative_to(output)):sha(path) for path in files}


def stage_affinity(case, attempt):
    """Copy one exact processed record and complex; never touch the source tree."""
    source = Path(case['raw_output'])
    task = case['record']['task_id']
    output = attempt/'boltz_results_inputs'
    for name,digest in case['raw_sha256'].items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe raw-file snapshot path')
        original = source/relative
        if sha(original) != digest:
            raise ValueError('Raw prediction changed before affinity recovery: '+name)
        dest = output/relative
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(original,dest)
        if sha(dest) != digest:
            raise ValueError('Affinity recovery copy read-back differs')
    records = list((output/'processed/records').glob('*.json'))
    if [p.stem for p in records] != [task]:
        raise ValueError('Recovery manifest would mix compound inputs')
    # process_inputs rewrites this manifest from the single copied record. The
    # pre-existing complete prediction folder makes structure inference skip it.
    manifest = {'records':[read(records[0])]}
    (output/'processed/manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return output
