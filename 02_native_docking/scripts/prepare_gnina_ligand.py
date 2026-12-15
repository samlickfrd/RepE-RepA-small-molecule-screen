"""Create GNINA 1.1 compatible PDBQT without changing the Vina ligand or its MOL.

Meeko ring-closure pseudo-types are removed by re-preparing with rigid_macrocycles,
not by renaming atom types. Non-ring-closure inputs are copied byte-for-byte.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

POLICY = 'rigid_input_rings_for_meeko_ring_closure_types_v1'


def ring_closure_types(path):
    return sorted({line.split()[-1] for line in Path(path).read_text().splitlines()
                   if line.startswith(('ATOM  ', 'HETATM'))
                   and re.fullmatch(r'(?:CG|G)\d+', line.split()[-1])})


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(mol, vina_pdbqt, gnina_pdbqt, status_file):
    mol, source, output, status_file = map(Path, (mol, vina_pdbqt, gnina_pdbqt, status_file))
    if output.resolve() in (source.resolve(), mol.resolve()):
        raise ValueError('GNINA output must be separate from Vina/MOL inputs')
    output.parent.mkdir(parents=True, exist_ok=True)
    status_file.parent.mkdir(parents=True, exist_ok=True)
    status = {'status':'preparation_failed', 'policy':POLICY}
    temporary = output.with_name(output.stem + '.preparing.pdbqt')
    try:
        if not all(p.is_file() and p.stat().st_size for p in (mol, source)):
            status['error'] = 'Original ligand preparation did not produce valid inputs'
        else:
            status.update(mol_sha256=sha256(mol), source_pdbqt_sha256=sha256(source))
            types = ring_closure_types(source)
            status['source_ring_closure_types'] = types
            if not types:
                shutil.copyfile(source, temporary)
                status['action'] = 'copied_unchanged'
            else:
                command = ['mk_prepare_ligand.py', '-i', str(mol), '-o', str(temporary), '--rigid_macrocycles']
                status['command'] = command
                result = subprocess.run(command, capture_output=True, text=True)
                if result.returncode:
                    raise ValueError(f'Meeko failed ({result.returncode}): {result.stderr[-3000:]}')
                status['action'] = 'reprepared_rigid_input_rings'
            if not temporary.is_file() or not temporary.stat().st_size:
                raise ValueError('No GNINA-compatible PDBQT produced')
            if ring_closure_types(temporary):
                raise ValueError('Unsupported ring-closure atom types remain after preparation')
            temporary.replace(output)
            status.update(status='ready_for_docking', output_pdbqt_sha256=sha256(output))
    except (OSError, ValueError) as error:
        status['error'] = str(error)
    finally:
        if temporary.exists():
            temporary.unlink()
    if status['status'] != 'ready_for_docking':
        output.write_text('')
    status_file.write_text(json.dumps(status, indent=2) + '\n')
    return status


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['mol','vina_pdbqt','gnina_pdbqt','status_file']: parser.add_argument(name)
    args=parser.parse_args()
    prepare(args.mol,args.vina_pdbqt,args.gnina_pdbqt,args.status_file)


if __name__=='__main__':
    main()
