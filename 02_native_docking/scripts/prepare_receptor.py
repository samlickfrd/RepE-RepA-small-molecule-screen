"""Prepare a PDB receptor with Meeko's built-in parser and retain its diagnostics."""
from pathlib import Path
import subprocess
import sys


def prepare_receptor(receptor_pdb, output_base):
    base = Path(output_base)
    base.parent.mkdir(parents=True, exist_ok=True)
    log = Path(str(base) + '.prepare.log')
    command = ['mk_prepare_receptor.py', '--read_pdb', str(receptor_pdb),
               '-o', str(output_base), '-p']
    try:
        with log.open('w') as handle:
            subprocess.run(command, check=True, stdout=handle, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError:
        print(f'Meeko receptor preparation failed. Full log: {log}', file=sys.stderr)
        print('\n'.join(log.read_text().splitlines()[-40:]), file=sys.stderr)
        raise
    output = Path(str(base) + '.pdbqt')
    if not output.is_file() or not any(line.startswith(('ATOM  ', 'HETATM'))
                                      for line in output.read_text().splitlines()):
        raise RuntimeError(f'Meeko returned without receptor atoms in {output}; inspect {log}')
    print(f'Receptor prepared: {output}. Log: {log}')


if __name__ == '__main__':
    prepare_receptor(sys.argv[1], sys.argv[2])
