"""
Run GNINA docking for a single prepared ligand against the receptor.
"""
import argparse
import sys
import json
import subprocess
from pathlib import Path
from prepare_gnina_ligand import ring_closure_types, POLICY

def main():
    gnina_path = sys.argv[1]
    receptor_pdbqt = sys.argv[2]
    ligand_pdbqt = sys.argv[3]
    center_x, center_y, center_z = sys.argv[4], sys.argv[5], sys.argv[6]
    size_x, size_y, size_z = sys.argv[7], sys.argv[8], sys.argv[9]
    out_pdbqt = sys.argv[10]
    log_txt = sys.argv[11]
    result_json = sys.argv[12]
    compound_id = sys.argv[13]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu', type=int, default=1)
    parser.add_argument('--seed', type=int)
    options = parser.parse_args(sys.argv[14:])
    if options.cpu < 1:
        parser.error('--cpu must be positive')

    cmd = [
        gnina_path,
        "--cpu", str(options.cpu),
        "--receptor", receptor_pdbqt,
        "--ligand", ligand_pdbqt,
        "--center_x", center_x, "--center_y", center_y, "--center_z", center_z,
        "--size_x", size_x, "--size_y", size_y, "--size_z", size_z,
        "--out", out_pdbqt,
    ]

    if options.seed is not None:
        cmd += ['--seed', str(options.seed)]

    best_affinity = None
    best_cnn_score = None
    best_cnn_affinity = None
    status = "docked"
    engine_returncode = 0

    try:
        ligand = Path(ligand_pdbqt)
        if not ligand.is_file() or not ligand.stat().st_size:
            status = "ligand_preparation_failed"
            raise ValueError("No prepared GNINA ligand; docking skipped")
        unsupported = ring_closure_types(ligand)
        if unsupported:
            status = "unsupported_ligand_atom_types"
            raise ValueError("GNINA input still contains ring-closure types: " + ", ".join(unsupported))
        with open(log_txt, "w") as log_file:
            subprocess.run(cmd, check=True, stdout=log_file, stderr=subprocess.STDOUT)
        with open(log_txt) as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 5 and parts[0] == "1":
                    try:
                        best_affinity = float(parts[1])
                        best_cnn_score = float(parts[3])
                        best_cnn_affinity = float(parts[4])
                    except ValueError:
                        pass
                    break
    except ValueError as error:
        Path(log_txt).write_text(str(error) + "\n")
        Path(out_pdbqt).write_text("")
    except subprocess.CalledProcessError as error:
        engine_returncode = error.returncode
        status = "docking_failed"
        open(out_pdbqt, "w").close()

    with open(result_json, "w") as f:
        json.dump({
            "id": compound_id,
            "affinity": best_affinity,
            "cnn_pose_score": best_cnn_score,
            "cnn_affinity": best_cnn_affinity,
            "status": status,
            "engine_returncode": engine_returncode,
            "ligand_preparation_policy": POLICY
        }, f)

if __name__ == "__main__":
    main()