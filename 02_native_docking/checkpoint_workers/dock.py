#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Oct  5 16:17:09 2026

@author: sam
"""

"""
Run Vina docking for a single prepared ligand against the receptor.
"""
import argparse
import sys
import json
import subprocess

def main():
    vina_path = sys.argv[1]
    receptor_pdbqt = sys.argv[2]
    ligand_pdbqt = sys.argv[3]
    center_x, center_y, center_z = sys.argv[4], sys.argv[5], sys.argv[6]
    size_x, size_y, size_z = sys.argv[7], sys.argv[8], sys.argv[9]
    exhaustiveness = sys.argv[10]
    num_modes = sys.argv[11]
    out_pdbqt = sys.argv[12]
    log_txt = sys.argv[13]
    result_json = sys.argv[14]
    compound_id = sys.argv[15]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu', type=int, default=1)
    parser.add_argument('--seed', type=int)
    options = parser.parse_args(sys.argv[16:])
    if options.cpu < 1:
        parser.error('--cpu must be positive')

    cmd = [
        vina_path,
        "--cpu", str(options.cpu),
        "--receptor", receptor_pdbqt,
        "--ligand", ligand_pdbqt,
        "--center_x", center_x, "--center_y", center_y, "--center_z", center_z,
        "--size_x", size_x, "--size_y", size_y, "--size_z", size_z,
        "--exhaustiveness", exhaustiveness,
        "--num_modes", num_modes,
        "--out", out_pdbqt,
    ]

    if options.seed is not None:
        cmd += ['--seed', str(options.seed)]

    best_affinity = None
    status = "docked"
    engine_returncode = 0

    try:
        with open(log_txt, "w") as log_file:
            subprocess.run(cmd, check=True, stdout=log_file, stderr=subprocess.STDOUT)
        with open(log_txt) as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and parts[0] == "1":
                    try:
                        best_affinity = float(parts[1])
                    except ValueError:
                        pass
                    break
    except subprocess.CalledProcessError as error:
        engine_returncode = error.returncode
        status = "docking_failed"
        open(out_pdbqt, "w").close()

    with open(result_json, "w") as f:
        json.dump({"id": compound_id, "affinity": best_affinity, "status": status, "engine_returncode": engine_returncode}, f)

if __name__ == "__main__":
    main()