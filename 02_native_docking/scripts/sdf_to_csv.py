#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Oct  9 15:36:17 2026

@author: sam
"""

"""
Convert an SDF file to a CSV with 'id' and 'smiles' columns.
"""
import sys
import csv
from rdkit import Chem

def main():
    sdf_path = sys.argv[1]
    csv_path = sys.argv[2]

    supplier = Chem.SDMolSupplier(sdf_path)

    rows = []
    for i, mol in enumerate(supplier):
        if mol is None:
            continue

        smiles = Chem.MolToSmiles(mol)

        compound_id = None
        for prop_name in ["ID", "id", "Compound_ID", "CATALOG_ID", "_Name"]:
            if mol.HasProp(prop_name):
                compound_id = mol.GetProp(prop_name)
                break
        if not compound_id:
            compound_id = f"cmpd_{i}"

        rows.append({"id": compound_id, "smiles": smiles})

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "smiles"])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(f"Converted {len(rows)} compounds from {sdf_path} to {csv_path}")

if __name__ == "__main__":
    main()