#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Oct  5 16:14:05 2026

@author: sam
"""

"""
Prepare a single ligand: SMILES -> filtered -> 3D -> PDBQT
Writes a status file either way (pass or fail reason) so Snakemake
always has an expected output, even for filtered-out compounds.
"""
import sys
import json
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, FilterCatalog
from rdkit.Chem.SaltRemover import SaltRemover
import subprocess

def passes_filters(mol, max_mw, max_logp, max_hbd, max_hba, pains_catalog):
    if mol is None:
        return False, "invalid_smiles"
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    hbd = Descriptors.NumHDonors(mol)
    hba = Descriptors.NumHAcceptors(mol)
    if mw > max_mw:
        return False, "MW_too_high"
    if logp > max_logp:
        return False, "LogP_too_high"
    if hbd > max_hbd or hba > max_hba:
        return False, "HBD_HBA_violation"
    if pains_catalog.HasMatch(mol):
        return False, "PAINS_flag"
    return True, "pass"

def main():
    smiles = sys.argv[1]
    compound_id = sys.argv[2]
    mol_out = sys.argv[3]
    pdbqt_out = sys.argv[4]
    status_out = sys.argv[5]
    filters_enabled = sys.argv[6].lower() == "true"
    max_mw = float(sys.argv[7])
    max_logp = float(sys.argv[8])
    max_hbd = int(sys.argv[9])
    max_hba = int(sys.argv[10])

    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_catalog = FilterCatalog.FilterCatalog(params)
    remover = SaltRemover()

    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        mol = remover.StripMol(mol, dontRemoveEverything=True)

    if filters_enabled:
        ok, reason = passes_filters(mol, max_mw, max_logp, max_hbd, max_hba, pains_catalog)
    else:
        ok, reason = (mol is not None), "invalid_smiles"

    status = {"id": compound_id, "smiles": smiles, "status": reason}

    if not ok:
        with open(status_out, "w") as f:
            json.dump(status, f)
        open(mol_out, "w").close()
        open(pdbqt_out, "w").close()
        return

    mol = Chem.AddHs(mol)
    embed_result = AllChem.EmbedMolecule(mol, randomSeed=42)
    if embed_result != 0:
        status["status"] = "embed_failed"
        with open(status_out, "w") as f:
            json.dump(status, f)
        open(mol_out, "w").close()
        open(pdbqt_out, "w").close()
        return

    AllChem.MMFFOptimizeMolecule(mol)
    Chem.MolToMolFile(mol, mol_out)

    result = subprocess.run(
        ["mk_prepare_ligand.py", "-i", mol_out, "-o", pdbqt_out],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        status["status"] = "pdbqt_conversion_failed"
        open(pdbqt_out, "w").close()
    else:
        status["status"] = "ready_for_docking"

    with open(status_out, "w") as f:
        json.dump(status, f)

if __name__ == "__main__":
    main()