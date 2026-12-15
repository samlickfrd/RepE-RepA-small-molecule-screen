#!/usr/bin/env python3
"""RepE cavity discovery"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import yaml
from Bio.PDB import MMCIFParser, PDBIO, Select, Superimposer
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parent


class ProteinSelect(Select):
    def __init__(self, chains):
        self.chains = chains

    def accept_chain(self, chain):
        return chain.id in self.chains

    def accept_residue(self, residue):
        return residue.id[0] == " " and "CA" in residue

    def accept_atom(self, atom):
        return atom.element not in ("H", "D") and atom.altloc in (" ", "A")


def heavy(residues):
    return [a for r in residues for a in r if a.element not in ("H", "D")]


def coords(atoms):
    return np.array([a.coord for a in atoms], dtype=float).reshape(-1, 3)


def protein_residues(model):
    return [r for r in model.get_residues() if r.id[0] == " " and "CA" in r]


def residue_key(residue):
    return f"{residue.parent.id}:{residue.resname}{residue.id[1]}{residue.id[2].strip()}"


def read_spheres(path):
    return np.array([[float(s[30:38]), float(s[38:46]), float(s[46:54])]
                     for s in path.read_text().splitlines()
                     if s.startswith(("ATOM  ", "HETATM"))], dtype=float).reshape(-1, 3)


def box_metrics(center, size, dna, spheres=None):
    half = np.array(size) / 2
    clearance = np.linalg.norm(np.maximum(abs(dna - center) - half, 0), axis=1)
    result = {"dna_atoms_inside_box": int(np.all(abs(dna - center) <= half, axis=1).sum()),
              "min_dna_atom_to_box_A": round(float(clearance.min()), 3)}
    if spheres is not None:
        result["fraction_pocket_sphere_centers_in_box"] = round(float(np.all(abs(spheres-center) <= half, axis=1).mean()), 3)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("/Users/sam/Harvard Files/Senior Thesis/small-molecule-screen"))
    parser.add_argument("--fpocket", default="/opt/anaconda3/bin/fpocket")
    args = parser.parse_args()
    inputs = ROOT / "inputs"
    inputs.mkdir(exist_ok=True)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    source_paths = {"monomer": args.source/"PyMol/RepE_monomer.cif",
                    "dimer": args.source/"PyMol/RepE_dimer.cif"}
    structures = {k: MMCIFParser(QUIET=True).get_structure(k, path)[0] for k, path in source_paths.items()}
    missing = {}
    for state, path in source_paths.items():
        cif = MMCIF2Dict(path)
        missing[state] = {}
        for category in ("_pdbx_unobs_or_zero_occ_residues", "_pdbx_unobs_or_zero_occ_atoms"):
            keys = [k for k in cif if k.startswith(category + ".")]
            missing[state][category] = [{k.split(".")[1]: cif[k][i] for k in keys}
                                        for i in range(len(cif[keys[0]]))] if keys else []
    (out/"unresolved_coordinates.json").write_text(json.dumps(missing, indent=2)+"\n")
    definitions = {
        "1REP_monomer": ("monomer", ["C"]),
        "2Z9O_dimer": ("dimer", ["A", "B"]),
        "2Z9O_protomer_A": ("dimer", ["A"]),
        "2Z9O_protomer_B": ("dimer", ["B"]),
    }
    io = PDBIO()
    for name, (state, chains) in definitions.items():
        io.set_structure(structures[state])
        io.save(str(inputs/f"{name}.pdb"), ProteinSelect(chains))
    for state, model in structures.items():
        io.set_structure(model)
        io.save(str(inputs/f"{state}_with_DNA.pdb"))

    def run(name):
        log = subprocess.run([args.fpocket, "-f", str(inputs/f"{name}.pdb")], capture_output=True, text=True)
        (out/f"{name}_fpocket.log").write_text(log.stdout + log.stderr)
        if log.returncode or not (inputs/f"{name}_out/{name}_info.txt").exists():
            raise RuntimeError(f"fpocket failed for {name}: {log.stderr[-1000:]}")
        return name

    with ThreadPoolExecutor(max_workers=4) as pool:
        print("fpocket completed:", list(pool.map(run, definitions)))

    #restrict to resolved atoms
    all_annotations = {}
    for state, model in structures.items():
        residues = protein_residues(model)
        dna = coords([a for c in model if any(r.resname in ("DA", "DC", "DG", "DT") for r in c)
                      for a in c.get_atoms() if a.element not in ("H", "D")])
        annotations = {}
        for residue in residues:
            xyz = coords(heavy([residue]))
            other = coords(heavy([r for r in residues if r.parent.id != residue.parent.id]))
            annotations[residue_key(residue)] = {
                "dna_distance_A": round(float(cdist(xyz, dna).min()), 3),
                "partner_distance_A": round(float(cdist(xyz, other).min()), 3) if len(other) else None,
            }
        all_annotations[state] = annotations
        (out/f"{state}_residue_annotations.json").write_text(json.dumps(annotations, indent=2)+"\n")

    #no automatic outlier rejection
    monomer, dimer = structures["monomer"]["C"], structures["dimer"]["A"]
    fits = {}
    displacement_rows = []
    for label, lo, hi in [("NTD", 1, 132), ("CTD", 160, 251), ("whole_protein", 1, 251)]:
        ids = [i for i in range(lo, hi+1) if i in monomer and i in dimer and "CA" in monomer[i] and "CA" in dimer[i]]
        sup = Superimposer()
        sup.set_atoms([monomer[i]["CA"] for i in ids], [dimer[i]["CA"] for i in ids])
        rot, trans = sup.rotran
        fits[label] = {"n_CA_pairs": len(ids), "RMSD_A": round(sup.rms, 3), "rotation": rot.tolist(), "translation": trans.tolist()}
        for i in range(1, 252):
            if i in monomer and i in dimer and "CA" in monomer[i] and "CA" in dimer[i]:
                displacement_rows.append({"fit": label, "residue": i,
                    "CA_displacement_A": round(float(np.linalg.norm(monomer[i]["CA"].coord-(dimer[i]["CA"].coord@rot+trans))), 3)})
    with (out/"domain_fit_displacements.tsv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(displacement_rows[0]), delimiter="\t")
        writer.writeheader(); writer.writerows(displacement_rows)
    (out/"domain_fits.json").write_text(json.dumps(fits, indent=2)+"\n")

    rows = []
    sphere_store = {}
    for name, (state, chains) in definitions.items():
        model = structures[state]
        residues = [r for r in protein_residues(model) if r.parent.id in chains]
        protein_atoms = heavy(residues)
        xyz = coords(protein_atoms)
        dna = coords([a for c in model if any(r.resname in ("DA", "DC", "DG", "DT") for r in c)
                      for a in c.get_atoms() if a.element not in ("H", "D")])
        partner = coords(heavy([r for r in protein_residues(model) if r.parent.id not in chains]))
        folder = inputs/f"{name}_out"
        info = (folder/f"{name}_info.txt").read_text()
        pieces = re.split(r"Pocket\s+(\d+)\s*:", info)
        for i in range(1, len(pieces), 2):
            number = int(pieces[i]); descr = pieces[i+1]
            metrics = {}
            for line in descr.splitlines():
                if ":" in line:
                    key, value = line.split(":", 1)
                    try: metrics[key.strip()] = float(value.strip())
                    except ValueError: pass
            sphere_file = folder/f"pockets/pocket{number}_vert.pqr"
            spheres = read_spheres(sphere_file)
            if not len(spheres):
                raise RuntimeError(f"No spheres parsed: {sphere_file}")
            sphere_store[(name, number)] = spheres
            center = spheres.mean(axis=0)
            distances = cdist(xyz, spheres).min(axis=1)
            #independent of fpocket's pocket*_atm file definition.
            lining = sorted({residue_key(protein_atoms[j].parent) for j in np.where(distances <= 5.0)[0]})
            linker = [k for k in lining if 133 <= int(re.search(r"(\d+)", k).group(1)) <= 159]
            dna_contacts = [k for k in lining if all_annotations[state][k]["dna_distance_A"] <= 4.5]
            interface = [k for k in lining if all_annotations[state][k]["partner_distance_A"] is not None and all_annotations[state][k]["partner_distance_A"] <= 4.5]
            res118 = coords(heavy([r for r in residues if r.id[1] == 118]))
            linker_atoms = coords(heavy([r for r in residues if 133 <= r.id[1] <= 159]))
            min118 = float(cdist(spheres, res118).min()) if len(res118) else None
            minlinker = float(cdist(spheres, linker_atoms).min()) if len(linker_atoms) else None
            dnamin = cdist(spheres, dna).min(axis=1)
            partner_min = cdist(spheres, partner).min(axis=1) if len(partner) else None
            row = {"receptor": name, "pocket": number,
                   "score": metrics.get("Score"), "druggability_score": metrics.get("Druggability Score"),
                   "volume_A3": metrics.get("Volume"), "n_spheres": len(spheres),
                   "center_x": round(float(center[0]),3), "center_y": round(float(center[1]),3), "center_z": round(float(center[2]),3),
                   "min_sphere_to_res118_A": round(min118,3) if min118 is not None else None,
                   "min_sphere_to_linker_A": round(minlinker,3) if minlinker is not None else None,
                   "min_sphere_to_DNA_A": round(float(dnamin.min()),3),
                   "fraction_spheres_within_3A_DNA": round(float((dnamin < 3).mean()),3),
                   "min_sphere_to_removed_partner_A": round(float(partner_min.min()),3) if partner_min is not None else None,
                   "fraction_spheres_within_2A_removed_partner": round(float((partner_min < 2).mean()),3) if partner_min is not None else None,
                   "linker_residues": ";".join(linker), "interface_residues": ";".join(interface),
                   "DNA_contact_residues": ";".join(dna_contacts), "lining_residues_5A": ";".join(lining),
                   "sphere_span_A": np.round(np.ptp(spheres, axis=0), 3).tolist(),
                   "sphere_file": str(sphere_file.relative_to(ROOT))}
            rows.append(row)
    (out/"pockets.json").write_text(json.dumps(rows, indent=2)+"\n")
    with (out/"pockets.tsv").open("w") as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader();writer.writerows(rows)
    config = yaml.safe_load((args.source/"config.yaml").read_text())
    pocket = config["pockets"]["dimerization"]
    center = np.array([pocket["center"][v] for v in "xyz"])
    size = [pocket["box_size"][v] for v in "xyz"]
    dna = coords([a for c in structures["monomer"] if c.id in ["A", "B"] for a in c.get_atoms() if a.element not in ("H", "D")])
    existing = {"center": center.tolist(), "size": size, **box_metrics(center,size,dna)}
    for row in rows:
        if row["receptor"] == "1REP_monomer":
            existing[f"pocket_{row['pocket']}_sphere_fraction_in_box"] = box_metrics(center,size,dna,sphere_store[(row["receptor"],row["pocket"])])["fraction_pocket_sphere_centers_in_box"]
    provenance = {"source_files": {str(v): hashlib.sha256(v.read_bytes()).hexdigest() for v in source_paths.values()},
                  "config_file": str(args.source/"config.yaml"),
                  "config_sha256": hashlib.sha256((args.source/"config.yaml").read_bytes()).hexdigest(),
                  "fpocket_executable": args.fpocket, "fpocket_parameters": "defaults; protein heavy atoms only; no DNA",
                  "DNA_contact_cutoff_A": 4.5, "lining_neighborhood_cutoff_A": 5.0,
                  "existing_box": existing,
                  "caveats": ["Cavities are detected after DNA removal, then checked against DNA in the original complex.",
                              "Isolated dimer protomers retain the dimer conformation and are not active monomer models.",
                              "Allosteric action and direction of state stabilization are untested.",
                              "Missing residues are not rebuilt; coordinates retain each source's frame.",
                              "Sphere centers are cavity samples, not ligand atoms or an explicit pocket boundary."]}
    (out/"provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")
    print("Detected cavities:", {k: sum(r['receptor']==k for r in rows) for k in definitions})
    for row in rows:
        if row["min_sphere_to_res118_A"] < 6 or row["min_sphere_to_linker_A"] < 6:
            print(row["receptor"], row["pocket"], "score", row["score"], "drug", row["druggability_score"],
                  "118", row["min_sphere_to_res118_A"], "linker", row["min_sphere_to_linker_A"], "DNA", row["min_sphere_to_DNA_A"],
                  "center", [row[f'center_{a}'] for a in 'xyz'])


if __name__ == "__main__":
    main()
