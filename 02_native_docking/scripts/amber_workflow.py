#!/usr/bin/env python3
"""Optional AMBER pilot; all subprocesses fail loudly and retain their logs.

Inputs and MD results remain separate from the existing screening outputs.
No energy, trajectory, or successful simulation is fabricated by local checks.
"""
import argparse
import csv
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from screen_config import resolve_screen

HISTIDINES = {"HID": "HIS", "HIE": "HIS", "HIP": "HIS"}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def load_settings(path):
    settings = yaml.safe_load(Path(path).read_text())
    if settings.get("sequence_policy") != "preserve_input":
        raise ValueError("Only preserve_input is supported: supply a separately reviewed native model to change sequence.")
    for key in ("replicates", "conformers_per_pocket", "seed", "mmgbsa_interval"):
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("heat_ps", "equilibrate_ps", "production_ns", "timestep_ps",
                "save_interval_ps", "water_buffer_angstrom", "pocket_margin_angstrom"):
        if not math.isfinite(float(settings[key])) or float(settings[key]) <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if settings["timestep_ps"] > 0.002:
        raise ValueError("This protocol permits at most a 2 fs timestep; hydrogen mass repartitioning is not implemented")
    if not 0 <= settings["cluster_discard_fraction"] < 1:
        raise ValueError("cluster_discard_fraction must be in [0, 1)")
    salt = float(settings["mmgbsa_salt_molar"])
    if not math.isfinite(salt) or salt < 0:
        raise ValueError("mmgbsa_salt_molar must be finite and nonnegative")
    if settings["md_engine"] not in ("pmemd.cuda", "pmemd", "sander"):
        raise ValueError("Choose pmemd.cuda, pmemd or sander explicitly")
    settings["steps"] = {
        "heat": steps(settings["heat_ps"], settings["timestep_ps"]),
        "equilibrate": steps(settings["equilibrate_ps"], settings["timestep_ps"]),
        "production": steps(1000 * settings["production_ns"], settings["timestep_ps"]),
    }
    settings["save_steps"] = steps(settings["save_interval_ps"], settings["timestep_ps"])
    if settings["steps"]["production"] < settings["save_steps"]:
        raise ValueError("Production must contain at least one saved frame")
    return settings


def steps(duration, dt):
    count = duration / dt
    if count < 1 or not math.isclose(count, round(count), rel_tol=0, abs_tol=1e-6):
        raise ValueError("Durations must be positive integer multiples of timestep_ps")
    return round(count)


def screen_inputs(settings):
    cfg_path = Path(settings["screen_config"]).resolve()
    config = yaml.safe_load(cfg_path.read_text())
    screen = resolve_screen(config, cfg_path.parent)
    screen["receptor_pdb"] = str((cfg_path.parent / screen["receptor_pdb"]).resolve())
    return config, screen, cfg_path.parent


def residues(path):
    """Ordered PDB residues, retaining original chain IDs and insertion codes."""
    groups = []
    seen = {}
    for line in Path(path).read_text().splitlines():
        if not line.startswith("ATOM  "):
            continue
        if line[16:17] not in (" ", "A"):
            raise ValueError(f"Resolve alternate atom locations before MD: {path}")
        key = (line[21:22], line[22:27])
        if key not in seen:
            seen[key] = len(groups)
            groups.append({"key": key, "name": line[17:20].strip(), "lines": [], "atoms": {}})
        residue = groups[seen[key]]
        atom = line[12:16].strip()
        if atom in residue["atoms"]:
            raise ValueError(f"Duplicate atom {key}/{atom}; resolve alternate locations first")
        residue["lines"].append(line)
        residue["atoms"][atom] = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    if not groups or any("CA" not in r["atoms"] for r in groups):
        raise ValueError(f"A protein-only PDB with one CA per residue is required: {path}")
    return groups


def canonical_name(name):
    return HISTIDINES.get(name, name)


def rigid_fit(mobile, target):
    mobile, target = np.asarray(mobile), np.asarray(target)
    a, b = mobile.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((mobile - a).T @ (target - b))
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(u @ vt)
    rotation = u @ correction @ vt
    return rotation, b - a @ rotation


def require_review(settings):
    if settings.get("preparation_reviewed") is not True:
        raise ValueError("Set preparation_reviewed=true only after reviewing sequence, protonation, termini, gaps and cofactors; see amber/README.md")


def run(command, directory, log):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    executable = shutil.which(command[0])
    if not executable:
        raise RuntimeError(f"Missing executable {command[0]}; activate its environment. No fallback engine will be used.")
    with (directory / log).open("w") as fh:
        subprocess.run([executable, *map(str, command[1:])], cwd=directory,
                       stdout=fh, stderr=subprocess.STDOUT, check=True)


def validate_pdb(path):
    raw = Path(path).read_text().splitlines()
    if any(line.startswith("HETATM") for line in raw):
        raise ValueError("This pilot requires a reviewed protein-only PDB; cofactors/waters need explicit preparation")
    groups = residues(path)
    # A TER or residue-number discontinuity can denote an unresolved internal gap.
    # Do not allow tleap to silently join across it.
    for prev, cur in zip(groups, groups[1:]):
        if prev["key"][0] == cur["key"][0]:
            if "C" not in prev["atoms"] or "N" not in cur["atoms"]:
                raise ValueError("Missing backbone atoms; review/complete the receptor first")
            distance = np.linalg.norm(prev["atoms"]["C"] - cur["atoms"]["N"])
            if distance > 2.0:
                raise ValueError(f"Internal chain break {prev['key']} to {cur['key']} ({distance:.2f} A); supply a reviewed complete model before MD")
    return groups


def write_protocols(directory, settings, seed):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    mask = "!:WAT,Na+,Cl- & !@H="
    (directory / "min.in").write_text(
        "Restrained minimization\n&cntrl\n imin=1, maxcyc=5000, ncyc=2500,\n"
        " ntb=1, cut=9.0, ntr=1, restraint_wt=5.0,\n"
        f" restraintmask='{mask}',\n/\n")
    for stage in ("heat", "equilibrate", "production"):
        heating = stage == "heat"
        pressure = stage != "heat"
        restraint = 2.0 if heating else (1.0 if stage == "equilibrate" else 0.0)
        lines = [f"{stage}: exploratory pilot", "&cntrl", " imin=0,",
                 f" irest={0 if heating else 1}, ntx={1 if heating else 5},",
                 f" nstlim={settings['steps'][stage]}, dt={settings['timestep_ps']},",
                 " ntc=2, ntf=2, cut=9.0,",
                 f" ntb={2 if pressure else 1}, ntp={1 if pressure else 0},",
                 " ntt=3, gamma_ln=2.0, temp0=300.0,",
                 f" ig={seed}, ntpr=500, ntwr=5000,",
                 f" ntwx={settings['save_steps']}, ioutfm=1, iwrap=0,",
                 f" ntr={int(restraint > 0)},"]
        if pressure:
            lines.append(" pres0=1.0, taup=2.0, barostat=2,")
        if restraint:
            lines += [f" restraint_wt={restraint}, restraintmask='{mask}',"]
        if heating:
            lines += [" tempi=0.0, nmropt=1,"]
        lines.append("/")
        if heating:
            lines += [f"&wt type='TEMP0', istep1=0, istep2={settings['steps'][stage]}, value1=0.0, value2=300.0 /",
                      "&wt type='END' /"]
        (directory / f"{stage}.in").write_text("\n".join(lines) + "\n")


def prepare_system(settings, directory, receptor, ligand_sdf=None, charge=None):
    require_review(settings)
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    source = Path(receptor).resolve()
    original = validate_pdb(source)
    _, selected, _ = screen_inputs(settings)
    expected = residues(selected["receptor_pdb"])
    if ([canonical_name(r["name"]) for r in original] != [canonical_name(r["name"]) for r in expected]
            or len({r["key"][0] for r in original}) != selected["protein_copies"]):
        raise ValueError("Complex receptor must match the selected protein sequence and chain count")
    shutil.copyfile(source, directory / "source.pdb")
    run(["pdb4amber", "-i", "source.pdb", "-o", "receptor.pdb"], directory, "pdb4amber.log")
    # Refuse dropped/added residues, including sequence changes at termini.
    original, prepared = residues(source), residues(directory / "receptor.pdb")
    if [canonical_name(x['name']) for x in original] != [canonical_name(x['name']) for x in prepared]:
        raise ValueError("pdb4amber changed the residue sequence; inspect pdb4amber.log")
    leap = ["source leaprc.protein.ff19SB", "source leaprc.water.opc", "set default PBRadii mbondi2"]
    if ligand_sdf:
        from rdkit import Chem
        supplier = Chem.SDMolSupplier(str(Path(ligand_sdf).resolve()), removeHs=False)
        mols = list(supplier)
        if len(mols) != 1 or mols[0] is None or not mols[0].GetNumConformers() or not mols[0].GetConformer().Is3D():
            raise ValueError("Supply exactly one reviewed 3D ligand pose in SDF, with bond orders and hydrogens")
        if not any(a.GetAtomicNum() == 1 for a in mols[0].GetAtoms()):
            raise ValueError("Explicit ligand hydrogens are required; review protonation first")
        if sum(a.GetFormalCharge() for a in mols[0].GetAtoms()) != charge:
            raise ValueError("net_charge disagrees with ligand SDF formal charges")
        shutil.copyfile(ligand_sdf, directory / "ligand.sdf")
        run(["antechamber", "-i", "ligand.sdf", "-fi", "sdf", "-o", "ligand.mol2", "-fo", "mol2",
             "-at", "gaff2", "-c", "bcc", "-nc", charge, "-rn", "LIG", "-s", "2"], directory, "antechamber.log")
        run(["parmchk2", "-i", "ligand.mol2", "-f", "mol2", "-o", "ligand.frcmod", "-s", "gaff2"], directory, "parmchk2.log")
        leap += ["source leaprc.gaff2", "loadamberparams ligand.frcmod", "ligand = loadmol2 ligand.mol2"]
    leap += ['receptor = loadpdb "receptor.pdb"']
    if ligand_sdf:
        leap += ["saveamberparm receptor receptor.prmtop receptor.inpcrd",
                 "saveamberparm ligand ligand.prmtop ligand.inpcrd",
                 "system = combine { receptor ligand }",
                 "saveamberparm system complex.prmtop complex.inpcrd"]
    else:
        leap += ["system = copy receptor"]
    leap += ["check system", f"solvateOct system OPCBOX {settings['water_buffer_angstrom']}",
             "addIonsRand system Na+ 0", "addIonsRand system Cl- 0",
             "saveamberparm system system.prmtop system.inpcrd", "savepdb system system.pdb", "quit"]
    (directory / "tleap.in").write_text("\n".join(leap) + "\n")
    run(["tleap", "-f", "tleap.in"], directory, "tleap.stdout.log")
    for name in ("system.prmtop", "system.inpcrd", "system.pdb"):
        if not (directory / name).is_file() or not (directory / name).stat().st_size:
            raise RuntimeError(f"tleap did not produce {name}; inspect logs")
    pose_check = validate_ligand_pose(mols[0], directory) if ligand_sdf else None
    validate_topologies(directory, ligand_sdf is not None)
    write_json(directory / "provenance.json", {
        "source_pdb": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "sequence_policy": "preserve_input", "settings": settings,
        "ligand_sdf": str(ligand_sdf) if ligand_sdf else None, "net_charge": charge,
        "ligand_pose_validation": pose_check,
        "force_fields": ["ff19SB", "OPC"] + (["GAFF2", "AM1-BCC"] if ligand_sdf else []),
        "salt": "neutralizing counterions only", "status": "prepared_not_simulated"})


def compare_heavy_atom_pose(before_elements, before, after_elements, after, tolerance=0.02):
    """Match atoms one-to-one by element and position, permitting atom renaming/order changes."""
    from collections import Counter
    from scipy.optimize import linear_sum_assignment
    before, after = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('Pose-check tolerance must be finite and positive')
    if (not before_elements or before.shape != (len(before_elements), 3)
            or after.shape != (len(after_elements), 3)
            or not np.isfinite(before).all() or not np.isfinite(after).all()):
        raise ValueError('Missing, malformed or nonfinite ligand coordinates')
    if Counter(before_elements) != Counter(after_elements):
        raise ValueError('Parameterization changed ligand heavy-atom count or elements')
    largest = 0.0
    for element in sorted(set(before_elements)):
        first = np.array([i for i, z in enumerate(before_elements) if z == element])
        second = np.array([i for i, z in enumerate(after_elements) if z == element])
        distances = np.linalg.norm(before[first, None, :] - after[None, second, :], axis=2)
        # Prioritize a complete matching within tolerance; among those, minimize distance.
        costs = np.where(distances <= tolerance,
                         distances / (len(first) * tolerance + 1), len(first) + 1)
        rows, cols = linear_sum_assignment(costs)
        largest = max(largest, float(distances[rows, cols].max()))
    if largest > tolerance:
        raise ValueError('Parameterization moved the docked heavy-atom pose; inspect ligand.inpcrd and ligand.mol2')
    return {'heavy_atoms': len(before_elements), 'maximum_displacement_A': largest,
            'tolerance_A': tolerance, 'matching': 'one-to-one, element-aware; no structural alignment'}


def validate_ligand_pose(molecule, directory):
    """Read AMBER topology/restart files, avoiding RDKit's Tripos-only MOL2 parser."""
    import parmed as pmd
    directory = Path(directory)
    parameterized = pmd.load_file(str(directory / 'ligand.prmtop'),
                                  xyz=str(directory / 'ligand.inpcrd'))
    if (parameterized.coordinates is None
            or any(atom.atomic_number < 1 for atom in parameterized.atoms)):
        raise ValueError('Cannot identify ligand coordinates/elements from AMBER topology and restart')
    before_atoms = [atom for atom in molecule.GetAtoms() if atom.GetAtomicNum() > 1]
    after_atoms = [atom for atom in parameterized.atoms if atom.atomic_number > 1]
    report = compare_heavy_atom_pose(
        [atom.GetAtomicNum() for atom in before_atoms],
        [list(molecule.GetConformer().GetAtomPosition(atom.GetIdx())) for atom in before_atoms],
        [atom.atomic_number for atom in after_atoms],
        [parameterized.coordinates[atom.idx] for atom in after_atoms])
    report['reader'] = 'ParmEd: ligand.prmtop + ligand.inpcrd'
    write_json(directory / 'ligand_pose_validation.json', report)
    return report


def validate_topologies(directory, has_ligand):
    """Check consistent atom order/charges, not just tleap process exit status."""
    import parmed as pmd
    directory = Path(directory)
    solvated = pmd.load_file(str(directory / "system.prmtop"))
    if has_ligand:
        complex_top = pmd.load_file(str(directory / "complex.prmtop"))
        receptor_top = pmd.load_file(str(directory / "receptor.prmtop"))
        ligand_top = pmd.load_file(str(directory / "ligand.prmtop"))
        expected = list(receptor_top.atoms) + list(ligand_top.atoms)
        if len(complex_top.atoms) != len(expected):
            raise ValueError("Complex topology atom count does not equal receptor plus ligand")
        signature = lambda atoms: [(a.name, a.type, round(a.charge, 5)) for a in atoms]
        if (signature(complex_top.atoms) != signature(expected)
                or signature(solvated.atoms[:len(expected)]) != signature(expected)):
            raise ValueError("Atom ordering/parameters differ between MM/GBSA topologies")
        if len(ligand_top.residues) != 1 or ligand_top.residues[0].name != "LIG":
            raise ValueError("Exactly one LIG residue is required")
    if abs(sum(a.charge for a in solvated.atoms)) > 0.02:
        raise ValueError("Solvated system is not neutral; inspect tleap ion/charge setup")


def md_stage(settings, directory, system, stage, replicate):
    require_review(settings)
    directory, system = Path(directory).resolve(), Path(system).resolve()
    write_protocols(directory, settings, settings["seed"] + replicate)
    previous = {"min": system / "system.inpcrd", "heat": directory / "min.rst7",
                "equilibrate": directory / "heat.rst7", "production": directory / "equilibrate.rst7"}[stage]
    cmd = [settings["md_engine"], "-O", "-i", f"{stage}.in", "-p", system / "system.prmtop",
           "-c", previous, "-ref", system / "system.inpcrd", "-o", f"{stage}.out",
           "-r", f"{stage}.rst7", "-inf", f"{stage}.mdinfo"]
    if stage != "min":
        cmd += ["-x", f"{stage}.nc"]
    run(cmd, directory, f"{stage}.stdout.log")
    output = (directory / f"{stage}.out").read_text()
    if not (directory / f"{stage}.rst7").is_file() or re.search(r"\b(?:NaN|Infinity)\b|vlimit exceeded", output, re.I):
        raise RuntimeError(f"Unstable or incomplete MD stage: {directory}/{stage}.out")
    if "TIMINGS" not in output:
        raise RuntimeError(f"MD termination not confirmed: inspect {directory}/{stage}.out")
    if stage != "min":
        nsteps = [int(x) for x in re.findall(r"NSTEP\s*=\s*(\d+)", output)]
        if not nsteps or max(nsteps) < settings["steps"][stage]:
            raise RuntimeError("MD did not reach the requested final step")
    write_json(directory / f"{stage}.done.json", {"stage": stage, "replicate": replicate,
               "engine": settings["md_engine"], "status": "completed", "command": list(map(str, cmd))})


def cluster(settings, root):
    _, screen, _ = screen_inputs(settings)
    root = Path(root).resolve()
    system = root / "receptor"
    directory = root / "ensemble"
    directory.mkdir(parents=True, exist_ok=True)
    source_residues = residues(screen["receptor_pdb"])
    center = np.array([screen["pocket"]["center"][a] for a in "xyz"])
    half_box = np.array([screen["pocket"]["box_size"][a] for a in "xyz"]) / 2
    indices = [i + 1 for i, residue in enumerate(source_residues)
               if any(np.all(np.abs(xyz - center) <= half_box + settings["pocket_margin_angstrom"])
                      for atom, xyz in residue["atoms"].items() if not atom.startswith("H"))]
    if len(indices) < 3:
        raise ValueError("Fewer than three pocket residues; inspect pocket coordinates")
    mask = ":" + ",".join(map(str, indices)) + "&!@H="
    frames = settings["steps"]["production"] // settings["save_steps"]
    first = int(frames * settings["cluster_discard_fraction"]) + 1
    if (frames - first + 1) * settings["replicates"] < settings["conformers_per_pocket"]:
        raise ValueError("Too few retained trajectory frames to cluster")
    commands = [f'parm "{system / "system.prmtop"}"', f'reference "{system / "system.inpcrd"}"']
    for rep in range(settings["replicates"]):
        trajectory = root / "apo" / f"rep{rep}" / "production.nc"
        commands += [f'trajin "{trajectory}" {first} last 1']
    commands += ["autoimage", "rms reference @CA out backbone_rmsd.dat", "strip :WAT,Na+,Cl-",
                 f"cluster pocket kmeans clusters {settings['conformers_per_pocket']} randompoint kseed {settings['seed']} "
                 f"rms nofit {mask} out assignments.dat summary summary.dat info clusters.info "
                 "repout representative repfmt pdb", "run"]
    (directory / "cluster.in").write_text("\n".join(commands) + "\n")
    run(["cpptraj", "-i", "cluster.in"], directory, "cpptraj.log")
    reps = sorted(directory.glob("representative.*.pdb"))
    if len(reps) != settings["conformers_per_pocket"]:
        raise RuntimeError("cpptraj did not produce the requested representatives")
    write_json(directory / "cluster.done.json", {"representatives": [str(p) for p in reps],
               "pocket_residue_indices": indices, "mask": mask,
               "discarded_fraction_per_replicate": settings["cluster_discard_fraction"],
               "warning": "Cluster representatives do not establish MD convergence or state switching"})


def export_ensemble(settings, root):
    config, screen, base = screen_inputs(settings)
    root = Path(root).resolve()
    ensemble = root / "ensemble"
    info = json.loads((ensemble / "cluster.done.json").read_text())
    original = residues(screen["receptor_pdb"])
    target = np.array([r["atoms"]["CA"] for r in original])
    pocket_indices = np.array(info["pocket_residue_indices"]) - 1
    records = []
    for index, filename in enumerate(info["representatives"]):
        mobile = residues(filename)
        if [canonical_name(r["name"]) for r in mobile] != [canonical_name(r["name"]) for r in original]:
            raise ValueError("Representative sequence differs from source; refusing mismatched docking boxes")
        coordinates = np.array([r["atoms"]["CA"] for r in mobile])
        rotation, shift = rigid_fit(coordinates, target)
        aligned = coordinates @ rotation + shift
        center_shift = (aligned[pocket_indices] - target[pocket_indices]).mean(axis=0)
        new_center = np.array([screen["pocket"]["center"][a] for a in "xyz"]) + center_shift
        label = f"{screen['pocket_name']}_md_c{index:02d}"
        pdb = ensemble / f"{label}.pdb"
        lines, last_chain = [], None
        for source_residue, residue in zip(original, mobile):
            chain, residue_id = source_residue["key"]
            if last_chain is not None and chain != last_chain:
                lines.append("TER")
            for line in residue["lines"]:
                xyz = residue["atoms"][line[12:16].strip()] @ rotation + shift
                lines.append(line[:21] + chain + residue_id + line[27:30] +
                             ''.join(f"{value:8.3f}" for value in xyz) + line[54:])
            last_chain = chain
        pdb.write_text("\n".join(lines + ["TER", "END"]) + "\n")
        exported = deepcopy(config)
        pocket = deepcopy(screen["pocket"])
        pocket["receptor_pdb"] = str(pdb)
        pocket["receptor_state"] = screen["receptor_state"]
        pocket["center"] = {a: float(new_center[i]) for i, a in enumerate("xyz")}
        pocket["description"] = "AMBER pilot representative; retain input sequence; MD convergence and activity unvalidated"
        exported["proteins"][screen["protein_name"]]["pockets"][label] = pocket
        exported["active_pocket"] = label
        # Make all existing receptor paths/compound files portable within this checkout.
        for protein in exported["proteins"].values():
            for item in [protein, *protein.get("pockets", {}).values(), *protein.get("receptor_states", {}).values()]:
                if item.get("receptor_pdb"):
                    item["receptor_pdb"] = str((base / item["receptor_pdb"]).resolve())
        exported["compounds_csv"] = str((base / exported["compounds_csv"]).resolve())
        config_path = ensemble / f"{label}.yaml"
        config_path.write_text(yaml.safe_dump(exported, sort_keys=False))
        # Existing resolver verifies chain count and all box fields.
        resolve_screen(exported, base)
        records.append({"id": label, "pdb": str(pdb), "screen_config": str(config_path),
                        "center_shift_angstrom": center_shift.tolist(),
                        "ca_rmsd_angstrom": float(np.sqrt(np.mean(np.sum((aligned - target)**2, axis=1))))})
    write_json(ensemble / "manifest.json", {"protein": screen["protein_name"],
               "state": screen["receptor_state"], "source_pdb": screen["receptor_pdb"],
               "sequence_policy": settings["sequence_policy"], "conformers": records,
               "clustering": info, "pocket_name": screen["pocket_name"],
               "source_pocket": {key: screen["pocket"][key] for key in ("center", "box_size")},
               "source_sha256": hashlib.sha256(Path(screen["receptor_pdb"]).read_bytes()).hexdigest(),
               "visual_review_recommended": True})


def complex_records(settings):
    filename = settings.get("complexes_csv")
    if not filename:
        return {}
    path = Path(filename).resolve()
    with path.open() as fh:
        reader = csv.DictReader(fh)
        if not {"id", "receptor_pdb", "ligand_sdf", "net_charge"} <= set(reader.fieldnames or []):
            raise ValueError("Complex CSV requires id,receptor_pdb,ligand_sdf,net_charge")
        records = {}
        for row in reader:
            compound = row["id"]
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", compound) or compound in records:
                raise ValueError("Complex IDs must be unique safe identifiers")
            for key in ("receptor_pdb", "ligand_sdf"):
                row[key] = str((path.parent / row[key]).resolve())
                if not Path(row[key]).is_file():
                    raise ValueError(f"Missing complex input: {row[key]}")
            row["net_charge"] = int(row["net_charge"])
            records[compound] = row
    return records


def mmgbsa(settings, root, compound):
    directory = Path(root).resolve() / "complexes" / compound
    system = directory / "system"
    trajectories = [directory / f"rep{rep}" / "production.nc" for rep in range(settings["replicates"])]
    frames = settings["steps"]["production"] // settings["save_steps"]
    start = int(frames * settings["cluster_discard_fraction"]) + 1
    # Separate replicate estimates; do not treat correlated frames as independent replicates.
    results = []
    for rep, trajectory in enumerate(trajectories):
        out = directory / f"rep{rep}"
        n_receptor = len(residues(system / "source.pdb"))
        (out / "mmgbsa.in").write_text(
            "Exploratory endpoint estimate; entropy omitted\n&general\n"
            f" startframe={start}, endframe={frames}, interval={settings['mmgbsa_interval']},\n"
            f" receptor_mask=':1-{n_receptor}', ligand_mask=':{n_receptor + 1}',\n/\n&gb\n"
            f" igb=5, saltcon={settings['mmgbsa_salt_molar']},\n/\n")
        run(["MMPBSA.py", "-O", "-i", "mmgbsa.in", "-o", "mmgbsa.dat",
             "-eo", "mmgbsa_frames.csv", "-sp", system / "system.prmtop",
             "-cp", system / "complex.prmtop", "-rp", system / "receptor.prmtop",
             "-lp", system / "ligand.prmtop", "-y", trajectory], out, "mmgbsa.log")
        matches = re.findall(r"^DELTA TOTAL\s+([-+\d.eE]+)", (out / "mmgbsa.dat").read_text(), re.M)
        if len(matches) != 1 or not math.isfinite(float(matches[0])):
            raise ValueError("Cannot identify a unique finite MM/GBSA DELTA TOTAL")
        results.append(float(matches[0]))
    write_json(directory / "mmgbsa.json", {"id": compound, "replicate_means_kcal_mol": results,
               "mean_kcal_mol": float(np.mean(results)),
               "between_replicate_sd_kcal_mol": float(np.std(results, ddof=1)) if len(results) > 1 else None,
               "entropy_included": False, "rank_only_within_same_target_state_site_protocol": True,
               "warning": "Not an experimental affinity, dimerization effect, or PCN prediction"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "prepare", "md", "cluster", "export", "complex", "mmgbsa"])
    parser.add_argument("--config", default="amber/config.yaml")
    parser.add_argument("--root")
    parser.add_argument("--stage", choices=["min", "heat", "equilibrate", "production"])
    parser.add_argument("--replicate", type=int, default=0)
    parser.add_argument("--compound")
    args = parser.parse_args()
    settings = load_settings(args.config)
    _, screen, _ = screen_inputs(settings)
    root = Path(args.root or f"{screen['results_dir']}/amber_pilot")
    if args.action == "check":
        validate_pdb(screen["receptor_pdb"])
        print(json.dumps({"protein": screen["protein_name"], "state": screen["receptor_state"],
                          "receptor": screen["receptor_pdb"], "settings": settings,
                          "tools": {name: shutil.which(name) for name in
                                    ["pdb4amber", "tleap", "antechamber", "parmchk2", "cpptraj", "MMPBSA.py", settings["md_engine"]]}}, indent=2))
    elif args.action == "prepare":
        prepare_system(settings, root / "receptor", screen["receptor_pdb"])
    elif args.action == "complex":
        row = complex_records(settings)[args.compound]
        prepare_system(settings, root / "complexes" / args.compound / "system", row["receptor_pdb"], row["ligand_sdf"], row["net_charge"])
    elif args.action == "md":
        if args.stage is None or not 0 <= args.replicate < settings["replicates"]:
            parser.error("Supply --stage and a valid --replicate")
        if args.compound:
            directory = root / "complexes" / args.compound
            system = directory / "system"
        else:
            directory, system = root / "apo", root / "receptor"
        md_stage(settings, directory / f"rep{args.replicate}", system, args.stage, args.replicate)
    elif args.action == "cluster":
        cluster(settings, root)
    elif args.action == "export":
        export_ensemble(settings, root)
    elif args.action == "mmgbsa":
        mmgbsa(settings, root, args.compound)


if __name__ == "__main__":
    main()
