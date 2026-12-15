"""Shared target selection and validation for the launcher and Snakemake."""
import csv
from copy import deepcopy
from math import isfinite
from pathlib import Path
import re

PROTEIN_NAMES = ("RepE", "RepA")
RECEPTOR_STATES = ("monomer", "dimer")
AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWYX")


def normalize_config(config):
    """Accept older RepE-only configs without treating them as RepA inputs."""
    config = deepcopy(config)
    if "proteins" not in config:
        config["proteins"] = {"RepE": {
            "receptor_pdb": config.pop("receptor_pdb", None),
            "sequence": config.pop("repe_sequence", None),
            "pockets": config.pop("pockets", {}),
        }}
    config.setdefault("active_protein", "RepE")
    for name in PROTEIN_NAMES:
        config["proteins"].setdefault(name, {"receptor_pdb": None, "sequence": None, "pockets": {}})
    return config


def validate_sequence(sequence):
    if not isinstance(sequence, str):
        raise ValueError("A native protein sequence is required for Boltz-2.")
    sequence = "".join(sequence.split()).upper()
    if not sequence:
        raise ValueError("The native protein sequence cannot be empty.")
    invalid = set(sequence) - AMINO_ACIDS
    if invalid:
        raise ValueError("Invalid protein sequence characters: " + ", ".join(sorted(invalid)))
    return sequence


def read_sequence_input(value):
    """Read a native sequence entered directly or from a single-record FASTA file."""
    value = value.strip()
    path = Path(value).expanduser()
    # Long amino-acid sequences exceed common filesystem filename limits.
    if len(value) < 240 and "\n" not in value and path.is_file():
        value = path.read_text()
    if value.lstrip().startswith(">"):
        lines = value.splitlines()
        if sum(line.lstrip().startswith(">") for line in lines) != 1:
            raise ValueError("Supply a FASTA file containing exactly one protein sequence.")
        value = "".join(line.strip() for line in lines if not line.lstrip().startswith(">"))
    return validate_sequence(value)


def validate_receptor(value, base_dir=Path(".")):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("A protein-only receptor PDB is required for this protein/pocket.")
    path = Path(value).expanduser()
    resolved = path if path.is_absolute() else Path(base_dir)/path
    if path.suffix.lower() != ".pdb":
        raise ValueError("Use a protein-only .pdb receptor file for Meeko preparation.")
    if not resolved.is_file():
        raise ValueError(f"Receptor file not found: {resolved}")
    if not any(line.startswith("ATOM  ") for line in resolved.read_text().splitlines()):
        raise ValueError(f"Receptor contains no ATOM records: {resolved}")
    return str(path)


def validate_pocket_name(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("Pocket names must start with a letter/number and use letters, numbers, _, - or .")
    return name


def resolve_screen(config, base_dir=Path(".")):
    config = normalize_config(config)
    name = config["active_protein"]
    if name not in PROTEIN_NAMES:
        raise ValueError("Select active_protein=RepE or active_protein=RepA.")
    protein = config["proteins"][name]
    try:
        sequence = validate_sequence(protein.get("sequence"))
    except ValueError as exc:
        raise ValueError(f"{name}: {exc} Configure this protein in config.yaml.") from exc
    pocket_name = config.get("active_pocket")
    pockets = protein.get("pockets", {})
    if pocket_name not in pockets:
        raise ValueError(f"No pocket {pocket_name!r} configured for {name}. Select or create a {name} pocket using launch_screen.py.")
    validate_pocket_name(pocket_name)
    pocket = pockets[pocket_name]
    state = pocket.get("receptor_state", "monomer")
    if state not in RECEPTOR_STATES:
        raise ValueError(f"Unknown receptor state {state!r}; choose monomer or dimer.")
    selected_state = config.get("active_receptor_state")
    if selected_state is not None and selected_state != state:
        raise ValueError(f"{name}/{pocket_name} belongs to {state}, not {selected_state}. Select a pocket in the chosen form's coordinate frame.")
    for field in ("center", "box_size"):
        for axis in "xyz":
            try:
                value = float(pocket[field][axis])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{name}/{pocket_name}: {field}.{axis} must be a number.") from exc
            if not isfinite(value) or (field == "box_size" and value <= 0):
                raise ValueError(f"{name}/{pocket_name}: {field}.{axis} must be finite" + (" and positive." if field == "box_size" else "."))
    try:
        receptor = validate_receptor(pocket.get("receptor_pdb") or protein.get("receptor_pdb"), base_dir)
    except ValueError as exc:
        raise ValueError(f"{name}/{pocket_name}: {exc}") from exc
    if "receptor_state" in pocket:
        path = Path(receptor)
        path = path if path.is_absolute() else Path(base_dir)/path
        chains = {line[21:22] for line in path.read_text().splitlines()
                  if line.startswith("ATOM  ") and line[12:16].strip() == "CA"}
        expected = 2 if state == "dimer" else 1
        if len(chains) != expected:
            raise ValueError(f"{name}/{pocket_name}: {state} requires {expected} protein chains; found {len(chains)} in {receptor}.")
    results = f"results/{name}/{state}/{pocket_name}" if "receptor_state" in pocket else f"results/{name}/{pocket_name}"
    return {"protein_name": name, "pocket_name": pocket_name, "pocket": pocket,
            "receptor_state": state, "protein_copies": 2 if state == "dimer" else 1,
            "receptor_pdb": receptor, "sequence": sequence,
            "results_dir": results}


def load_compounds_csv(path):
    """Never overwrite conflicting library rows through duplicate dictionary keys."""
    compounds = {}
    with Path(path).open() as handle:
        reader = csv.DictReader(handle)
        if not {'id', 'smiles'} <= set(reader.fieldnames or []):
            raise ValueError('Compound CSV must contain id and smiles columns')
        for number, row in enumerate(reader, 2):
            name, smiles = row['id'], row['smiles']
            if not name or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', name):
                raise ValueError(f'Unsafe or empty compound ID on CSV line {number}')
            if name in compounds:
                raise ValueError(f'Duplicate compound ID {name!r} on CSV line {number}; run scripts/prepare_screen_library.py first')
            if not smiles or not smiles.strip():
                raise ValueError(f'Empty SMILES for {name!r} on CSV line {number}')
            compounds[name] = smiles
    return compounds
