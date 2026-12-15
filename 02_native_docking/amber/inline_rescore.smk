"""Included by the main Snakefile only when amber_rescore.enabled is true."""
from amber_workflow import load_settings, prepare_system, md_stage, mmgbsa
from amber_inline import read_hits, export_pose
from copy import deepcopy
import yaml

INLINE_ROOT = f"{RESULTS_DIR}/amber_rescore"
INLINE_SETTINGS_FILE = config["amber_rescore"].get("settings_file", "amber/config.yaml")
INLINE_PROTOCOL = load_settings(INLINE_SETTINGS_FILE)
INLINE_MAX = config["amber_rescore"].get("max_compounds", 10)
INLINE_ENGINE = config["amber_rescore"].get("pose_engine", "vina")
if isinstance(INLINE_MAX, bool) or not isinstance(INLINE_MAX, int) or INLINE_MAX < 1:
    raise ValueError("amber_rescore.max_compounds must be a positive integer")
if INLINE_ENGINE not in ("vina", "gnina"):
    raise ValueError("amber_rescore.pose_engine must be vina or gnina")
INLINE_REPS = list(range(INLINE_PROTOCOL["replicates"]))
INLINE_PREVIOUS = {"heat": "min", "equilibrate": "heat", "production": "equilibrate"}

checkpoint inline_amber_shortlist:
    input:
        f"{RESULTS_DIR}/top_hits.csv"
    output:
        f"{INLINE_ROOT}/md_candidates.csv"
    params:
        maximum=INLINE_MAX
    shell:
        "python scripts/amber_inline.py shortlist {input:q} {output:q} {params.maximum}"

def inline_candidate_ids(wildcards):
    table = checkpoints.inline_amber_shortlist.get().output[0]
    return [row["id"] for row in read_hits(table)]

def inline_candidate_table(wildcards):
    return checkpoints.inline_amber_shortlist.get().output[0]

rule inline_amber_settings:
    input:
        INLINE_SETTINGS_FILE
    output:
        settings=f"{INLINE_ROOT}/runtime_settings.yaml",
        screen=f"{INLINE_ROOT}/runtime_screen.yaml"
    params:
        effective_config=config
    run:
        exported = deepcopy(params.effective_config)
        base = Path.cwd()
        for protein in exported["proteins"].values():
            for item in [protein, *protein.get("pockets", {}).values(), *protein.get("receptor_states", {}).values()]:
                if item.get("receptor_pdb"):
                    item["receptor_pdb"] = str((base / item["receptor_pdb"]).resolve())
        exported["compounds_csv"] = str((base / exported["compounds_csv"]).resolve())
        Path(output.screen).parent.mkdir(parents=True, exist_ok=True)
        Path(output.screen).write_text(yaml.safe_dump(exported, sort_keys=False))
        settings = yaml.safe_load(Path(input[0]).read_text())
        settings["screen_config"] = str(Path(output.screen).resolve())
        settings["complexes_csv"] = None
        Path(output.settings).write_text(yaml.safe_dump(settings, sort_keys=False))

rule inline_amber_pose:
    input:
        candidates=inline_candidate_table,
        docked=f"{RESULTS_DIR}/{INLINE_ENGINE}/{{compound}}_docked.pdbqt",
        prepared_pdbqt=(f"{GNINA_LIGAND_ROOT}/{{compound}}.pdbqt" if INLINE_ENGINE == "gnina"
                        else f"{LIGAND_ROOT}/{{compound}}.pdbqt"),
        mol=f"{LIGAND_ROOT}/{{compound}}.mol"
    output:
        sdf=f"{INLINE_ROOT}/complexes/{{compound}}/ligand.sdf",
        metadata=f"{INLINE_ROOT}/complexes/{{compound}}/pose.json"
    run:
        if wildcards.compound not in [row["id"] for row in read_hits(input.candidates)]:
            raise ValueError("Compound was not shortlisted for MD")
        export_pose(input.docked, input.prepared_pdbqt, input.mol, output.sdf, output.metadata)

rule inline_amber_prepare:
    input:
        sdf=rules.inline_amber_pose.output.sdf,
        metadata=rules.inline_amber_pose.output.metadata,
        settings=rules.inline_amber_settings.output.settings,
        screen=rules.inline_amber_settings.output.screen,
        receptor=RECEPTOR_PDB
    output:
        top=f"{INLINE_ROOT}/complexes/{{compound}}/system/system.prmtop",
        coordinates=f"{INLINE_ROOT}/complexes/{{compound}}/system/system.inpcrd",
        complex_top=f"{INLINE_ROOT}/complexes/{{compound}}/system/complex.prmtop",
        receptor_top=f"{INLINE_ROOT}/complexes/{{compound}}/system/receptor.prmtop",
        ligand_top=f"{INLINE_ROOT}/complexes/{{compound}}/system/ligand.prmtop",
        provenance=f"{INLINE_ROOT}/complexes/{{compound}}/system/provenance.json"
    run:
        import json
        settings = load_settings(input.settings)
        charge = json.loads(Path(input.metadata).read_text())["net_charge"]
        prepare_system(settings, Path(output.top).parent, input.receptor, input.sdf, charge)

rule inline_amber_minimize:
    input:
        top=rules.inline_amber_prepare.output.top,
        coordinates=rules.inline_amber_prepare.output.coordinates,
        settings=rules.inline_amber_settings.output.settings
    output:
        restart=f"{INLINE_ROOT}/complexes/{{compound}}/rep{{replicate}}/min.rst7",
        done=f"{INLINE_ROOT}/complexes/{{compound}}/rep{{replicate}}/min.done.json"
    resources:
        gpu=int(INLINE_PROTOCOL["md_engine"] == "pmemd.cuda")
    run:
        settings = load_settings(input.settings)
        md_stage(settings, Path(output.restart).parent, Path(input.top).parent, "min", int(wildcards.replicate))

rule inline_amber_dynamics:
    input:
        previous=lambda wc: f"{INLINE_ROOT}/complexes/{wc.compound}/rep{wc.replicate}/{INLINE_PREVIOUS[wc.stage]}.rst7",
        done=lambda wc: f"{INLINE_ROOT}/complexes/{wc.compound}/rep{wc.replicate}/{INLINE_PREVIOUS[wc.stage]}.done.json",
        top=rules.inline_amber_prepare.output.top,
        coordinates=rules.inline_amber_prepare.output.coordinates,
        settings=rules.inline_amber_settings.output.settings
    output:
        restart=f"{INLINE_ROOT}/complexes/{{compound}}/rep{{replicate}}/{{stage}}.rst7",
        trajectory=f"{INLINE_ROOT}/complexes/{{compound}}/rep{{replicate}}/{{stage}}.nc",
        done=f"{INLINE_ROOT}/complexes/{{compound}}/rep{{replicate}}/{{stage}}.done.json"
    wildcard_constraints:
        stage="heat|equilibrate|production"
    resources:
        gpu=int(INLINE_PROTOCOL["md_engine"] == "pmemd.cuda")
    run:
        settings = load_settings(input.settings)
        md_stage(settings, Path(output.restart).parent, Path(input.top).parent, wildcards.stage, int(wildcards.replicate))

rule inline_amber_mmgbsa:
    input:
        trajectories=lambda wc: expand(f"{INLINE_ROOT}/complexes/{wc.compound}/rep{{replicate}}/production.nc", replicate=INLINE_REPS),
        done=lambda wc: expand(f"{INLINE_ROOT}/complexes/{wc.compound}/rep{{replicate}}/production.done.json", replicate=INLINE_REPS),
        top=rules.inline_amber_prepare.output.top,
        complex_top=rules.inline_amber_prepare.output.complex_top,
        receptor_top=rules.inline_amber_prepare.output.receptor_top,
        ligand_top=rules.inline_amber_prepare.output.ligand_top,
        settings=rules.inline_amber_settings.output.settings
    output:
        f"{INLINE_ROOT}/complexes/{{compound}}/mmgbsa.json"
    run:
        mmgbsa(load_settings(input.settings), INLINE_ROOT, wildcards.compound)
