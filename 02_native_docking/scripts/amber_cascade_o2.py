"""AMBER receptor ensemble -> pooled Vina shortlist -> GNINA; no complex MD/Boltz.

Used by screen_o2.py for RepA or inspected repaired RepE receptors.
The existing AMBER workflow supplies trajectories, clustering and box transforms.
"""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
import yaml

import screen_o2 as base
from screen_config import load_compounds_csv
from screen_cascade import successful, select_vina_fraction, docking_summary

AA = dict(zip('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split(),
              'ARNDCQEGHILKMFPSTWYV'))


def review_inputs(targets, config, directory):
    """Record model assumptions and refuse incomplete or unreviewed receptors."""
    from amber_workflow import validate_pdb, canonical_name
    reviews = {}
    for target in targets:
        repair=None
        if target['protein']=='RepE':
            if not target.get('repair_review') or target['state'] not in ('monomer','dimer'):
                raise ValueError('RepE loop repair needs --reviewed-repe and an inspected receptor state')
            from repe_screen_review import validate_review
            repair,_=validate_review(target,directory)
        source = Path(directory) / target['receptor']
        groups = validate_pdb(source)
        chains = {}
        for residue in groups:
            if not {'N', 'CA', 'C', 'O'} <= set(residue['atoms']):
                raise ValueError(f'Missing backbone atoms: {source}/{residue["key"]}')
            chains.setdefault(residue['key'][0], []).append(residue)
        expected = 1 if target['state'] == 'monomer' else 2
        native_sequence=config['proteins'][target['protein']]['sequence']
        sequence=native_sequence
        if repair:
            if len(sequence)!=251 or sequence[117]!='R':
                raise ValueError('Expected native RepE R118 sequence; do not mutate Boltz input')
            if target['state']=='monomer':
                sequence=sequence[:117]+'P'+sequence[118:]
        if len(chains) != expected or any(''.join(AA[canonical_name(r['name'])] for r in chain) != sequence
                                          for chain in chains.values()):
            raise ValueError('Every receptor chain must match its complete reviewed sequence')
        cysteines = [r for r in groups if r['name'] == 'CYS']
        for index, left in enumerate(cysteines):
            if 'SG' not in left['atoms']:
                raise ValueError('Missing cysteine sulfur')
            for right in cysteines[index + 1:]:
                if 'SG' not in right['atoms'] or sum((left['atoms']['SG'] - right['atoms']['SG'])**2) < 9:
                    raise ValueError('Possible disulfide/missing sulfur requires explicit receptor preparation')
        reviews[target['name']] = {
            'source_sha256': base.digest(source), 'residues': len(groups), 'chains': len(chains),
            'sequence_matches_native': repair is None or target['state']=='dimer', 'backbone_continuity_checked': True,
            'mutation_policy':('Preserve crystallographic R118P; native R118 sequence retained for later Boltz' if target['state']=='monomer' else 'Preserve native R118 in both dimer chains') if repair else 'Native RepA',
            'assumptions': [f"Protein-only repaired RepE {target['state']}; inspected geometry and restrained equilibration" if repair else 'Protein-only predicted RepA structure; no DNA/cofactors supplied',
                            'Free termini, standard Amber protonation; no pH optimization',
                            'Reduced CYS; no SG pair within 3 A',
                            'ff19SB/OPC water and neutralizing counterions; preserve input sequence'],
            'limits': 'These preparation checks do not establish the oligomeric state, pocket activity or MD convergence.'}
    return reviews


def child_names(target, count):
    return [f"{target['name']}__c{index:02d}" for index in range(count)]


def prepare_md_configs(root, plan, config):
    from run_amber_ensemble import portable_config
    from amber_workflow import load_settings
    reviews = review_inputs(plan['targets'], config, root)
    for target in plan['targets']:
        if reviews[target['name']]['source_sha256'] != target['receptor_sha256']:
            raise ValueError('Frozen receptor changed before MD setup')
        folder = root / 'md' / target['name']
        folder.mkdir(parents=True, exist_ok=True)
        current = portable_config(config, root / 'code')
        current.update(active_protein=target['protein'], active_pocket=target['pocket'],
                       active_receptor_state=target['state'], compounds_csv=str(root / 'library/compounds.csv'))
        current['proteins'][target['protein']]['pockets'][target['pocket']]['receptor_pdb'] = str(root / target['receptor'])
        settings = deepcopy(plan['receptor_md_settings'])
        settings.update(screen_config=str(folder / 'screen.yaml'), preparation_reviewed=True,
                        conformers_per_pocket=plan['conformers_per_pocket'], complexes_csv=None,
                        seed=plan['seed'])
        (folder / 'screen.yaml').write_text(yaml.safe_dump(current, sort_keys=False))
        (folder / 'settings.yaml').write_text(yaml.safe_dump(settings, sort_keys=False))
        load_settings(folder / 'settings.yaml')
        base.write_json(folder / 'preparation_review.json', reviews[target['name']])


def bootstrap(root, plan, config):
    for program in ['snakemake', 'pdb4amber', 'tleap', 'cpptraj', 'pmemd.cuda']:
        if not shutil.which(program):
            raise ValueError(f'Missing AMBER ensemble executable: {program}')
    runtime = base.prepare_library(root, plan, config)
    prepare_md_configs(root, plan, config)
    prep = base.sbatch(root, plan, 'prepare', tasks=runtime['chunks'], workers=plan['prepare_workers'], count=plan['batch_size'])
    md_jobs = [base.sbatch(root, plan, 'ensemble', target=target['name']) for target in plan['targets']]
    assembly = base.sbatch(root, plan, 'assemble', dependency=':'.join(md_jobs))
    checked = base.sbatch(root, plan, 'preflight', dependency=f'{prep}:{assembly}', count=1)
    for target in plan['targets']:
        vina_jobs = [base.sbatch(root, plan, 'vina', target=name, dependency=checked,
                                tasks=runtime['chunks'], workers=plan['vina_workers_per_conformer'], count=plan['batch_size'])
                     for name in child_names(target, plan['conformers_per_pocket'])]
        selection = base.sbatch(root, plan, 'select', target=target['name'], dependency=':'.join(vina_jobs),
                                count=runtime['count'] * plan['conformers_per_pocket'])
        gnina_jobs = [base.sbatch(root, plan, 'gnina', target=name, dependency=selection,
                                 tasks=runtime['gnina_groups'], workers=plan['gnina_workers_per_conformer'],
                                 count=plan['batch_size'] * plan['gnina_group'])
                      for name in child_names(target, plan['conformers_per_pocket'])]
        base.sbatch(root, plan, 'finish', target=target['name'], dependency=':'.join(gnina_jobs),
                    count=runtime['count'] * plan['conformers_per_pocket'])
    base.write_json(root / 'submission_complete.json', {**runtime, 'receptor_MD': True,
                                                       'conformers_per_pocket': plan['conformers_per_pocket'],
                                                       'total_vina_dockings': runtime['count'] * len(plan['targets']) * plan['conformers_per_pocket']})


def ensemble_paths(root, target):
    from amber_workflow import load_settings, screen_inputs
    settings_file = root / 'md' / target['name'] / 'settings.yaml'
    settings = load_settings(settings_file)
    _, screen, _ = screen_inputs(settings)
    md_root = root / 'code' / screen['results_dir'] / 'amber_pilot'
    return settings_file, settings, screen, md_root


def run_ensemble(root, plan, target):
    from run_amber_ensemble import reusable
    settings_file, settings, screen, md_root = ensemble_paths(root, target)
    if not reusable(md_root, screen, settings):
        base.command('snakemake', '-s', root / 'code/amber/Snakefile', '--config',
                     f'settings_file={settings_file}', '--directory', root / 'code', '--cores', plan['cpus'], '--resources', 'gpu=1',
                     '--rerun-incomplete')
    if not reusable(md_root, screen, settings):
        raise ValueError('AMBER returned without a complete ensemble matching the source and protocol')
    from repe_screen_review import check_representatives
    check_representatives(root,plan,target,md_root)


def assemble(root, plan):
    from run_amber_ensemble import reusable, validate_manifest, local_artifact
    from amber_workflow import validate_pdb
    all_targets = []
    for parent in plan['targets']:
        _, settings, screen, md_root = ensemble_paths(root, parent)
        from repe_screen_review import check_representatives
        check_representatives(root,plan,parent,md_root)
        if not reusable(md_root, screen, settings):
            raise ValueError(f"Incomplete AMBER ensemble: {parent['name']}")
        manifest_path = md_root / 'ensemble/manifest.json'
        manifest = validate_manifest(manifest_path, screen)
        if len(manifest['conformers']) != plan['conformers_per_pocket']:
            raise ValueError('Wrong representative count; refusing a partial ensemble')
        for name, row in zip(child_names(parent, plan['conformers_per_pocket']), manifest['conformers']):
            source = local_artifact(row['pdb'], manifest_path.parent)
            validate_pdb(source)
            exported = yaml.safe_load(local_artifact(row['screen_config'], manifest_path.parent).read_text())
            pocket = exported['proteins'][parent['protein']]['pockets'][row['id']]
            target = deepcopy(parent)
            target.update(name=name, parent=parent['name'], md_receptor=str(source),
                          center=[float(pocket['center'][axis]) for axis in 'xyz'],
                          size=[float(pocket['box_size'][axis]) for axis in 'xyz'],
                          selection_csv=str(root / 'results' / parent['name'] / 'gnina_input_hits.csv'),
                          md_manifest=str(manifest_path), receptor_sha256=base.digest(source))
            output = root / 'results' / name
            output.mkdir(parents=True, exist_ok=True)
            base.command(sys.executable, root / 'code/scripts/prepare_receptor.py', source, output / 'receptor')
            all_targets.append(target)
    base.write_json(root / 'ensemble_targets.json', all_targets)


def pool_results(files, expected_ids, output):
    """One row per molecule, choosing its lowest finite affinity across conformers.

    All per-conformer CSVs and poses remain available, including individual failures.
    At least one successful score per conformer is required to rule out a dead engine.
    """
    expected = set(expected_ids)
    best = {cid: {'id': cid, 'status': 'ensemble_docking_failed', 'affinity': None,
                  'successful_conformers': 0} for cid in expected}
    sources = []
    for name, filename in files:
        seen = set()
        successes = 0
        with Path(filename).open() as handle:
            import csv
            for row in csv.DictReader(handle):
                cid = row['id']
                if cid not in expected or cid in seen:
                    raise ValueError('Unexpected or duplicate molecule ID in conformer results')
                seen.add(cid)
                if not successful([row]):
                    continue
                successes += 1
                count = best[cid]['successful_conformers'] + 1
                previous = best[cid]
                if previous['affinity'] is None or (float(row['affinity']), name) < (float(previous['affinity']), previous['best_conformer']):
                    best[cid] = {**row, 'best_conformer': name, 'successful_conformers': count}
                else:
                    best[cid]['successful_conformers'] = count
        if seen != expected:
            raise ValueError('Missing molecules in a conformer result CSV')
        if expected and not successes:
            raise ValueError(f'No successful finite scores for conformer {name}; inspect the engine logs')
        sources.append({'conformer': name, 'sha256': base.digest(filename)})
    if not sources:
        raise ValueError('No conformer results to pool')
    rows = [{**best[cid], 'conformer_count': len(sources)} for cid in sorted(best)]
    base.write_csv(output, rows)
    base.write_json(Path(output).with_suffix('.pooling.json'), {
        'rule': 'Lowest finite docking affinity per unique molecule; conformer name breaks ties',
        'molecules': len(rows), 'conformers': len(sources), 'sources': sources,
        'output_sha256': base.digest(output), 'status_counts': dict(Counter(r['status'] for r in rows)),
        'note': 'CNN fields, when present, belong to the best-affinity conformer, not an independently maximized CNN score.'})
    return rows


def worker(root, plan, config, stage, target_name, index):
    parent = next((item for item in plan['targets'] if item['name'] == target_name), None)
    if stage == 'bootstrap':
        return bootstrap(root, plan, config)
    if stage == 'prepare':
        return base.prepare_batch(root, plan, config, index)
    if stage == 'ensemble':
        if parent is None:
            raise ValueError('Unknown receptor MD target')
        return run_ensemble(root, plan, parent)
    if stage == 'assemble':
        return assemble(root, plan)
    targets = json.loads((root / 'ensemble_targets.json').read_text())
    if stage == 'preflight':
        return base.engine_preflight(root, plan, config, targets=targets)
    if stage in ('vina', 'gnina'):
        target = next((item for item in targets if item['name'] == target_name), None)
        if target is None:
            raise ValueError('Unknown receptor conformer')
        return base.dock_batch(root, plan, config, target, stage, index)
    if parent is None or stage not in ('select', 'finish'):
        raise ValueError('Unknown AMBER cascade stage or pocket')
    children = [item for item in targets if item['parent'] == parent['name']]
    if len(children) != plan['conformers_per_pocket']:
        raise ValueError('Missing or excess conformers')
    folder = root / 'results' / parent['name']
    library = root / 'library/compounds.csv'
    engine = 'vina' if stage == 'select' else 'gnina'
    expected = load_compounds_csv(library if engine == 'vina' else folder / 'gnina_input_hits.csv')
    inputs = []
    for child in children:
        base.combine_batches(root, child, engine, expected)
        inputs.append((child['name'], root / 'results' / child['name'] / f'{engine}_final_results.csv'))
    pool_results(inputs, expected, folder / f'{engine}_final_results.csv')
    from make_histogram import make_histogram
    make_histogram(folder / f'{engine}_final_results.csv', folder / f'{engine}_histogram.png',
                   f"{parent['name']}: {engine.upper()} best affinity across {len(children)} conformers")
    if stage == 'select':
        return select_vina_fraction(folder / 'vina_final_results.csv', library, folder / 'gnina_input_hits.csv', plan['top_percent'])
    summary = docking_summary(folder / 'vina_final_results.csv', folder / 'gnina_final_results.csv',
                              folder / 'docking_summary.json', parent['name'], receptor_md=True)
    summary.update(conformers=len(children), vina_docking_attempts=summary['vina_attempted'] * len(children),
                   gnina_docking_attempts=summary['gnina_attempted'] * len(children),
                   MD_manifests=sorted({item['md_manifest'] for item in children}))
    base.write_json(folder / 'docking_summary.json', summary)
    return summary
