#!/usr/bin/env python3
"""Freeze and submit a Vina -> selected GNINA screen, optionally after receptor MD.

Run `plan --run-dir SCRATCH_PATH`, inspect plan.json, then `submit --run-dir ...`.
The CPU bootstrap validates the raw library and submits bounded, dependent arrays.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from copy import deepcopy
import yaml
from screen_config import resolve_screen, load_compounds_csv
from screen_resources import memory_mb
from screen_cascade import select_vina_fraction, successful, docking_summary

REPO = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or sorted({key for row in rows for key in row}) or ['id', 'affinity', 'status']
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_csv(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle))


def command(*args, log=None):
    args = list(map(str, args))
    if log:
        with Path(log).open('w') as handle:
            subprocess.run(args, check=True, stdout=handle, stderr=subprocess.STDOUT)
    else:
        subprocess.run(args, check=True)


def make_plan(args):
    root = Path(args.run_dir).expanduser().resolve()
    if root.exists():
        raise ValueError(f'Refusing to reuse an existing run directory: {root}')
    if not math.isfinite(args.top_percent) or not 0 < args.top_percent <= 100:
        raise ValueError('top-percent must be greater than zero and at most 100')
    if min(args.batch_size, args.vina_workers, args.gnina_workers, args.prepare_workers, args.gnina_group, args.cpus) < 1:
        raise ValueError('Batch sizes, worker limits, and CPU count must be positive')
    import re
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', args.environment):
        raise ValueError('Use a conda environment name, without shell characters')
    if args.cpus > 20:
        raise ValueError('The short partition supports at most 20 CPUs per job')
    config = yaml.safe_load((REPO / 'config.yaml').read_text())
    targets = json.loads((REPO / 'PyMol/pocket_manifest.json').read_text())
    if len(targets) != 6 or len({r['name'] for r in targets}) != 6:
        raise ValueError('Expected the six curated pockets; inspect the pocket manifest')
    protein = getattr(args, 'protein', 'all')
    receptor_md = getattr(args, 'receptor_md', False)
    conformers = getattr(args, 'conformers', 3) if receptor_md else 1
    if isinstance(conformers, bool) or not isinstance(conformers, int) or conformers < 1:
        raise ValueError('Conformer count must be a positive integer')
    if protein != 'all':
        targets = [target for target in targets if target['protein'] == protein]
    requested=set(getattr(args,'pocket',None) or [])
    if requested:
        if not requested <= {target['pocket'] for target in targets}:
            raise ValueError('Requested pocket does not belong to the selected protein')
        targets=[target for target in targets if target['pocket'] in requested]
    if not targets:
        raise ValueError('No curated pockets for the selected protein')
    if getattr(args,'reviewed_repe',False):
        if not receptor_md or protein!='RepE':
            raise ValueError('--reviewed-repe requires --protein RepE --receptor-md')
        from repe_screen_review import apply_repair
        apply_repair(targets,config,REPO)
    if receptor_md and getattr(args,'md_vram',32) not in (16,24,32):
        raise ValueError('MD GPU VRAM must be 16, 24 or 32 GB')
    if receptor_md:
        from amber_cascade_o2 import review_inputs
        reviews = review_inputs(targets, config, REPO)
    if args.gnina_workers * args.cpus * len(targets) * conformers > 32:
        raise ValueError('This plan exceeds 32 GPU-job CPU cores; reduce gnina-workers or cpus')
    source = Path(args.source).expanduser().resolve()
    if not source.is_file():
        raise ValueError(f'Library not found: {source}')
    for target in targets:
        selected = deepcopy(config)
        selected.update(active_protein=target['protein'], active_pocket=target['pocket'], active_receptor_state=target['state'])
        screen = resolve_screen(selected, REPO)
        pocket = screen['pocket']
        actual = Path(screen['receptor_pdb'])
        actual = actual if actual.is_absolute() else REPO / actual
        if digest(actual) != digest(REPO / target['receptor']):
            raise ValueError(f"Receptor differs from curated manifest: {target['name']}")
        for field, key in [('center', 'center'), ('box_size', 'size')]:
            if any(abs(float(pocket[field][axis]) - float(target[key][i])) > 1e-6 for i, axis in enumerate('xyz')):
                raise ValueError(f"Pocket coordinates differ from manifest: {target['name']}")
    root.mkdir(parents=True)
    frozen = root / 'code'
    frozen.mkdir()
    for name in ['scripts', 'amber']:
        shutil.copytree(REPO / name, frozen / name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ['Snakefile', 'launch_screen.py']:
        shutil.copy2(REPO / name, frozen / name)
    (root / 'inputs').mkdir()
    shutil.copy2(source, root / 'inputs/source.csv')
    for target in targets:
        from repe_screen_review import freeze_review
        freeze_review(target,root,REPO)
        receptor = REPO / target['receptor']
        target['receptor'] = f"inputs/{target['name']}.pdb"
        shutil.copy2(receptor, root / target['receptor'])
        target['receptor_sha256'] = digest(root / target['receptor'])
    # No inherited MD/Boltz state, chemical property filtering, or active test pocket.
    config['filters']['enabled'] = False
    config['docking_cascade'] = {'enabled': True, 'top_percent': args.top_percent}
    config['stop_after'] = 'gnina'
    config.setdefault('amber_rescore', {})['enabled'] = False
    (frozen / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    (root / 'logs').mkdir()
    plan = {
        'schema': 1, 'terminal_stage': 'gnina', 'MD': receptor_md, 'Boltz': False,
        'conformers_per_pocket': conformers,
        'source_sha256': digest(root / 'inputs/source.csv'), 'targets': targets,
        'top_percent': args.top_percent, 'batch_size': args.batch_size, 'gnina_group': args.gnina_group,
        'cpus': args.cpus, 'vina_workers_per_pocket': args.vina_workers,
        'gnina_workers_per_pocket': args.gnina_workers, 'prepare_workers': args.prepare_workers,
        'maximum_vina_cores': len(targets) * conformers * args.vina_workers * args.cpus,
        'maximum_gpus': len(targets) * conformers * args.gnina_workers,
        'maximum_gpu_job_cpu_cores': len(targets) * conformers * args.gnina_workers * args.cpus,
        'environment': args.environment, 'seed': args.seed,
        'memory_policy': config.get('screen_resources', {}),
        'memory_mb': {stage: memory_mb(args.batch_size if stage != 'gnina' else args.batch_size * args.gnina_group, stage, config)
                      for stage in ['prepare', 'vina', 'gnina']},
        'notes': ['Limits are per pocket, not a guarantee of allocation or completion time.',
                  'Library canonicalization and exact-duplicate merging preserve source mapping.',
                  'GNINA independently docks selected molecules; Vina poses are retained, not passed as constraints.',
                  'Scores, poses, preparation inputs and logs are retained in compressed batch archives.',
                  'Scratch retention policy applies: copy final results to durable storage.'],
    }
    if receptor_md:
        settings = yaml.safe_load((frozen / 'amber/config.yaml').read_text())
        settings.update(conformers_per_pocket=conformers, md_engine='pmemd.cuda', complexes_csv=None)
        plan['md_gpu_vram_gb']=getattr(args,'md_vram',32)
        if any(t['protein']=='RepE' for t in targets):
            plan['repe_representative_qc']={'maximum_resolved_backbone_rmsd_A':3.0}
        plan['receptor_md_settings'] = settings
        plan['receptor_reviews'] = reviews
        plan['vina_workers_per_conformer'] = args.vina_workers
        plan['gnina_workers_per_conformer'] = args.gnina_workers
        plan['notes'][0] = 'Worker limits are per conformer; printed totals include every selected pocket/conformer.'
    # A manifest, not arbitrary hidden configuration or credentials, is copied.
    plan['code_sha256'] = {str(p.relative_to(root)): digest(p) for p in frozen.rglob('*') if p.is_file()}
    write_json(root / 'plan.json', plan)
    print(json.dumps({key: plan[key] for key in ['terminal_stage', 'MD', 'conformers_per_pocket', 'top_percent', 'maximum_vina_cores', 'maximum_gpus', 'memory_mb']}, indent=2))
    print('Targets: ' + ', '.join(target['name'] for target in targets))
    print(f'Full plan: {root / "plan.json"}')
    print(f'Plan only; no jobs submitted. Run: python scripts/screen_o2.py submit --run-dir {shlex.quote(str(root))}')
    return plan


def load(root):
    root = Path(root).expanduser().resolve()
    return root, json.loads((root / 'plan.json').read_text()), yaml.safe_load((root / 'code/config.yaml').read_text())


def sbatch(root, plan, stage, *, target=None, dependency=None, tasks=None, workers=None, count=1):
    label = stage + ('_' + target if target else '')
    gpu = stage in ('gnina', 'preflight', 'ensemble')
    resource = 'gnina' if stage == 'preflight' else stage if stage in ('prepare', 'vina', 'gnina') else 'controller' if stage == 'bootstrap' else 'aggregate'
    config = {'screen_resources': plan['memory_policy']}
    mem = max(8192, memory_mb(count, resource, config)) if stage == 'bootstrap' else memory_mb(count, resource, config)
    if stage == 'ensemble':
        mem = 32768
    args = ['sbatch', '--parsable', '--job-name=' + label, '--partition=' + ('gpu' if gpu else 'short'),
            '--cpus-per-task=' + str(plan['cpus'] if stage in ('vina', 'gnina', 'prepare', 'preflight', 'ensemble') else 1),
            '--mem=' + str(mem) + 'M', '--time=' + ('1-00:00:00' if stage == 'ensemble' else '12:00:00' if stage in ('vina', 'gnina', 'prepare') else '02:00:00'),
            '--output=' + str(root / 'logs' / (label + '_%A_%a.log'))]
    if gpu:
        args.append('--gres=gpu:1,vram:' + (str(plan.get('md_gpu_vram_gb',32))+'G' if stage == 'ensemble' else '16G'))
    if tasks:
        args.append(f'--array=0-{tasks - 1}%{workers}')
    if dependency:
        args.append('--dependency=afterok:' + str(dependency))
    args += [str(root / 'code/scripts/screen_o2.sbatch'), str(root), stage, target or '-']
    result = subprocess.run(args, check=True, text=True, capture_output=True)
    job = result.stdout.strip().split(';')[0]
    if not job.isdigit():
        raise ValueError(f'Unexpected sbatch response: {result.stdout}')
    # Each unique phase gets its own receipt so concurrent target jobs cannot overwrite each other.
    write_json(root / 'jobs' / f'{label}.json', {'job_id': job, 'stage': stage, 'target': target, 'command': args})
    print(f'{label}: {job}', flush=True)
    return job


def submit(root):
    root, plan, _ = load(root)
    receipt = root / 'submission_started.json'
    # Exclusive create also prevents two terminals from submitting the same run twice.
    with receipt.open('x') as handle:
        json.dump({'status': 'submission_started'}, handle)
    for relative, expected in plan['code_sha256'].items():
        if digest(root / relative) != expected:
            raise ValueError(f'Frozen code changed: {relative}; create a fresh plan')
    if digest(root / 'inputs/source.csv') != plan['source_sha256']:
        raise ValueError('Frozen library changed')
    sbatch(root, plan, 'bootstrap')


def archive(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.partial')
    with tarfile.open(temporary, 'w:gz') as handle:
        for item in sorted(source.iterdir()):
            handle.add(item, arcname=item.name)
    temporary.replace(target)


def unpack(source, target):
    target.mkdir(parents=True, exist_ok=True)
    # filter=data blocks traversal and special-file extraction, including on Python 3.14.
    with tarfile.open(source) as handle:
        handle.extractall(target, filter='data')


def prepare_library(root, plan, config):
    for program in ['mk_prepare_ligand.py', 'mk_prepare_receptor.py', 'vina', 'gnina']:
        if not shutil.which(program):
            raise ValueError(f'Missing executable in {plan["environment"]}: {program}')
    import importlib.metadata as metadata
    import matplotlib  # Fail before large arrays if plot dependencies are missing.
    write_json(root / 'software.json', {'python': sys.version, 'packages': {name: metadata.version(name) for name in ['meeko', 'rdkit']},
                                      'executables': {name: shutil.which(name) for name in ['vina', 'gnina']}})
    from prepare_screen_library import prepare
    prepare(root / 'inputs/source.csv', root / 'library')
    compounds = load_compounds_csv(root / 'library/compounds.csv')
    if not compounds:
        raise ValueError('No valid molecules in this library')
    rows = [{'id': key, 'smiles': value} for key, value in compounds.items()]
    batch = plan['batch_size']
    chunks = math.ceil(len(rows) / batch)
    for index in range(chunks):
        write_csv(root / 'chunks' / f'{index:05d}.csv', rows[index * batch:(index + 1) * batch], ['id', 'smiles'])
    runtime = {'count': len(rows), 'chunks': chunks, 'gnina_groups': math.ceil(chunks / plan['gnina_group']),
               'library_sha256': digest(root / 'library/compounds.csv'), 'validated': True}
    write_json(root / 'runtime.json', runtime)
    return runtime


def bootstrap(root, plan, config):
    if plan.get('MD'):
        from amber_cascade_o2 import bootstrap as amber_bootstrap
        return amber_bootstrap(root, plan, config)
    runtime = prepare_library(root, plan, config)
    batch = plan['batch_size']
    for target in plan['targets']:
        if digest(root / target['receptor']) != target['receptor_sha256']:
            raise ValueError(f"Frozen receptor changed: {target['name']}")
        destination = root / 'results' / target['name']
        destination.mkdir(parents=True)
        command(sys.executable, root / 'code/scripts/prepare_receptor.py', root / target['receptor'], destination / 'receptor')
    prep = sbatch(root, plan, 'prepare', tasks=runtime['chunks'], workers=plan['prepare_workers'], count=batch)
    checked = sbatch(root, plan, 'preflight', dependency=prep, count=1)
    for target in plan['targets']:
        vina = sbatch(root, plan, 'vina', target=target['name'], dependency=checked,
                      tasks=runtime['chunks'], workers=plan['vina_workers_per_pocket'], count=batch)
        selected = sbatch(root, plan, 'select', target=target['name'], dependency=vina, count=runtime['count'])
        gnina = sbatch(root, plan, 'gnina', target=target['name'], dependency=selected,
                       tasks=runtime['gnina_groups'], workers=plan['gnina_workers_per_pocket'], count=batch * plan['gnina_group'])
        sbatch(root, plan, 'finish', target=target['name'], dependency=gnina, count=runtime['count'])
    write_json(root / 'submission_complete.json', runtime)


def engine_preflight(root, plan, config, targets=None):
    """Exercise both real engines at every pocket before releasing the large arrays."""
    from rdkit import Chem
    (root / 'preflight_completed.json').unlink(missing_ok=True)
    runtime = json.loads((root / 'runtime.json').read_text())
    with tempfile.TemporaryDirectory(prefix='screen_preflight_') as directory:
        work = Path(directory)
        chosen = None
        for chunk in range(runtime['chunks']):
            cache = work / 'cache'
            unpack(root / 'prepared' / f'{chunk:05d}.tar.gz', cache)
            for row in read_csv(root / 'chunks' / f'{chunk:05d}.csv'):
                mol = Chem.MolFromSmiles(row['smiles'])
                cid = row['id']
                if mol is not None and mol.GetNumHeavyAtoms() <= 40 and all(
                    (cache / name).stat().st_size for name in [f'{cid}.pdbqt', f'{cid}.gnina.pdbqt']):
                    chosen = row
                    break
            if chosen:
                break
            shutil.rmtree(cache)
        if not chosen:
            raise ValueError('No prepared small ligand available for real-engine preflight')
        cid = chosen['id']
        for target in (targets if targets is not None else plan['targets']):
            output = root / 'preflight' / target['name']
            output.mkdir(parents=True, exist_ok=True)
            for engine in ['vina', 'gnina']:
                ligand = cache / (f'{cid}.pdbqt' if engine == 'vina' else f'{cid}.gnina.pdbqt')
                args = [sys.executable, root / 'code/scripts' / ('dock.py' if engine == 'vina' else 'dock_gnina.py'),
                        shutil.which(engine), root / 'results' / target['name'] / 'receptor.pdbqt', ligand,
                        *target['center'], *target['size']]
                if engine == 'vina':
                    args += [config['vina_exhaustiveness'], config['vina_num_modes']]
                args += [output / f'{engine}.pdbqt', output / f'{engine}.log', output / f'{engine}.json',
                         cid, '--cpu', plan['cpus'], '--seed', plan['seed']]
                command(*args)
                if not successful([json.loads((output / f'{engine}.json').read_text())]):
                    raise ValueError(f"Real {engine} preflight failed for {target['name']}; inspect {output}")
        write_json(root / 'preflight_completed.json', {'compound': chosen, 'targets': len(targets if targets is not None else plan['targets']),
                                                     'engines': ['vina', 'gnina'], 'status': 'passed'})


def prepare_batch(root, plan, config, index):
    output = root / 'prepared' / f'{index:05d}.tar.gz'
    if output.exists():
        return
    with tempfile.TemporaryDirectory(prefix='screen_prepare_') as directory:
        work = Path(directory)
        for row in read_csv(root / 'chunks' / f'{index:05d}.csv'):
            cid = row['id']
            f = config['filters']
            command(sys.executable, root / 'code/scripts/prepare_ligand.py', row['smiles'], cid,
                    work / f'{cid}.mol', work / f'{cid}.pdbqt', work / f'{cid}_status.json',
                    f['enabled'], f['max_mw'], f['max_logp'], f['max_hbd'], f['max_hba'], log=work / f'{cid}.prepare.log')
            # Use distinct names: GNINA status files never overwrite the original Vina status.
            command(sys.executable, root / 'code/scripts/prepare_gnina_ligand.py', work / f'{cid}.mol',
                    work / f'{cid}.pdbqt', work / f'{cid}.gnina.pdbqt', work / f'{cid}.gnina_status.json',
                    log=work / f'{cid}.gnina_prepare.log')
        archive(work, output)


def dock_batch(root, plan, config, target, engine, index):
    runtime = json.loads((root / 'runtime.json').read_text())
    destination = root / 'results' / target['name'] / engine
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / f'{index:05d}.csv'
    packed = destination / f'{index:05d}.tar.gz'
    if output.exists() and packed.exists():
        return
    indices = [index] if engine == 'vina' else range(index * plan['gnina_group'], min((index + 1) * plan['gnina_group'], runtime['chunks']))
    selected = set(load_compounds_csv(Path(target.get('selection_csv', root / 'results' / target['name'] / 'gnina_input_hits.csv')))) if engine == 'gnina' else None
    rows = []
    with tempfile.TemporaryDirectory(prefix=f'screen_{engine}_') as directory:
        work = Path(directory)
        poses = work / 'outputs'
        poses.mkdir()
        for chunk in indices:
            compounds = read_csv(root / 'chunks' / f'{chunk:05d}.csv')
            compounds = [row for row in compounds if selected is None or row['id'] in selected]
            if not compounds:
                continue
            cache = work / 'cache'
            unpack(root / 'prepared' / f'{chunk:05d}.tar.gz', cache)
            for row in compounds:
                cid = row['id']
                ligand = cache / (f'{cid}.pdbqt' if engine == 'vina' else f'{cid}.gnina.pdbqt')
                result = poses / f'{cid}_result.json'
                if not ligand.stat().st_size:
                    data = {'id': cid, 'status': 'ligand_preparation_failed', 'affinity': None}
                    write_json(result, data)
                else:
                    coordinates = [str(value) for value in target['center'] + target['size']]
                    script = 'dock.py' if engine == 'vina' else 'dock_gnina.py'
                    args = [sys.executable, root / 'code/scripts' / script, shutil.which(engine),
                            root / 'results' / target['name'] / 'receptor.pdbqt', ligand, *coordinates]
                    if engine == 'vina':
                        args += [config['vina_exhaustiveness'], config['vina_num_modes']]
                    args += [poses / f'{cid}_docked.pdbqt', poses / f'{cid}_log.txt', result, cid, '--cpu', plan['cpus'], '--seed', plan['seed']]
                    command(*args)
                    data = json.loads(result.read_text())
                    if data.get('status') == 'docked' and not successful([data]):
                        data['status'] = 'score_parse_failed'
                        write_json(result, data)
                rows.append(data)
                print(f"{engine} {target['name']} {len(rows)}: {cid} {data['status']}", flush=True)
            shutil.rmtree(cache)
        # Scores go last: an interrupted archive write is never treated as completed work.
        archive(poses, packed)
        write_csv(output, rows)
        write_json(destination / f'{index:05d}.summary.json', {'attempted': len(rows), 'successful': len(successful(rows))})


def combine_batches(root, target, engine, expected_ids):
    runtime = json.loads((root / 'runtime.json').read_text())
    count = runtime['chunks'] if engine == 'vina' else runtime['gnina_groups']
    location = root / 'results' / target['name']
    rows = []
    for index in range(count):
        if not (location / engine / f'{index:05d}.tar.gz').is_file():
            raise ValueError(f'Missing archived poses for {engine} batch {index}')
        rows.extend(read_csv(location / engine / f'{index:05d}.csv'))
    ids = [row['id'] for row in rows]
    if len(set(ids)) != len(ids) or set(ids) != set(expected_ids):
        raise ValueError(f'{engine}: missing, duplicate or unexpected compound results')
    write_csv(location / f'{engine}_final_results.csv', rows)


def worker(root, stage, target_name=None, index=None):
    root, plan, config = load(root)
    if plan.get('MD'):
        from amber_cascade_o2 import worker as amber_worker
        return amber_worker(root, plan, config, stage, target_name, index)
    target = next((item for item in plan['targets'] if item['name'] == target_name), None)
    if stage == 'bootstrap':
        bootstrap(root, plan, config)
    elif stage == 'preflight':
        engine_preflight(root, plan, config)
    elif stage == 'prepare':
        prepare_batch(root, plan, config, index)
    elif stage in ('vina', 'gnina'):
        if target is None:
            raise ValueError('Unknown target')
        dock_batch(root, plan, config, target, stage, index)
    elif stage == 'select':
        location = root / 'results' / target['name']
        library = root / 'library/compounds.csv'
        combine_batches(root, target, 'vina', load_compounds_csv(library))
        select_vina_fraction(location / 'vina_final_results.csv', library, location / 'gnina_input_hits.csv', plan['top_percent'])
        from make_histogram import make_histogram
        make_histogram(location / 'vina_final_results.csv', location / 'vina_histogram.png', f"{target_name}: Vina")
    elif stage == 'finish':
        location = root / 'results' / target['name']
        combine_batches(root, target, 'gnina', load_compounds_csv(location / 'gnina_input_hits.csv'))
        from make_histogram import make_histogram
        make_histogram(location / 'gnina_final_results.csv', location / 'gnina_histogram.png',
                       f"{target_name}: GNINA (selected {plan['top_percent']:g}% of successful Vina dockings)")
        docking_summary(location / 'vina_final_results.csv', location / 'gnina_final_results.csv', location / 'docking_summary.json', target_name)
    else:
        raise ValueError(f'Unknown worker phase: {stage}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='action', required=True)
    p = subs.add_parser('plan')
    p.add_argument('--protein', choices=['RepA', 'RepE', 'all'], default='all')
    p.add_argument('--receptor-md', action='store_true')
    p.add_argument('--pocket',action='append',help='Curated pocket name; repeat to select several')
    p.add_argument('--reviewed-repe',action='store_true',help='Use inspected repaired RepE receptors; requires receptor MD')
    p.add_argument('--md-vram',type=int,choices=[16,24,32],default=32,help='GPU VRAM for receptor MD only, in GB')
    p.add_argument('--conformers', type=int, default=3)
    p.add_argument('--source', default=str(REPO / 'data/iccb_compounds.csv'))
    p.add_argument('--run-dir', required=True)
    p.add_argument('--top-percent', type=float, default=10)
    p.add_argument('--batch-size', type=int, default=500)
    p.add_argument('--gnina-group', type=int, default=10)
    p.add_argument('--prepare-workers', type=int, default=16)
    p.add_argument('--vina-workers', type=int, default=24)
    p.add_argument('--gnina-workers', type=int, default=1)
    p.add_argument('--cpus', type=int, default=4)
    p.add_argument('--seed', type=int, default=20261023)
    p.add_argument('--environment', default='ambertools')
    for name in ['submit', 'worker']:
        p = subs.add_parser(name)
        p.add_argument('--run-dir', required=True)
        if name == 'worker':
            p.add_argument('--stage', required=True)
            p.add_argument('--target')
            p.add_argument('--index', type=int)
    args = parser.parse_args()
    if args.action == 'plan':
        make_plan(args)
    elif args.action == 'submit':
        submit(args.run_dir)
    else:
        worker(args.run_dir, args.stage, args.target, args.index)


if __name__ == '__main__':
    main()
