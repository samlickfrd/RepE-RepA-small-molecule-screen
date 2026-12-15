import ast
import copy
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from functools import partial
from typing import Optional
from unittest.mock import patch
import recover
from raw_outputs import read,sha,verify_pre_affinity,snapshot,stage_affinity

HERE=Path(__file__).resolve().parent
FIXTURE=HERE/'fixtures/raw'


class RecoveryTests(unittest.TestCase):
    def prepare_raw(self,path):
        shutil.copytree(FIXTURE,path)
        prediction=path/'predictions/my_test'
        for i in [1,2]:
            # Duplicated model-0 files exercise copy/staging logic only; these
            # are not presented as three independent scientific predictions.
            shutil.copyfile(prediction/'my_test_model_0.pdb',prediction/f'my_test_model_{i}.pdb')
            shutil.copyfile(prediction/'confidence_my_test_model_0.json',prediction/f'confidence_my_test_model_{i}.json')
        return path

    def test_installed_affinity_filter_reproduces_mixed_batch_bug(self):
        code=Path(importlib.metadata.distribution('boltz').locate_file('boltz/main.py'))
        function=next(n for n in ast.parse(code.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='filter_inputs_affinity')
        class Manifest:
            def __init__(self,records):self.records=records
        namespace={'Manifest':Manifest,'Path':Path,'click':SimpleNamespace(echo=lambda *a:None)}
        exec(compile(ast.Module(body=[function],type_ignores=[]),str(code),'exec'),namespace)
        structure_only=SimpleNamespace(id='structure_only',affinity=None)
        affinity_case=SimpleNamespace(id='affinity_case',affinity={'chain_id':1})
        with tempfile.TemporaryDirectory() as temp:
            actual=namespace['filter_inputs_affinity'](Manifest([structure_only,affinity_case]),Path(temp))
            self.assertEqual([r.id for r in actual.records],['structure_only','affinity_case'])

    def test_real_affinity_intermediate_matches_saved_model_zero(self):
        prediction=FIXTURE/'predictions/my_test'
        proof=verify_pre_affinity(prediction/'pre_affinity_my_test.npz',prediction/'my_test_model_0.pdb')
        self.assertEqual(proof['atoms'],2080)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'changed.pdb'
            lines=(prediction/'my_test_model_0.pdb').read_text().splitlines()
            i=next(i for i,line in enumerate(lines) if line.startswith('ATOM'))
            line=lines[i];lines[i]=line[:30]+f'{float(line[30:38])+1:8.3f}'+line[38:]
            path.write_text('\n'.join(lines)+'\n')
            with self.assertRaises(ValueError):verify_pre_affinity(prediction/'pre_affinity_my_test.npz',path)

    def test_single_record_staging_preserves_every_complex_and_input_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);original=self.prepare_raw(root/'original')
            hashes=snapshot(original,'my_test')
            case={'record':{'task_id':'my_test'},'raw_output':str(original),'raw_sha256':hashes}
            output=stage_affinity(case,root/'retry')
            self.assertEqual([p.stem for p in (output/'processed/records').glob('*.json')],['my_test'])
            self.assertEqual(len(read(output/'processed/manifest.json')['records']),1)
            self.assertTrue(read(output/'processed/manifest.json')['records'][0]['affinity'])
            for name,digest in hashes.items():
                self.assertEqual(sha(output/name),digest)
                self.assertEqual(sha(original/name),digest)

    def test_installed_resume_path_skips_structure_and_requests_one_affinity(self):
        from boltz.data.types import Record,Manifest
        code=Path(importlib.metadata.distribution('boltz').locate_file('boltz/main.py'))
        names={'process_inputs','filter_inputs_structure','filter_inputs_affinity'}
        functions=[n for n in ast.parse(code.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
        def no_preprocessing(*a,**kw):raise AssertionError('Existing molecular inputs must not be regenerated')
        namespace={'Manifest':Manifest,'Record':Record,'Path':Path,'Optional':Optional,
                   'rank_zero_only':lambda fn:fn,'click':SimpleNamespace(echo=lambda *a:None),
                   'load_canonicals':lambda *a:{},'partial':partial,
                   'process_input':no_preprocessing,'tqdm':lambda data:data}
        exec(compile(ast.Module(body=functions,type_ignores=[]),str(code),'exec'),namespace)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);original=self.prepare_raw(root/'original')
            hashes=snapshot(original,'my_test')
            case={'record':{'task_id':'my_test'},'raw_output':str(original),'raw_sha256':hashes}
            output=stage_affinity(case,root/'retry')
            inputs=root/'retry/inputs';inputs.mkdir();input_path=inputs/'my_test.yaml';input_path.write_text('version: 1\n')
            namespace['process_inputs'](data=[input_path],out_dir=output,ccd_path=root/'unused.pkl',
                 mol_dir=root/'unused',msa_server_url='',msa_pairing_strategy='greedy',boltz2=True)
            manifest=Manifest.load(output/'processed/manifest.json')
            structures=namespace['filter_inputs_structure'](manifest,output)
            affinities=namespace['filter_inputs_affinity'](manifest,output)
            self.assertEqual(structures.records,[])
            self.assertEqual([r.id for r in affinities.records],['my_test'])
            self.assertTrue(affinities.records[0].affinity)
            for name,digest in hashes.items():self.assertEqual(sha(output/name),digest)

    def test_changed_raw_complex_is_not_reused(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);original=self.prepare_raw(root/'original')
            hashes=snapshot(original,'my_test')
            (original/'predictions/my_test/my_test_model_0.pdb').write_text('changed')
            with self.assertRaises(ValueError):
                stage_affinity({'record':{'task_id':'my_test'},'raw_output':str(original),'raw_sha256':hashes},root/'retry')

    def test_failed_recovery_canary_prevents_tail_submission(self):
        fake=SimpleNamespace(RUN=Path('/not-used'),completed=lambda *a:None)
        plan={'cases':[{'record':{'task_id':'x'},'mode':'affinity_only'}],'canary_index':0}
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(recover,'RUN',Path(temp)),patch.object(recover,'load_plan',return_value=(fake,plan)),patch.object(recover,'submit') as submit:
                with self.assertRaises(ValueError):recover.gate()
                submit.assert_not_called()

    def test_committed_case_skips_gpu_entirely(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            fake=SimpleNamespace(RUN=root,completed=lambda *a:{'status':'complete'},gpu_health=lambda:(_ for _ in []).throw(AssertionError('GPU must not run')))
            plan={'cases':[{'record':{'task_id':'x'},'mode':'single_input_cofold'}]}
            with patch.object(recover,'load_plan',return_value=(fake,plan)),patch.object(recover,'assert_quiescent'):
                recover.work(0)

    def test_copied_batch_script_uses_absolute_installed_path(self):
        import os
        with tempfile.TemporaryDirectory() as temp:
            home=Path(temp);init=home/'miniforge3-security-26.9.4-1/etc/profile.d/conda.sh'
            init.parent.mkdir(parents=True);init.write_text('conda() { return 0; }\n')
            binary=home/'bin/python';binary.parent.mkdir();binary.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n');binary.chmod(0o755)
            copied=home/'var/spool/job1/script';copied.parent.mkdir(parents=True);copied.write_text((HERE/'worker.sh').read_text())
            reply=subprocess.run(['bash',str(copied),'audit'],text=True,capture_output=True,env={**os.environ,'HOME':str(home),'PATH':str(binary.parent)+':'+os.environ['PATH']})
            self.assertEqual(reply.returncode,0,reply.stderr)
            self.assertEqual(reply.stdout.splitlines(),[str(home/'boltz_affinity_tail_tool/recover.py'),'audit'])


if __name__=='__main__':unittest.main()
