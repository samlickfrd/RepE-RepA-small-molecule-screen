import copy
import json
from pathlib import Path
import tempfile
import unittest
import os
import subprocess
from unittest.mock import patch
import boltz_stage as stage
from boltz_inputs import chemistry, installed_standardizer, msa_ok, yaml_input
from boltz_outputs import check_pdb, collect, completed

HERE = Path(__file__).resolve().parent


class InputTests(unittest.TestCase):
    def test_standardizer_cannot_change_stereo_or_protonation_for_cofold(self):
        for source, different in [('C[C@H](F)Cl', 'C[C@@H](F)Cl'), ('C[NH3+]', 'CN')]:
            result = chemistry(source, lambda _: different)
            self.assertFalse(result['affinity_requested'])
            self.assertEqual(result['effective_SMILES'], source)

    def test_equivalent_resonance_can_keep_affinity(self):
        result = chemistry('CS(C)=O', lambda _: 'C[S+](C)[O-]')
        self.assertTrue(result['affinity_requested'])
        self.assertEqual(result['affinity_handling'], 'resonance_representation_normalized')

    def test_exact_msa_sequence(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'msa.csv'
            path.write_text('key,sequence\n-1,ACDE\n-1,A-DE\n')
            self.assertTrue(msa_ok(path, 'ACDE'))
            self.assertFalse(msa_ok(path, 'ACDF'))

    def test_yaml_homodimer_and_structure_only(self):
        record = {'copies': 2, 'sequence': 'ACDE', 'smiles': 'CC',
                  'chemistry': {'affinity_requested': False}}
        data = yaml_input(record, '/safe/msa.csv')
        self.assertEqual(data['sequences'][0]['protein']['id'], ['A','B'])
        self.assertEqual(data['sequences'][1]['ligand']['id'], 'C')
        self.assertNotIn('properties', data)


class OutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.standardizer, _ = installed_standardizer()

    def record(self, tag):
        value = json.loads((HERE/'fixtures'/tag/'record.json').read_text())
        value['chemistry'] = chemistry(value['smiles'], type(self).standardizer)
        return value

    def test_real_saved_monomer_and_dimer_samples(self):
        for tag in ['monomer','dimer']:
            record = self.record(tag)
            structures = [HERE/'fixtures'/tag/f'sample_{i}.pdb' for i in range(3)]
            with tempfile.TemporaryDirectory() as temp:
                folder = Path(temp)
                result = collect(record, structures, record['confidences'], record['affinity'], folder, {'test': True})
                self.assertTrue(result['AMBER_pose_ready'])
                self.assertEqual(result['selected_sample_for_AMBER'], 0)
                self.assertTrue(all(m['QC']['source_specified_stereochemistry_retained'] for m in result['models']))
                self.assertEqual(completed(folder, record), result)
                (folder/'complexes.tar.gz').write_bytes(b'changed')
                with self.assertRaises(ValueError):
                    completed(folder, record)

    def test_wrong_sequence_or_atom_map_blocks_pose(self):
        record = self.record('monomer')
        path = HERE/'fixtures/monomer/sample_0.pdb'
        with self.assertRaises(ValueError):
            check_pdb(path, {**record, 'sequence': record['sequence'][:-1]})
        wrong = copy.deepcopy(record)
        wrong['chemistry']['heavy_atom_names'][0]['name'] = 'BAD'
        with self.assertRaises(ValueError):
            check_pdb(path, wrong)

    def test_reflected_source_stereocenter_fails_coordinate_check(self):
        from rdkit import Chem
        from rdkit.Chem import AllChem
        record = self.record('monomer')
        record['smiles'] = 'C[C@H](F)Cl'
        record['chemistry'] = chemistry(record['smiles'], lambda s: s)
        molecule = Chem.AddHs(Chem.MolFromSmiles(record['smiles']))
        self.assertEqual(AllChem.EmbedMolecule(molecule, randomSeed=7), 0)
        original = HERE/'fixtures/monomer/sample_0.pdb'
        protein = [line for line in original.read_text().splitlines() if line.startswith('ATOM')]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'pose.pdb'
            for reflected in [False, True]:
                lines = protein.copy()
                for serial, entry in enumerate(record['chemistry']['heavy_atom_names'], 1):
                    atom = molecule.GetAtomWithIdx(entry['source_atom_index'])
                    pos = molecule.GetConformer().GetAtomPosition(atom.GetIdx())
                    x = -pos.x if reflected else pos.x
                    lines.append(f"HETATM{serial:5d} {entry['name']:>4} LIG B   1    {x:8.3f}{pos.y:8.3f}{pos.z:8.3f}  1.00 80.00          {atom.GetSymbol():>2}")
                path.write_text('\n'.join(lines)+'\n')
                qc, _, _ = check_pdb(path, record)
                self.assertEqual(qc['source_specified_stereochemistry_retained'], not reflected)


class GateTests(unittest.TestCase):
    def test_copied_slurm_script_starts_absolute_installed_program(self):
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            init = home/'miniforge3-security-26.9.4-1/etc/profile.d/conda.sh'
            init.parent.mkdir(parents=True)
            init.write_text('conda() { return 0; }\n')
            binary = home/'bin/python'
            binary.parent.mkdir()
            binary.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n')
            binary.chmod(0o755)
            spool = home/'var/spool/job1/slurm_script'
            spool.parent.mkdir(parents=True)
            spool.write_text((HERE/'worker.sh').read_text())
            result = subprocess.run(['bash', str(spool), 'setup'], capture_output=True,
                                    text=True, env={**os.environ, 'HOME': str(home),
                                    'PATH': str(binary.parent)+':'+os.environ['PATH']})
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.splitlines(), [str(home/'screen_boltz_name_repair_tool/boltz_stage.py'), 'setup'])

    def test_missing_real_canary_blocks_bulk_without_submission(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(stage, 'RUN', Path(temp)), patch.object(stage, 'load_plan', return_value={'records':[{'task_id':'x'}]}), \
                 patch.object(stage, 'legacy_stopped'), patch.object(stage, 'choose_canaries', return_value=['x']), \
                 patch.object(stage, 'completed', return_value=None), patch.object(stage, 'submit') as submit:
                with self.assertRaises(ValueError):
                    stage.bulk_gate()
                submit.assert_not_called()

    def test_bulk_waves_use_afterany_barrier_and_local_array_indices(self):
        records = [{'task_id': str(i)} for i in range(4600)]
        calls = []
        def submit(*args, **kwargs):
            calls.append((args, kwargs))
            return str(100 + len(calls))
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(stage, 'RUN', Path(temp)), patch.object(stage, 'load_plan', return_value={'records': records}), \
                 patch.object(stage, 'legacy_stopped'), patch.object(stage, 'choose_canaries', return_value=[]), \
                 patch.object(stage, 'completed', return_value=None), patch.object(stage, 'submit', side_effect=submit):
                stage.bulk_gate()
        first, second, report = [c[0] for c in calls]
        self.assertEqual(first[0], 'bulk_00')
        self.assertEqual(first[2], list(range(900)))
        self.assertEqual(second[3], '101')
        self.assertEqual(second[2], list(range(20)))
        self.assertEqual(second[4][-1], '900')
        self.assertEqual(report, ('report','report'))
        self.assertEqual(calls[-1][1]['dependency'], '102')


if __name__ == '__main__':
    unittest.main()
