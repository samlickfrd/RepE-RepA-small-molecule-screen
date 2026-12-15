import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import cohorts


class CohortTests(unittest.TestCase):
    def test_exact_input_identity_includes_stereo_copies_and_sequence(self):
        original = cohorts.task_identity('RepA', 1, 'ACDE', 'C[C@H](O)Cl')
        for values in [('RepA', 2, 'ACDE', 'C[C@H](O)Cl'),
                       ('RepA', 1, 'ACDF', 'C[C@H](O)Cl'),
                       ('RepA', 1, 'ACDE', 'C[C@@H](O)Cl')]:
            self.assertNotEqual(original, cohorts.task_identity(*values))

    def test_full_six_pocket_selection_reuses_identical_inputs_and_detects_tampering(self):
        population = [{'id': f'iccb_{i:07d}', 'smiles': 'CCO',
                       'gnina_best_affinity': -i, 'best_cnn_affinity': i,
                       'energy_best_conformer': 'c00', 'cnn_best_conformer': 'c02'}
                      for i in range(1100)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            library = root/'repa_md3_20261023/library/compounds.csv'
            library.parent.mkdir(parents=True)
            with library.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=['id', 'smiles'])
                writer.writeheader()
                writer.writerows({'id': r['id'], 'smiles': r['smiles']} for r in population)
            source = ({'policies': {}}, {'RepA': 'ACDE', 'RepE': 'FGHI'},
                      {parent: {'tables_sha256': {}, 'completion': {}} for parent in cohorts.ROOTS})
            with patch.object(cohorts, 'verified_sources', return_value=source), \
                 patch.object(cohorts, 'population', return_value=(population, {})):
                manifest = cohorts.prepare(base=root, home=root, out=root/'new_run')
                self.assertEqual(manifest['pocket_molecule_entries'], 6000)
                self.assertEqual(manifest['unique_cofold_inputs'], 4)
                for parent in cohorts.ROOTS:
                    with (root/'new_run/cohorts'/parent/'molecules.csv').open() as f:
                        self.assertEqual(len(list(csv.DictReader(f))), 1000)
                self.assertEqual(cohorts.prepare(base=root, home=root, out=root/'new_run'), manifest)
                tasks = root/'new_run/cofold_tasks.json'
                tasks.write_text('[]')
                with self.assertRaises(ValueError):
                    cohorts.prepare(base=root, home=root, out=root/'new_run')


if __name__ == '__main__':
    unittest.main()
