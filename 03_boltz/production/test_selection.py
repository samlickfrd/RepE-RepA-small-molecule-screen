import unittest
from selection import select_molecules


class SelectionTests(unittest.TestCase):
    def data(self):
        return [{'id': f'iccb_{i:07d}', 'gnina_best_affinity': i,
                 'best_cnn_affinity': -i, 'smiles': 'CC'} for i in range(1200)]

    def test_full_overlap_backfill_keeps_both_primary_lists(self):
        records, counts = select_molecules(self.data(), 'exact1000')
        self.assertEqual(len(records), 1000)
        self.assertEqual(counts['primary_overlap'], 500)
        self.assertEqual(counts['backfill_count'], 500)
        self.assertEqual(sum(bool(r['backfill_branch'] == 'energy') for r in records), 250)
        self.assertEqual(sum(bool(r['backfill_branch'] == 'cnn_affinity') for r in records), 250)
        self.assertTrue(all(r['primary_energy_top500'] and r['primary_cnn_top500'] for r in records[:500]))

    def test_union_does_not_fill(self):
        records, counts = select_molecules(self.data(), 'union')
        self.assertEqual(len(records), 500)
        self.assertEqual(counts['backfill_count'], 0)

    def test_disjoint_lists_preserve_both_scoring_routes(self):
        data = self.data()
        for r in data:
            r['best_cnn_affinity'] = r['gnina_best_affinity']
        records, counts = select_molecules(reversed(data), 'exact1000')
        self.assertEqual(counts['primary_overlap'], 0)
        self.assertEqual(counts['backfill_count'], 0)
        ids = {r['id'] for r in records}
        self.assertIn('iccb_0000000', ids)
        self.assertIn('iccb_0001199', ids)
        self.assertNotIn('iccb_0000600', ids)

    def test_ties_are_independent_of_input_order(self):
        data = self.data()
        for r in data:
            r['gnina_best_affinity'] = -5
            r['best_cnn_affinity'] = 6
        self.assertEqual(select_molecules(data, 'exact1000'),
                         select_molecules(reversed(data), 'exact1000'))

    def test_bad_inputs_fail_before_selection(self):
        data = self.data()
        for invalid in [data[:999], data + [data[0]],
                        [{**data[0], 'best_cnn_affinity': float('nan')}] + data[1:]]:
            with self.assertRaises(ValueError):
                select_molecules(invalid, 'exact1000')


if __name__ == '__main__':
    unittest.main()
