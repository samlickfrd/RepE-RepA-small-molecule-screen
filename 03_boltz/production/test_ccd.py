import json
from pathlib import Path
import pickle
import tempfile
import unittest
import subprocess
import sys
from rdkit import Chem
from boltz_inputs import chemistry, yaml_input
from ccd_inputs import names_for, create_component

SILICON = 'CC(C)C1CCC2(CO[Si](C)(C)C(C)(C)C)CCC3(C)C(CCC4C5(C)CC(O)C(=O)C(C)(C)C5CCC43C)C12'


class CCDTests(unittest.TestCase):
    def test_installed_unmodified_parser_accepts_native_RepE_CCD_input(self):
        # Run fresh to preserve the CLI's RDKit import order, and isolate the
        # local Torch-free molecule-loader harness from the rest of the tests.
        script = '''from rdkit.Chem import Descriptors
import json,sys,tempfile
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from boltz_inputs import chemistry,installed_standardizer
from ccd_inputs import cache_overlay
from parser_preflight import local_loader_only,check
folder=Path(sys.argv[1]);r=json.loads((folder/'fixtures/silicon_input.json').read_text())
r['task_id']='native_RepE_silicon';standardizer,_=installed_standardizer()
r['chemistry']=chemistry(r['smiles'],standardizer)
with tempfile.TemporaryDirectory() as temp:
 p=Path(temp);cache_overlay(Path.home()/'.boltz',p/'cache',[r]);local_loader_only()
 proofs=check([r],p/'cache',p/'parsed')
 assert proofs[0]['parsed_heavy_atoms']==40
 assert proofs[0]['protein_copies']==2
 assert proofs[0]['atom_names_match']
'''
        result=subprocess.run([sys.executable,'-c',script,str(Path(__file__).resolve().parent)],
                              text=True,capture_output=True,timeout=120)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)

    def record(self):
        return {'task_id':'silicon_case','identity_sha256':'test','protein':'RepE',
                'copies':2,'sequence':'ACDE','smiles':SILICON,
                'chemistry':chemistry(SILICON,lambda s:s)}

    def test_actual_SI104_failure_gets_unique_short_labels(self):
        mol = Chem.AddHs(Chem.MolFromSmiles(SILICON))
        original = [a.GetSymbol().upper()+str(rank+1)
                    for a,rank in zip(mol.GetAtoms(),Chem.CanonicalRankAtoms(mol))]
        self.assertIn('SI104',original)
        names, changed = names_for(mol)
        self.assertTrue(changed)
        self.assertIn('SI1',names)
        self.assertEqual(len(names),len(set(names)))
        self.assertTrue(all(len(n)<=4 for n in names))
        r=self.record()
        data=yaml_input(r)
        self.assertEqual(data['sequences'][1]['ligand']['ccd'],r['chemistry']['ccd_code'])
        self.assertNotIn('smiles',data['sequences'][1]['ligand'])

    def test_ordinary_input_labels_are_identical(self):
        mol=Chem.AddHs(Chem.MolFromSmiles('CC(Cl)c1ccccc1'))
        original=[a.GetSymbol().upper()+str(rank+1)
                  for a,rank in zip(mol.GetAtoms(),Chem.CanonicalRankAtoms(mol))]
        names,changed=names_for(mol)
        self.assertFalse(changed)
        self.assertEqual(names,original)

    def test_serialized_CCD_roundtrip_and_idempotence(self):
        r=self.record()
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            first=create_component(r,folder)
            self.assertTrue(first['source_specified_chemistry_unchanged'])
            self.assertEqual(create_component(r,folder),first)
            mol=pickle.loads((folder/(first['code']+'.pkl')).read_bytes())
            self.assertEqual(Chem.MolToSmiles(mol,isomericSmiles=True),Chem.MolToSmiles(Chem.MolFromSmiles(SILICON),isomericSmiles=True))
            self.assertIn('SI1',[a.GetProp('name') for a in mol.GetAtoms()])
            (folder/(first['code']+'.pkl')).write_bytes(b'changed')
            with self.assertRaises(ValueError):create_component(r,folder)


if __name__=='__main__':unittest.main()
