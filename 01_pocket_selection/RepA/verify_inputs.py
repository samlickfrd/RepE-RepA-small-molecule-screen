"""validate reference sequence"""
from pathlib import Path
import csv
import hashlib
import json
import yaml

root=Path(__file__).resolve().parent
checksums=json.loads((root/'input_checksums.json').read_text())
for name,expected in checksums.items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected, f'Input changed in transfer: {name}'
fasta=''.join(s.strip() for s in (root/'data/repA_pSC101_reference.fasta').read_text().splitlines() if not s.startswith('>'))
assert len(fasta)==316
for state,chains in [('single_chain','A'),('two_chain',['A','B'])]:
    doc=yaml.safe_load((root/'inputs'/f'repa_{state}.yaml').read_text())
    protein=doc['sequences'][0]['protein']
    assert protein['id']==chains and protein['sequence']==fasta
    assert (root/protein['msa']).is_file()
with (root/'data/repa_reference_msa.csv').open() as handle:
    reader=csv.DictReader(handle)
    assert {'key','sequence'} <= set(reader.fieldnames)
    rows=list(reader)
    assert any(r['sequence'].replace('-','').upper()==fasta for r in rows)
print(f'Verified: 316-aa reference sequence, two prediction inputs and cached MSA ({len(rows)} rows).')
