"""Portable CSV interface to the unchanged production exact-1,000 selector.

Added for this source collection; it is not the historical O2 launcher.
Scores must already contain independent energy/CNN extrema across conformers.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import importlib.util
import json

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    out=args.out.resolve(); meta=out.with_suffix(out.suffix+'.selection.json')
    if out.exists() or meta.exists():raise FileExistsError('Choose a fresh output path')
    root=Path(__file__).resolve().parents[1]
    path=root/'04_boltz/production/selection.py'
    expected=json.loads((path.parent/'manifest.json').read_text())['files']['selection.py']
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError('Production selection source changed')
    spec=importlib.util.spec_from_file_location('production_selection',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    with args.scores.open(newline='') as f:
        reader=csv.DictReader(f)
        required={'id','smiles','gnina_best_affinity','best_cnn_affinity'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError('Use a validated independent-extrema CSV with columns: '+', '.join(sorted(required)))
        records=list(reader)
    selected,summary=module.select_molecules(records,'exact1000')
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(selected[0]));writer.writeheader();writer.writerows(selected)
    summary.update(source_sha256=hashlib.sha256(args.scores.read_bytes()).hexdigest(),
                   selection_code_sha256=expected,output_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
                   jobs_submitted=False)
    with meta.open('x') as f:f.write(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
