#!/usr/bin/env python3
"""Screen MODELLER candidates; select a geometry-passing candidate, never activate it."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from repe_structure import geometry, read_pdb, write_pdb, normalize_equivalent_names


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(directory):
    directory=Path(directory).resolve()
    inputs=json.loads((directory/'repair_inputs.json').read_text())
    reference=directory/'template.pdb'
    if digest(reference)!=inputs['source_sha256']:
        raise ValueError('Reference differs from the audited template')
    catalog=json.loads((directory/'model_candidates.json').read_text())
    if catalog['source_sha256']!=inputs['source_sha256']:
        raise ValueError('MODELLER catalog belongs to another reference')
    outputs=directory/'normalized'
    outputs.mkdir(exist_ok=True)
    reports=[]
    for entry in catalog['candidates']:
        filename=entry.get('file')
        if not isinstance(filename,str) or Path(filename).name!=filename or not filename.endswith('.pdb'):
            raise ValueError('Unexpected candidate filename in MODELLER catalog')
        record={'file':filename,'DOPE_score':entry.get('DOPE_score')}
        if entry.get('failure'):
            record.update(status='modeling_failed',error=entry['failure'])
            reports.append(record)
            continue
        try:
            normalized=outputs/filename
            rows=read_pdb(directory/filename)
            permutations=normalize_equivalent_names(rows,read_pdb(reference))
            write_pdb(rows,normalized)
            report=geometry(normalized,reference,inputs['sequences'],inputs['pocket_boxes'])
            report.update(source_sha256=inputs['source_sha256'],candidate_sha256=digest(normalized),
                          DOPE_score=entry.get('DOPE_score'),mutation_policy=inputs['mutation_policy'],
                          equivalent_atom_name_permutations=permutations)
            normalized.with_suffix('.geometry.json').write_text(json.dumps(report,indent=2)+'\n')
            record.update(report)
        except (ValueError,OSError,KeyError) as error:
            record.update(status='candidate_read_failed',error=str(error))
        reports.append(record)
    eligible=[row for row in reports if row['status']=='geometry_passed_pending_AMBER'
              and isinstance(row.get('DOPE_score'),(float,int)) and math.isfinite(row['DOPE_score'])]
    eligible.sort(key=lambda row:(row['DOPE_score'],row['file']))
    result={'status':'geometry_passed_pending_AMBER' if eligible else 'no_geometry_passing_candidate',
            'approved_for_production_MD':False,'source_sha256':inputs['source_sha256'],
            'modeled_residue_ranges':inputs['loop_regions'],'mutation_policy':inputs['mutation_policy'],
            'geometry_passing_candidates':len(eligible),'candidates':reports,
            'selected':eligible[0] if eligible else None,
            'next_step':'AMBER preparation/minimization and inspection of modeled residues near each pocket; no receptor has been activated'}
    (directory/'candidate_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(f"{inputs['form']}: {len(eligible)}/{len(reports)} candidates passed geometry; {result['status']}")
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir',required=True)
    args=parser.parse_args()
    result=validate(args.work_dir)
    if not result['selected']:
        raise SystemExit(1)
