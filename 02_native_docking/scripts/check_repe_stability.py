#!/usr/bin/env python3
"""Continue a checked RepE minimization through heat/equilibration only."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import shutil
import tarfile

import numpy as np
import yaml
from amber_workflow import load_settings, md_stage, run, write_json
from check_repe_amber import REPO, digest, export_minimized
from repe_structure import geometry, read_pdb


def prepare(parent, output, form='monomer'):
    parent, output = Path(parent).resolve(), Path(output).resolve()
    bundle=REPO/'data/repe_repair'/form
    report=json.loads((parent/'validation.json').read_text())
    source,template=bundle/'selected.pdb',bundle/'template.pdb'
    review=json.loads((parent/'input_review.json').read_text())
    provenance=json.loads((parent/'receptor/provenance.json').read_text())
    done=json.loads((parent/'minimization/min.done.json').read_text())
    if (report['status']!='minimization_passed_pending_inspection' or report['issues']
            or 'alignment' not in report or review['form']!=form
            or report['input_sha256']!=digest(source)
            or report['minimized_sha256']!=digest(parent/'minimized_protein.pdb')
            or review['candidate_sha256']!=digest(source)
            or review['source_sha256']!=digest(template)
            or provenance['source_sha256']!=digest(source) or done['status']!='completed'):
        raise ValueError('A matching, completed, aligned minimization check is required')
    for key in ('aligned_backbone_rmsd_angstrom','aligned_backbone_maximum_displacement_angstrom'):
        if not math.isfinite(report['alignment'][key]):
            raise ValueError('Nonfinite aligned minimization metrics')
    settings=load_settings(parent/'amber.yaml')
    # Fix the validation protocol, independent of future production-screen options.
    settings.update(heat_ps=100,equilibrate_ps=1000,save_interval_ps=10,
                    replicates=1,complexes_csv=None,preparation_reviewed=True)
    output.mkdir(parents=True,exist_ok=False)
    (output/'receptor').mkdir(); (output/'dynamics').mkdir()
    files={}
    for origin,destination in [
        (parent/'receptor/system.prmtop',output/'receptor/system.prmtop'),
        (parent/'receptor/system.inpcrd',output/'receptor/system.inpcrd'),
        (parent/'minimization/min.rst7',output/'dynamics/min.rst7'),
        (parent/'minimized_protein.pdb',output/'minimized_protein.pdb'),
        (source,output/'selected.pdb'),(template,output/'template.pdb')]:
        shutil.copyfile(origin,destination)
        files[str(destination.relative_to(output))]=digest(destination)
    inputs=json.loads((bundle/'repair_inputs.json').read_text())
    write_json(output/'repair_inputs.json',inputs)
    (output/'amber.yaml').write_text(yaml.safe_dump(settings,sort_keys=False))
    settings=load_settings(output/'amber.yaml')
    write_json(output/'input_manifest.json',{'parent':str(parent),'form':form,'files_sha256':files,
        'parent_validation_sha256':digest(parent/'validation.json'),
        'heat_ps':100,'equilibrate_ps':1000,'replicates':1,'approved_for_production_MD':False,
        'scope':'Restrained heat/equilibration check only; no production trajectories or compound screen'})
    return settings


NUMBER=r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?'


def thermodynamics(path, stage, offset, timestep_ps):
    # Exclude AMBER's final average/RMS sections: they are not trajectory samples.
    text=Path(path).read_text().split('A V E R A G E S')[0]
    blocks=re.split(r'(?=\bNSTEP\s*=)',text)
    records=[]
    for block in blocks:
        def value(label):
            match=re.search(label+r'\s*=\s*('+NUMBER+r')',block)
            return float(match.group(1).replace('D','E').replace('d','e')) if match else None
        step=value('NSTEP'); time=value(r'TIME\(PS\)'); temp=value(r'TEMP\(K\)')
        if step is None or time is None or temp is None:
            continue
        row={'stage':stage,'time_ps':step*timestep_ps+offset,'temperature_K':temp,
             'total_energy_kcal_mol':value('Etot'),'density_g_ml':value('Density')}
        if any(not math.isfinite(v) for v in row.values() if isinstance(v,(float,int))):
            raise ValueError('Nonfinite thermodynamic sample')
        records.append(row)
    if not records:
        raise ValueError(f'No thermodynamic samples in {path}')
    return records


def mask_for_resolved(template, source):
    resolved={(r['chain'],r['number']) for r in read_pdb(template)}
    indices=[i+1 for i,r in enumerate(read_pdb(source)) if (r['chain'],r['number']) in resolved]
    if not indices:
        raise ValueError('No resolved backbone for RMSD analysis')
    return ':'+','.join(map(str,indices))+'@N,CA,C,O'


def analyze(output, settings):
    output=Path(output).resolve()
    inputs=json.loads((output/'repair_inputs.json').read_text())
    dynamics=output/'dynamics'
    mask=mask_for_resolved(output/'template.pdb',output/'selected.pdb')
    thermo=[]; rms=[]
    for stage,offset in [('heat',0),('equilibrate',100)]:
        thermo+=thermodynamics(dynamics/f'{stage}.out',stage,offset,settings['timestep_ps'])
        script=output/f'{stage}_rmsd.in'
        script.write_text(f'parm receptor/system.prmtop\nreference dynamics/min.rst7\n'
            f'trajin dynamics/{stage}.nc\nautoimage\n'
            f'rms ResolvedBackbone reference {mask} out {stage}_rmsd.dat\nrun\nquit\n')
        run(['cpptraj','-i',script],output,f'{stage}_cpptraj.log')
        values=np.loadtxt(output/f'{stage}_rmsd.dat',comments='#',ndmin=2)
        expected=settings['steps'][stage]//settings['save_steps']
        if values.shape!=(expected,2) or not np.all(np.isfinite(values)):
            raise ValueError(f'Missing/nonfinite trajectory RMSD frames for {stage}')
        for index,(_,value) in enumerate(values,1):
            rms.append({'stage':stage,'time_ps':offset+index*settings['save_interval_ps'],
                        'backbone_rmsd_to_minimization_A':float(value)})
    for name,rows in [('thermodynamics.csv',thermo),('backbone_rmsd.csv',rms)]:
        with (output/name).open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    alignment=export_minimized(output/'receptor',dynamics/'equilibrate.rst7',
                              output/'selected.pdb',output/'template.pdb',output/'equilibrated_protein.pdb')
    endpoint=geometry(output/'equilibrated_protein.pdb',output/'template.pdb',
                      inputs['sequences'],inputs['pocket_boxes'],core_tolerance=math.inf)
    write_json(output/'endpoint_geometry.json',endpoint)
    last=[r for r in thermo if r['stage']=='equilibrate']
    last=last[max(0,int(.8*len(last))):]
    def stats(rows,key):
        values=[row[key] for row in rows if row.get(key) is not None]
        return {'mean':float(np.mean(values)),'sd':float(np.std(values)),
                'minimum':float(min(values)),'maximum':float(max(values))} if values else None
    summary={'status':'heat_equilibration_completed_pending_inspection','approved_for_production_MD':False,
        'heat_ps':100,'equilibrate_ps':1000,'analysis_reference':'Resolved backbone, single best fit to saved minimized restart',
        'equilibration_backbone_rmsd_A':stats([r for r in rms if r['stage']=='equilibrate'],'backbone_rmsd_to_minimization_A'),
        'last_20_percent_equilibration_temperature_K':stats(last,'temperature_K'),
        'last_20_percent_equilibration_density_g_ml':stats(last,'density_g_ml'),
        'endpoint_alignment_to_crystal':alignment,'endpoint_geometry_issues':endpoint['issues'],
        'new_residues_inside_pocket_boxes':endpoint['new_residues_inside_pocket_boxes'],
        'limits':['One restrained heating/equilibration trajectory; not evidence of production stability or convergence',
                  'Inspect plots and loop/pocket placement before authorizing production screening']}
    write_json(output/'stability_summary.json',summary)
    plot_checks(output,thermo,rms)
    write_inspection(output,inputs)
    with tarfile.open(output/'inspection.tar.gz','w:gz') as archive:
        for name in ['minimized_protein.pdb','equilibrated_protein.pdb','inspection.pml',
                     'INSPECTION.txt','stability_checks.png','stability_summary.json','endpoint_geometry.json']:
            archive.add(output/name,arcname=name)
    print(json.dumps(summary,indent=2))


def plot_checks(output,thermo,rms):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,1,figsize=(9,10),sharex=True)
    for stage in ('heat','equilibrate'):
        rows=[r for r in thermo if r['stage']==stage]
        for axis,key,label in zip(axes[:3],('temperature_K','total_energy_kcal_mol','density_g_ml'),
                                   ('Temperature (K)','Total energy (kcal/mol)','Density (g/mL)')):
            points=[r for r in rows if r[key] is not None]
            axis.plot([r['time_ps'] for r in points],[r[key] for r in points],label=stage)
            axis.set_ylabel(label)
        rows=[r for r in rms if r['stage']==stage]
        axes[3].plot([r['time_ps'] for r in rows],[r['backbone_rmsd_to_minimization_A'] for r in rows],label=stage)
    axes[0].legend();axes[3].set_ylabel('Backbone RMSD (Å)');axes[3].set_xlabel('Time (ps)')
    for axis in axes:
        axis.axvline(100,color='grey',ls='--',lw=.8);axis.grid(alpha=.2)
    fig.tight_layout();fig.savefig(output/'stability_checks.png',dpi=160);plt.close(fig)


def write_inspection(output,inputs):
    selections=['(chain '+chain+' and resi '+str(first)+'-'+str(last)+')' for chain,first,last in inputs['loop_regions']]
    (output/'inspection.pml').write_text('reinitialize\nload minimized_protein.pdb, minimized\n'
        'load equilibrated_protein.pdb, equilibrated\nhide everything\nshow cartoon\n'
        'color gray70, minimized\ncolor cyan, equilibrated\nselect modeled, equilibrated and ('+' or '.join(selections)+')\n'
        'color orange, modeled\nshow sticks, equilibrated and resi 118\ncolor magenta, equilibrated and resi 118\n'
        'orient equilibrated\nzoom equilibrated, 4\nbg_color white\n')
    box=inputs['pocket_boxes'].get('RepE_dimerization') or next(iter(inputs['pocket_boxes'].values()),None)
    if box:
        center,half=np.array(box['center']),np.array(box['size'])/2
        corners=[center+half*np.array([x,y,z]) for x in (-1,1) for y in (-1,1) for z in (-1,1)]
        edges=[(i,j) for i in range(8) for j in range(i+1,8) if (i^j) in (1,2,4)]
        code="python\nfrom pymol import cmd\nfrom pymol.cgo import BEGIN, END, LINES, VERTEX, COLOR, LINEWIDTH\n"
        code+="box=[LINEWIDTH,2.0,BEGIN,LINES,COLOR,0.1,0.3,1.0]\n"
        for i,j in edges:
            for point in (corners[i],corners[j]):
                code+="box += [VERTEX,"+','.join(str(float(v)) for v in point)+"]\n"
        code+="box += [END]\ncmd.load_cgo(box,'reviewed_docking_box')\npython end\n"
        with (output/'inspection.pml').open('a') as handle:
            handle.write(code)
    (output/'INSPECTION.txt').write_text('Copy minimized_protein.pdb, equilibrated_protein.pdb, inspection.pml, stability_checks.png and stability_summary.json to your Mac.\n'
        'In PyMOL, cd to that copied folder and run @inspection.pml. Grey=minimized, cyan=equilibrated, orange=modeled residues, magenta=residue 118.\n'
        'Both structures use the crystal coordinate frame. Inspect rebuilt loops and the residue-118 neighborhood alongside the plots.\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--minimization',required=True)
    parser.add_argument('--form',choices=['monomer','dimer'],default='monomer')
    parser.add_argument('--out',required=True,help='New output folder')
    args=parser.parse_args()
    settings=prepare(args.minimization,args.out,args.form)
    output=Path(args.out).resolve()
    for stage in ('heat','equilibrate'):
        md_stage(settings,output/'dynamics',output/'receptor',stage,0)
    analyze(output,settings)


if __name__=='__main__':
    main()
