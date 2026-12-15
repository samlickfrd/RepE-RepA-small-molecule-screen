'''Visualize the PyMOL Pockets'''

from pathlib import Path
import itertools
import inspect
import os
import json
from pymol import cmd
from pymol.cgo import BEGIN, END, LINES, COLOR, VERTEX, LINEWIDTH


ROOT=Path(inspect.currentframe().f_code.co_filename).resolve().parents[1]


def box(center,size,name):
    bounds=[(center[i]-size[i]/2,center[i]+size[i]/2) for i in range(3)]
    points=list(itertools.product(*bounds))
    values=[LINEWIDTH,2.,BEGIN,LINES,COLOR,1.,.4,.05]
    for i,a in enumerate(points):
        for b in points[i+1:]:
            if sum(x!=y for x,y in zip(a,b))==1:
                values.extend([VERTEX,*a,VERTEX,*b])
    values.append(END);cmd.load_cgo(values,name)


def render():
    sites=json.loads((ROOT/'PyMol/pocket_manifest.json').read_text())
    output=ROOT/'PyMol/pocket_visuals';output.mkdir(parents=True,exist_ok=True)
    cmd.reinitialize();cmd.bg_color('white')
    only=os.environ.get('POCKET_RENDER_SITE')
    if only:
        if not (output/'all_pockets.pse').exists():
            raise ValueError('Render the full scene set before updating an individual site.')
        cmd.load(str(output/'all_pockets.pse'))
        sites=[s for s in sites if s['name']==only]
        if not sites:raise ValueError('Unknown pocket name: '+only)
    cmd.set('orthoscopic',1);cmd.set('ray_shadows',0)
    cmd.set('antialias',2);cmd.set('specular',.15)
    cmd.set('label_size',18);cmd.set('label_color','black')
    for index,site in enumerate(sites):
        cmd.disable('all')
        name=site['name'];protein=name+'_protein';region=name+'_region'
        cmd.delete(name+'_*')
        cmd.load(str(ROOT/site['receptor']),protein)
        cmd.hide('everything',protein);cmd.show('cartoon',protein)
        cmd.color('lightblue',protein)
        if site['state']=='dimer':cmd.color('palegreen',protein+' and chain B')
        if site['protein']=='RepE':
            cmd.color('cyan',protein+' and resi 160-251')
            cmd.color('wheat',protein+' and resi 133-159')
        ctr=name+'_center'
        cmd.pseudoatom(ctr,pos=site['center'])
        cmd.hide('everything',ctr)
        #display protein surface and nearby residues
        cmd.select(region,f'byres ({protein} within 6 of {ctr})')
        cmd.show('sticks',region);cmd.color('magenta',region+' and elem C')
        cmd.show('surface',protein);cmd.set('transparency',.72,protein)
        if site['DNA_context']:
            temp=name+'_source'
            cmd.load(str(ROOT/site['DNA_context']),temp)
            dna=name+'_reference_DNA'
            cmd.create(dna,temp+' and polymer.nucleic')
            cmd.delete(temp);cmd.hide('everything',dna)
            cmd.show('sticks',dna);cmd.color('gray60',dna)
            cmd.set('stick_radius',.14,dna)
        box(site['center'],site['size'],name+'_box')
        cmd.orient(protein);cmd.zoom(protein,buffer=5)
        cmd.png(str(output/(name+'_overview.png')),width=1400,height=1050,dpi=180,ray=1)
        #orient around residues before zooming in
        cmd.orient(region)
        cmd.zoom(name+'_box',buffer=5)
        cmd.scene(name,'store')
        cmd.png(str(output/(name+'_closeup.png')),width=1400,height=1050,dpi=180,ray=1)
        print('Rendered pocket:',name)
    cmd.save(str(output/'all_pockets.pse'))
    print('Saved all pocket scenes in',output)


render()
