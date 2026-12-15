#In PyMOL: run /absolute/path/to/this/view_pockets.py
from pathlib import Path
import json
from pymol import cmd
from pymol.cgo import BEGIN, END, LINES, VERTEX, COLOR
import itertools

root = Path(__file__).resolve().parent
sites = json.loads((root/"results/selected_pockets.json").read_text())
def box(name, center, size, color):
    corners = list(itertools.product(*[(c-s/2,c+s/2) for c,s in zip(center,size)]))
    obj = [BEGIN, LINES, COLOR, *color]
    for a,b in itertools.combinations(corners,2):
        if sum(x!=y for x,y in zip(a,b))==1:
            obj += [VERTEX,*a,VERTEX,*b]
    cmd.load_cgo(obj+[END],name)
for i, site in enumerate(sites):
    prefix = "repe_"+site["name"]
    model = "monomer" if site["receptor"]=="1REP_monomer" else "dimer"
    cmd.load(str(root/"inputs"/(model+"_with_DNA.pdb")),prefix+"_complex")
    obj=prefix+"_complex"
    cmd.hide("everything",obj)
    cmd.show("cartoon",obj+" and polymer.protein")
    cmd.color("skyblue",obj+" and polymer.protein and resi 1-132")
    cmd.color("orange",obj+" and polymer.protein and resi 133-159")
    cmd.color("gray70",obj+" and polymer.protein and resi 160-251")
    cmd.show("sticks",obj+" and polymer.nucleic")
    cmd.color("violet",obj+" and polymer.nucleic")
    cmd.show("sticks",obj+" and polymer.protein and resi 118")
    cmd.color("red",obj+" and polymer.protein and resi 118")
    pocket=prefix+"_cavity"
    cmd.load(str(root/site["fpocket"]["sphere_file"]),pocket)
    cmd.hide("everything",pocket)
    cmd.show("spheres",pocket)
    cmd.set("sphere_scale",0.2,pocket)
    cmd.color("green",pocket)
    box(prefix+"_box",site["center"],site["box_size"],(0.1,0.5,0.8))
    if i==0:
        box(prefix+"_old_box",[5.76,44.27,58.33],[20,20,20],(0.8,0.2,0.6))
    cmd.group(prefix,prefix+"_*")
    cmd.orient(pocket)
    cmd.zoom(pocket,12)
    cmd.scene(prefix,"store")
    cmd.disable(prefix)
cmd.enable("repe_interface118_shifted")
cmd.scene("repe_interface118_shifted","recall")
cmd.bg_color("white")
print("Scenes: repe_interface118_shifted, repe_linker_dimer_B, repe_linker_monomer")
print("Green spheres show sampled cavity centers, not a ligand or pocket surface.")
