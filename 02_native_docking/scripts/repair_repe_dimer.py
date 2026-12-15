"""Complete missing heavy atoms in 2Z9O; preserve every resolved heavy-atom coordinate."""
from pathlib import Path
import hashlib
import json
import numpy as np
from openmm import Platform, unit
from openmm.app import PDBFile
from pdbfixer import PDBFixer

ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'data/2z9o_protein_only.pdb'
output=ROOT/'data/2z9o_completed_sidechains.pdb'
original=PDBFile(str(source))
def key(atom):return (atom.residue.chain.id,atom.residue.id,atom.name)
old={key(a):np.array(original.positions[a.index].value_in_unit(unit.angstrom))
     for a in original.topology.atoms() if a.element.symbol!='H'}
fixer=PDBFixer(filename=str(source),platform=Platform.getPlatformByName('CPU'))
# Do not infer or insert unresolved loops or terminal residue sequences.
fixer.missingResidues={}
fixer.findMissingAtoms()
# The last resolved residue is not the biological chain end (unresolved residues
# follow it). Do not turn that truncation into a modeled carboxylate terminus.
fixer.missingTerminals={}
fixer.addMissingAtoms(seed=20261019)
with output.open('w') as handle:PDBFile.writeFile(fixer.topology,fixer.positions,handle,keepIds=True)
rebuilt=PDBFile(str(output))
new={key(a):np.array(rebuilt.positions[a.index].value_in_unit(unit.angstrom))
     for a in rebuilt.topology.atoms() if a.element.symbol!='H'}
assert set(old)<=set(new)
max_delta=max(float(np.linalg.norm(old[k]-new[k])) for k in old)
assert max_delta<.002, max_delta
added=[{'chain':k[0],'residue':k[1],'atom':k[2],'position_A':new[k].tolist()} for k in sorted(set(new)-set(old))]
record={'source':'data/'+source.name,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'output':'data/'+output.name,'output_sha256':hashlib.sha256(output.read_bytes()).hexdigest(),
        'method':'PDBFixer addMissingAtoms(seed=20261019), CPU platform. Missing heavy atoms completed; no hydrogens, terminal OXT caps or missing residues/loops added. Original resolved atom positions preserved.',
        'original_heavy_atoms':len(old),'completed_heavy_atoms':len(new),'maximum_original_atom_displacement_A':max_delta,
        'added_atoms':added,'uncertainty':'Added side-chain conformations are modeled, not experimental coordinates; unresolved loop/terminal residues remain absent.'}
(ROOT/'data/2z9o_sidechain_completion.json').write_text(json.dumps(record,indent=2)+'\n')
print(f'Added {len(added)} heavy atoms; maximum original atom displacement {max_delta:.5f} Å.')
