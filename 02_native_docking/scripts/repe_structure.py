"""Protein-only PDB parsing and conservative geometry screening for RepE repairs.

All distances are angstroms. This is a screening gate, not a replacement for
AMBER preparation/minimization, Ramachandran analysis, or experimental validation.
"""
from collections import OrderedDict, defaultdict
from pathlib import Path
import math
import numpy as np
from scipy.spatial import cKDTree

AA = dict(zip('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split(),
              'ARNDCQEGHILKMFPSTWYV'))
ALIASES = {name: 'HIS' for name in ('HID','HIE','HIP','HSD','HSE','HSP')}
# Standard heavy-atom connectivity; peptide bonds are added explicitly by chain.
SIDECHAINS = {
 'ALA':'', 'ARG':'CB-CG CG-CD CD-NE NE-CZ CZ-NH1 CZ-NH2',
 'ASN':'CB-CG CG-OD1 CG-ND2', 'ASP':'CB-CG CG-OD1 CG-OD2', 'CYS':'CB-SG',
 'GLN':'CB-CG CG-CD CD-OE1 CD-NE2', 'GLU':'CB-CG CG-CD CD-OE1 CD-OE2', 'GLY':'',
 'HIS':'CB-CG CG-ND1 ND1-CE1 CE1-NE2 NE2-CD2 CD2-CG',
 'ILE':'CB-CG1 CB-CG2 CG1-CD1', 'LEU':'CB-CG CG-CD1 CG-CD2',
 'LYS':'CB-CG CG-CD CD-CE CE-NZ', 'MET':'CB-CG CG-SD SD-CE',
 'PHE':'CB-CG CG-CD1 CG-CD2 CD1-CE1 CD2-CE2 CE1-CZ CE2-CZ',
 'PRO':'CB-CG CG-CD CD-N', 'SER':'CB-OG', 'THR':'CB-OG1 CB-CG2',
 'TRP':'CB-CG CG-CD1 CG-CD2 CD1-NE1 NE1-CE2 CE2-CD2 CD2-CE3 CE3-CZ3 CZ3-CH2 CH2-CZ2 CZ2-CE2',
 'TYR':'CB-CG CG-CD1 CG-CD2 CD1-CE1 CD2-CE2 CE1-CZ CE2-CZ CZ-OH',
 'VAL':'CB-CG1 CB-CG2'}


def bonds(name):
    pairs = [('N','CA'),('CA','C'),('C','O')]
    if name != 'GLY':
        pairs.append(('CA','CB'))
    return pairs + [tuple(pair.split('-')) for pair in SIDECHAINS[name].split()]


def required_atoms(name):
    return {atom for pair in bonds(name) for atom in pair}


def read_pdb(path):
    rows = OrderedDict()
    models = 0
    for line in Path(path).read_text().splitlines():
        if line.startswith('MODEL '):
            models += 1
            if models > 1:
                raise ValueError('Supply one structure, not a multi-model PDB')
        if line.startswith('HETATM'):
            raise ValueError('RepE repair requires a protein-only PDB')
        if not line.startswith('ATOM  '):
            continue
        if line[16:17] not in (' ', 'A') or line[26:27].strip():
            raise ValueError('Resolve alternate locations/insertion codes before repair')
        name = ALIASES.get(line[17:20].strip(), line[17:20].strip())
        if name not in AA:
            raise ValueError(f'Unsupported amino acid: {name}')
        atom = line[12:16].strip()
        atom = {'OT1':'O','OT2':'OXT'}.get(atom, atom)
        if name == 'ILE' and atom == 'CD':
            atom = 'CD1'
        element = line[76:78].strip() if len(line) >= 78 else ''
        element = element or atom.lstrip('0123456789')[0]
        if element.upper() in ('H', 'D'):
            continue
        key = (line[21:22], int(line[22:26]))
        residue = rows.setdefault(key, {'chain':key[0], 'number':key[1], 'name':name, 'atoms':OrderedDict()})
        if residue['name'] != name or atom in residue['atoms']:
            raise ValueError(f'Duplicate/inconsistent atom: {key}/{atom}')
        xyz = np.array([float(line[i:i+8]) for i in (30,38,46)])
        if not np.all(np.isfinite(xyz)):
            raise ValueError(f'Nonfinite coordinates: {key}/{atom}')
        residue['atoms'][atom] = xyz
    if not rows:
        raise ValueError('PDB contains no protein atoms')
    return list(rows.values())


def atom_map(rows):
    return {(r['chain'], r['number'], name): xyz for r in rows for name,xyz in r['atoms'].items()}


def normalize_equivalent_names(rows, reference, tolerance=0.01):
    """Restore reference labels only for exact, chemically symmetric permutations.

    Mutates labels in rows, never coordinates. Aromatic ring swaps are coupled;
    partial swaps and real movement remain visible to the geometry gate.
    """
    groups = {
        'ASP': [('OD1','OD2')], 'GLU': [('OE1','OE2')],
        'PHE': [('CD1','CD2'),('CE1','CE2')],
        'TYR': [('CD1','CD2'),('CE1','CE2')],
        'ARG': [('NH1','NH2')], 'LEU': [('CD1','CD2')],
        'VAL': [('CG1','CG2')],
    }
    source = {(r['chain'],r['number']):r for r in reference}
    changes = []
    for row in rows:
        ref = source.get((row['chain'],row['number']))
        pairs = groups.get(row['name'], [])
        if not ref or ref['name'] != row['name'] or not pairs:
            continue
        names = [name for pair in pairs for name in pair]
        atoms, original = row['atoms'], ref['atoms']
        if not all(name in atoms and name in original for name in names):
            continue
        current = max(np.linalg.norm(atoms[n]-original[n]) for n in names)
        swapped = max(np.linalg.norm(atoms[a]-original[b])
                      for pair in pairs for a,b in (pair,pair[::-1]))
        if swapped <= tolerance and current > tolerance:
            for a,b in pairs:
                atoms[a],atoms[b] = atoms[b],atoms[a]
            changes.append({'chain':row['chain'],'number':row['number'],
                            'residue':row['name'],'swapped_atom_pairs':[list(p) for p in pairs],
                            'maximum_displacement_after_relabeling_angstrom':float(swapped)})
    return changes


def write_pdb(rows, path):
    lines = []
    serial = 1
    last_chain = None
    for row in rows:
        if last_chain is not None and last_chain != row['chain']:
            lines.append('TER')
        for name,xyz in row['atoms'].items():
            label = ' ' + name.ljust(3) if len(name) < 4 else name
            lines.append(f"ATOM  {serial:5d} {label} {row['name']:>3s} {row['chain']}{row['number']:4d}    " +
                         ''.join(f'{value:8.3f}' for value in xyz) + f"{1.0:6.2f}{0.0:6.2f}          {name[0]:>2s}")
            serial += 1
        last_chain = row['chain']
    Path(path).write_text('\n'.join(lines + ['TER','END']) + '\n')


def dihedral(a,b,c,d):
    axis = c-b
    norm = np.linalg.norm(axis)
    if norm < 1e-8:
        return float('nan')
    axis = axis/norm
    left, right = a-b, d-c
    left -= np.dot(left,axis)*axis
    right -= np.dot(right,axis)*axis
    return math.degrees(math.atan2(np.dot(np.cross(axis,left),right),np.dot(left,right)))


def geometry(candidate, reference, sequences, pocket_boxes=None, core_tolerance=0.01):
    rows, source = read_pdb(candidate), read_pdb(reference)
    coordinates, original = atom_map(rows), atom_map(source)
    issues, inherited = [], []
    def add(kind, keys, **details):
        record = {'kind':kind, 'atoms':[list(key) for key in keys], **details}
        (issues if any(key not in original for key in keys) else inherited).append(record)
    observed = defaultdict(list)
    for row in rows:
        observed[row['chain']].append(row)
    if set(observed) != set(sequences):
        issues.append({'kind':'chain_mismatch','expected':list(sequences),'observed':list(observed)})
    for chain, seq in sequences.items():
        group = observed.get(chain, [])
        if [r['number'] for r in group] != list(range(1,len(seq)+1)) or ''.join(AA[r['name']] for r in group) != seq:
            issues.append({'kind':'sequence_or_numbering_mismatch','chain':chain})
    missing_core = [key for key in original if key not in coordinates]
    if missing_core:
        issues.append({'kind':'missing_original_atoms','atoms':[list(key) for key in missing_core]})
    displacement = max((float(np.linalg.norm(coordinates[key]-xyz)) for key,xyz in original.items() if key in coordinates), default=float('inf'))
    if displacement > core_tolerance:
        issues.append({'kind':'crystal_core_moved','maximum_angstrom':displacement,'tolerance_angstrom':core_tolerance})
    graph = defaultdict(set)
    def connect(a,b):
        if a in coordinates and b in coordinates:
            graph[a].add(b);graph[b].add(a)
            distance = float(np.linalg.norm(coordinates[a]-coordinates[b]))
            elements = ''.join(sorted((a[2][0],b[2][0])))
            low,high = {'CC':(1.2,1.75),'CN':(1.1,1.7),'CO':(1.1,1.6),'CS':(1.6,2.05)}.get(elements,(1.1,2.1))
            if not low <= distance <= high:
                add('bond_length', [a,b], distance_angstrom=distance, accepted=[low,high])
    for row in rows:
        key = row['chain'],row['number']
        names = set(row['atoms'])
        missing = required_atoms(row['name'])-names
        if missing:
            issues.append({'kind':'missing_heavy_atoms','chain':key[0],'residue':key[1],'names':sorted(missing)})
        extras = names-required_atoms(row['name'])-{'OXT'}
        if extras:
            issues.append({'kind':'unexpected_heavy_atoms','chain':key[0],'residue':key[1],'names':sorted(extras)})
        for a,b in bonds(row['name']):
            connect((*key,a),(*key,b))
        if 'OXT' in names:
            connect((*key,'C'),(*key,'OXT'))
        if {'N','CA','C','CB'} <= names:
            atom = row['atoms'];ca = atom['CA']
            volume = float(np.dot(np.cross(atom['N']-ca,atom['C']-ca),atom['CB']-ca))
            # The N, C, CB ordering gives a positive signed volume for standard L residues.
            if volume <= .1:
                add('inverted_or_degenerate_CA_chirality',[(*key,n) for n in ('N','CA','C','CB')],signed_volume=volume)
    for chain, group in observed.items():
        for left,right in zip(group,group[1:]):
            if right['number'] != left['number']+1:
                continue
            a,b = (chain,left['number']),(chain,right['number'])
            connect((*a,'C'),(*b,'N'))
            if not {'CA','C'} <= set(left['atoms']) or not {'N','CA'} <= set(right['atoms']):
                continue
            cn = float(np.linalg.norm(left['atoms']['C']-right['atoms']['N']))
            if not 1.2 <= cn <= 1.5:
                add('peptide_C_N_length',[(*a,'C'),(*b,'N')],distance_angstrom=cn)
            omega = dihedral(left['atoms']['CA'],left['atoms']['C'],right['atoms']['N'],right['atoms']['CA'])
            if not math.isfinite(omega) or (abs(abs(omega)-180)>30 and not (right['name']=='PRO' and abs(omega)<=30)):
                add('peptide_planarity_or_nonproline_cis',[(*a,'CA'),(*a,'C'),(*b,'N'),(*b,'CA')],omega_degrees=omega)
    keys = list(coordinates)
    xyz = np.array([coordinates[key] for key in keys])
    for i,j in sorted(cKDTree(xyz).query_pairs(2.0)):
        a,b = keys[i],keys[j]
        near, frontier = {a}, {a}
        for _ in range(3):
            frontier = {n for key in frontier for n in graph[key]}-near
            near |= frontier
        if b not in near:
            add('severe_nonbonded_contact',[a,b],distance_angstrom=float(np.linalg.norm(xyz[i]-xyz[j])))
    overlaps = {}
    new = {key:xyz for key,xyz in coordinates.items() if key not in original}
    for name,box in (pocket_boxes or {}).items():
        center,half = np.array(box['center']),np.array(box['size'])/2
        touched = sorted({(key[0],key[1]) for key,xyz in new.items() if np.all(np.abs(xyz-center)<=half)})
        overlaps[name] = [list(key) for key in touched]
    return {'candidate':str(Path(candidate).resolve()),'reference':str(Path(reference).resolve()),
            'status':'geometry_passed_pending_AMBER' if not issues else 'rejected_geometry',
            'approved_for_production_MD':False,'core_maximum_displacement_angstrom':displacement,
            'new_heavy_atoms':len(new),'issues':issues,'inherited_geometry_warnings':inherited,
            'new_residues_inside_pocket_boxes':overlaps,
            'limits':['Modeled loops/termini are hypotheses, not experimentally resolved coordinates',
                      'Passing this geometry screen still requires AMBER preparation/minimization and pocket inspection']}
