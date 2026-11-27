"""Write system.pdb (everything) and benzene.sdf from the prepared Maestro structure."""
import sys
from schrodinger import structure
st = next(structure.StructureReader('181L_prep.mae'))
st.title = 'T4L_L99A_181L_prep'
st.write('system.pdb')
lig = [a.index for a in st.atom if a.pdbres.strip() == 'BNZ']
bnz = st.extract(lig)
bnz.title = 'benzene'
bnz.write('benzene.sdf')
res = {}
for r in st.residue:
    res[r.pdbres.strip()] = res.get(r.pdbres.strip(), 0) + 1
print(len(st.atom), 'atoms;', res)
print('His:', [(r.resnum, r.pdbres) for r in st.residue if r.pdbres.strip() in ('HIS','HID','HIE','HIP')])
print('formal charge', sum(a.formal_charge for a in st.atom))
