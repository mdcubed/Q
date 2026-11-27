"""ligands.sdf: benzene with its crystal pose (from Protein Preparation) + toluene from SMILES (any pose;
qligfep_setup --align-to benzene places it). dG_exp: Morton & Matthews 1995 (ITC), kcal/mol."""
from rdkit import Chem
from rdkit.Chem import AllChem
bnz = Chem.MolFromMolFile('prep/benzene.sdf', removeHs=False)
bnz.SetProp('_Name', 'benzene'); bnz.SetProp('dG_exp', '-5.19')
tol = Chem.AddHs(Chem.MolFromSmiles('Cc1ccccc1')); AllChem.EmbedMolecule(tol, randomSeed=1); AllChem.MMFFOptimizeMolecule(tol)
tol.SetProp('_Name', 'toluene'); tol.SetProp('dG_exp', '-5.52')
w = Chem.SDWriter('ligands.sdf')
for m in (bnz, tol):
    w.write(m)
w.close()
