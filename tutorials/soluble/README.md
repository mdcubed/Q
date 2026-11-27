# Soluble case study: T4 lysozyme

[FEP with Q](../README.md) · QligFEP: [windowed](qligfep/README.md), [NEQ²](qligfep_neq/README.md) · QresFEP: [L39A](qresfep/README.md) · [Membrane case](../membrane/README.md)

T4 lysozyme (T4L, 164 residues) is the classic test system for free-energy methods. It is small, rigid and well characterised, and it has a measured answer for both branches:

| Branch | Question | Structure | Tutorial | Experiment |
| --- | --- | --- | --- | --- |
| QligFEP | Does toluene bind the engineered L99A cavity better than benzene? | T4L L99A + benzene (PDB **181L**) | [windowed](qligfep/README.md), [NEQ²](qligfep_neq/README.md) | ΔG_bind: benzene −5.19, toluene −5.52 kcal/mol (Morton & Matthews 1995), so ΔΔG = −0.33 |
| QresFEP | How much does Leu39 → Ala destabilise the fold? | wild-type T4L (PDB **2LZM**) | [L39A](qresfep/README.md) | ΔΔG_fold from the QresFEP-2 benchmark set |

## Inputs (`inputs/`)

| File | Used by | What it is |
| --- | --- | --- |
| `system.pdb` | QligFEP | T4L L99A from 181L after Protein Preparation, with benzene still bound (the setup removes it) |
| `ligands.sdf` | QligFEP | benzene (crystal pose) and toluene (any pose). Explicit hydrogens; the property `dG_exp` holds the experimental ΔG |
| `prep/export.py`, `prep/make_ligands.py` | QligFEP | the export steps below as scripts |
| `2LZM_prep.pdb` | QresFEP | wild-type T4L after Protein Preparation |
| `mutations.txt` | QresFEP | the mutation to compute: `L39A` |

## Preparing a soluble protein (Schrödinger, both branches)

The FEP tools need the whole prepared system as one PDB. For QligFEP they also need every ligand as an SDF with explicit hydrogens, in the same coordinate frame. Schrödinger's job is to get protonation states, termini and missing atoms right. The tools keep these choices as they are.

### In Maestro

1. *File → Get PDB*: `181L`. It contains T4L L99A (on the pseudo-wild-type background C54T/C97A), benzene (`BNZ`), two Cl⁻ ions and β-mercaptoethanol dimers (`HED`) from the crystallisation buffer.
2. Delete what does not belong to the system you want to simulate: the `HED` molecules and the Cl⁻ ions. Keep benzene: it marks the binding pose.
3. *Protein Preparation Workflow*:
   - Preprocess: **cap termini**, fill missing side chains, create disulfide bonds; delete waters beyond 5 Å of het groups.
   - Optimise the H-bond assignment at pH 7.0 (PROPKA).
   - Restrained minimisation, heavy-atom RMSD 0.30 Å.
4. Check the result before exporting:
   - **Termini.** 181L ends at Lys162; residues 163–164 are not in the crystal. Without capping, Lys162 ends in a bare C=O with no OXT. No force-field residue matches that, and the setup stops with `LYS A162 ... cannot represent`. With *cap termini*, Maestro adds ACE and NMA caps, which the setup converts to Q's ACE/NME.
   - **Histidine.** His31 came out neutral (HID). In T4L His31 forms a salt bridge with Asp70 and is protonated in reality. It is 20 Å from the cavity, so it is kept as prepared here. For a histidine in the pocket, check a choice like this.
   - **Net charge.** +8 here.
5. Export (*File → Export Structures*):
   - `system.pdb`: the whole prepared entry, PDB format, Maestro names unchanged.
   - `ligands.sdf`: select the benzene, then *Export Structures* → SD, title `benzene`. Add toluene: build it from benzene in Maestro (add a methyl), or from SMILES `Cc1ccccc1`. Its pose does not matter (see below). Titles become ligand names: use letters, digits, `_` and `-` only.

For the mutation tutorial, `2LZM_prep.pdb` is wild-type T4L (2LZM) after Protein Preparation. It has no ligand, so it needs no SDF.

### The same from the command line

```bash
curl -s -o 181L.pdb https://files.rcsb.org/download/181L.pdb
grep -v "HED\|^HETATM.* CL " 181L.pdb > 181L_noHED.pdb          # step 2
$SCHRODINGER/utilities/prepwizard -captermini -fillsidechains -disulfides \
    -propka_pH 7.0 -rmsd 0.3 -watdist 5.0 -NOJOBID 181L_noHED.pdb 181L_prep.mae   # step 3 (about 1 min)
$SCHRODINGER/run python3 prep/export.py        # step 5: system.pdb + benzene.sdf
python prep/make_ligands.py                    # ligands.sdf = benzene + toluene (QligFEP environment)
```

## QligFEP in a soluble protein

| Definition | In this case study |
| --- | --- |
| Legs | `2.protein`: the ligand in the protein sphere; `1.water`: the ligand in a sphere of water |
| Sphere | 25 Å, centred on the ligands |
| Force field | AMBER14sb + TIP3P; ligands OpenFF 2.3 with NAGL charges |
| Ligand poses | benzene from the crystal; toluene placed on it with `--align-to benzene` |
| Waters | Q fills the sphere (1,324 waters here) |

**Why toluene can have any pose.** QligFEP keeps both ligands in the pocket at once and ties together the atoms they share, so their common core must sit on the same coordinates. You can draw every ligand in its final pose. Or you can give only the reference ligand a pose and let the setup place the others with `--align-to benzene`. The setup then finds the shared core (the 6 ring carbons), pins it onto benzene, and picks the toluene conformer with the fewest contacts with the protein. The log reports it:

```text
aligned toluene on benzene: 6/7 heavy atoms pinned, core RMSD 0.000 Å, closest receptor contact 2.93 Å, clash penalty 0.07
pose overlap benzene->toluene: 6/6 core atoms within 0.95 Å, core RMSD 0.000 Å
```

**Waters.** No crystal waters were kept, because none lay within 5 Å of benzene. Q fills the sphere with water itself, and the setup then removes added waters that sit in the ligand cavity. For a pocket with structural waters, keep them in Maestro: the setup keeps supplied waters and only fills the gaps.

**Neutralised residues.** T4L is small, so a 25 Å sphere around the cavity reaches most of it. Charged residues near the edge are neutralised: 14 here, which changes the sphere charge from +8 to +4. This is normal. Check that no charged residue *near the ligand* was neutralised.

## QresFEP in a soluble protein

| Definition | In this case study |
| --- | --- |
| Legs | `protein`: Leu39 → Ala in folded T4L; `tripeptide`: the same in Ala-Leu-Ala in water |
| Result | ΔΔG_fold = ΔG_protein − ΔG_tripeptide |
| Sphere | 25 Å, centred on the mutated residue (Leu39 Cβ; HA3 for a Gly mutation) |
| Force field | OPLSAAM here (the QresFEP-2 force field and the default); AMBER14sb works as well (`--ff AMBER14sb`) |
| Input | `2LZM_prep.pdb` and the mutation (`L39A`, chain A); no ligand |

**A different sphere from the ligand tutorials.** The mutation tutorial centres the sphere on Leu39, so it is a different system from the L99A one. That is fine: ΔΔG_fold only needs the same mutation in a protein and in a peptide.

**With a ligand bound**, you add the holo and apo legs to get ΔΔG_bind; the [membrane QresFEP tutorial](../membrane/qresfep/README.md) shows how.

## Next

Branch 1: start with [windowed QligFEP](qligfep/README.md). Branch 2: [QresFEP L39A](qresfep/README.md).
