"""Module containing the OpenFF2Q class to process ligands and generate OpenFF parameter files for QligFEP."""

from io import StringIO
from pathlib import Path
from typing import Optional, TextIO

import numpy as np
from joblib import Parallel, delayed, parallel_config
from openff.toolkit import ForceField, Molecule, Topology
from openff.toolkit.utils.nagl_wrapper import NAGLToolkitWrapper
from openff.units import unit
from tqdm import tqdm

from .chemIO import MoleculeIO
from .forcefields.smirnoff_q import (
    QParameterSet,
    build_q_parameter_set,
    format_atom_name,
    round_charges_preserving_sum,
    write_lib,
    write_pdb,
    write_prm,
)
from .IO import get_force_field_paths, parse_prm
from .logger import logger
from .pdb_utils import (
    append_pdb_to_another,
    pdb_parse_out,
    read_pdb_to_dataframe,
    write_dataframe_to_pdb,
)
from .provenance import provenance_header
from .settings.settings import FF_DIR

__all__ = ["OpenFF2Q", "round_charges_preserving_sum"]


class OpenFF2Q(MoleculeIO):
    """Class to process ligands and generate OpenFF parameter files for QligFEP. Dictionary
    variables use ligand names as keys, as setup in the MoleculeIO class.

    Attributes:
        mapping: Dictionary with enumerated list of atoms containing [index, name, type, charge, Xcoord, Ycoord, Zcoord]
        forcefield: OpenFF ForceField object.
        topologies: Dict with mol names as keys and `openff.toolkit.topology.Topology` objects as values.
        parameters: Dict with mol names as keys and `openff.toolkit.typing.engines.smirnoff.parameters.ParameterList`
            objects as values (populated in ``legacy_writer`` mode).
        param_sets: Dict with mol names as keys and ``QParameterSet`` objects as values (v2 mode).
        charges_list_magnitude: Dictionary to store the partial charge magnitude for each
            atom in the ligand for each ligand.
        total_charges: Dictionary to store the total charges for each ligand.
    """

    def __init__(
        self,
        lig,
        pattern: str = "*.sdf",
        reindex_hydrogens: bool = True,
        nagl: bool = True,
        n_jobs: int = 1,
        forcefield: str = "openff-2.3.0.offxml",
        nagl_model: Optional[str] = None,
        legacy_writer: bool = False,
    ):
        """Initialize OpenFF2Q to process ``.sdf`` ligand inputs.

        Args:
            lig: sdf file containing several molecules or directory containing the sdf files.
            pattern: Glob pattern used when ``lig`` is a directory. Defaults to ``"*.sdf"``.
            reindex_hydrogens: If True, assert hydrogens are at the end of the atom list and
                reindex if needed. Defaults to True.
            nagl: If True (default), use the force field's NAGL/offxml charge handler (or
                ``nagl_model`` if overridden). Set to False to use AM1-BCC.
            n_jobs: Number of jobs to parallelize ligand parameterization / charge calculation.
            forcefield: OpenFF forcefield file to use for ligand parameters. Defaults to ``"openff-2.3.0.offxml"``.
            nagl_model: Optional explicit NAGL model override (e.g. ``"openff-gnn-am1bcc-1.0.0.pt"``).
                Defaults to None (uses the ``.offxml`` file's own charge handler in v2, or
                ``"openff-gnn-am1bcc-1.0.0.pt"`` in ``legacy_writer`` mode).
            legacy_writer: If True, reproduce legacy v1 3-decimal/truncated-epsilon/single-improper
                output for campaign comparison. Defaults to False (v2 Interchange converter).
        """
        super().__init__(lig, pattern=pattern, reindex_hydrogens=reindex_hydrogens)
        self.n_jobs = n_jobs
        self.out_dir = Path(self.lig).parent
        self.mapping = {lname: {} for lname in self.lig_names}
        self.forcefield_name = forcefield if forcefield is not None else "openff-2.3.0.offxml"
        self.forcefield = self._set_forcefield(forcefield)
        self.legacy_writer = bool(legacy_writer)
        self.param_sets: dict[str, QParameterSet] = {}
        self.charges_list_magnitude = {}
        self.total_charges = {}

        if not nagl:
            self.charge_method = "am1bcc"
        elif nagl_model is not None:
            self.charge_method = nagl_model
        else:
            self.charge_method = "offxml"

        if self.legacy_writer:
            self.topologies, self.parameters = self.set_topologies_and_parameters()
            legacy_model = nagl_model if nagl_model is not None else "openff-gnn-am1bcc-1.0.0.pt"
            self._set_nagl(nagl=nagl, nagl_model=legacy_model)
        else:
            self.topologies = {
                lname: Topology.from_molecules(mol) for lname, mol in zip(self.lig_names, self.molecules)
            }
            self.parameters = {}
            self.nagl = None
            self.nagl_partial_charg_str = nagl_model if nagl else None

    def _set_forcefield(self, ffstring: Optional[str]) -> ForceField:
        if ffstring is None:
            ffstring = "openff-2.3.0.offxml"
        logger.debug(f"Forcefield for the ligand parameters: {ffstring}")
        return ForceField(ffstring)

    def _set_nagl(self, nagl: bool, nagl_model: str = "openff-gnn-am1bcc-1.0.0.pt"):
        """Set the NAGL model to be used for partial charge calculation in legacy mode."""
        if nagl:
            self.nagl = NAGLToolkitWrapper()
            logger.debug(f"Warming up the NAGL toolkit with model: {nagl_model}")
            self.nagl_partial_charg_str = nagl_model
            self.nagl.assign_partial_charges(Molecule.from_smiles("C"), self.nagl_partial_charg_str)
        else:
            self.nagl_partial_charg_str = None
            self.nagl = None

    def _assign_charge(self, molecule: Molecule) -> np.ndarray:
        """Assign partial charges to an input Molecule and return elementary-charge magnitudes."""
        mol_label = getattr(molecule, "name", None) or "<unnamed>"
        try:
            if self.nagl is not None:
                self.nagl.assign_partial_charges(molecule, partial_charge_method=self.nagl_partial_charg_str)
            else:
                molecule.assign_partial_charges(partial_charge_method="am1bcc")
        except Exception as exc:
            raise RuntimeError(f"Failed to assign charges for molecule {mol_label!r}: {exc}") from exc

        if molecule.partial_charges is None:
            raise RuntimeError(f"Charge assignment produced None for molecule {mol_label!r}")

        return np.asarray(molecule.partial_charges.m_as(unit.elementary_charge), dtype=np.float64)

    def _provenance(self, generator: str, **details) -> str:
        """Provenance header for the ligand .lib/.prm files written by this class."""
        if self.legacy_writer:
            charges = (
                f"NAGL ({self.nagl_partial_charg_str})"
                if self.nagl is not None
                else "AM1-BCC (OpenFF toolkit)"
            )
            info = {"Force field": f"OpenFF {self.forcefield_name}", "Charges": charges, "Writer": "legacy-v1"}
        else:
            info = {"Force field": f"OpenFF {self.forcefield_name}", "Charges": self.charge_method}
        info.update(details)
        return provenance_header(f"QligFEP.openff2Q.OpenFF2Q.{generator}", details=info)

    def set_topologies_and_parameters(self):
        topologies = {}
        parameters = {}
        for lname, mol in zip(self.lig_names, self.molecules):
            topology = Topology.from_molecules(mol)
            topologies.update({lname: topology})
            parameters.update({lname: self.forcefield.label_molecules(topology)[0]})
        return topologies, parameters

    def _build_v2_param_set(self, lname: str, molecule: Molecule) -> QParameterSet:
        return build_q_parameter_set(
            molecule,
            self.forcefield,
            forcefield_name=self.forcefield_name,
            ligand_name=lname,
            charge_method=self.charge_method,
        )

    def process_ligands(self) -> None:
        """Assigns partial charges and builds parameter mappings for each ligand."""
        if self.legacy_writer:
            logger.info("Calculating charges (legacy writer)")
            backend = "threading" if self.nagl else "multiprocessing"
            with parallel_config(n_jobs=self.n_jobs, backend=backend):
                molecules = tqdm(self.molecules)
                charges_magnitudes = Parallel()(delayed(self._assign_charge)(molecule) for molecule in molecules)
            logger.info("Done! Preparing legacy .lib, .prm and .pdb mappings for each ligand")
            logger.debug(f"Output path: {self.out_dir}")
            for lname, charges in zip(self.lig_names, charges_magnitudes):
                charges = round_charges_preserving_sum(charges, decimals=3)
                self.charges_list_magnitude.update({lname: charges})
                formatted_sum = f"{charges.sum():.3f}"
                if formatted_sum == "-0.000":
                    formatted_sum = "0.000"
                self.total_charges.update({lname: formatted_sum})
                self.create_atom_prm_mapping(lname)
        else:
            logger.info("Parameterizing ligands via Interchange (v2)")
            backend = "multiprocessing" if self.charge_method == "am1bcc" else "threading"
            with parallel_config(n_jobs=self.n_jobs, backend=backend):
                pairs = list(zip(self.lig_names, self.molecules))
                param_sets = Parallel()(
                    delayed(self._build_v2_param_set)(lname, mol) for lname, mol in tqdm(pairs)
                )
            logger.info("Done! Preparing .lib, .prm and .pdb mappings for each ligand")
            logger.debug(f"Output path: {self.out_dir}")
            for lname, ps in zip(self.lig_names, param_sets):
                self.param_sets[lname] = ps
                charges = ps.rounded_charges(decimals=6)
                self.charges_list_magnitude[lname] = charges
                formatted_sum = f"{charges.sum():.6f}"
                if formatted_sum == "-0.000000":
                    formatted_sum = "0.000000"
                self.total_charges[lname] = formatted_sum
                self.create_atom_prm_mapping(lname)

        all_formal_charges = [self.total_charges[n] for n in self.lig_names]
        if np.unique(all_formal_charges).size > 1:
            logger.warning(f"Formal charges of ligands in .sdf are not unique: {self.total_charges}")
        else:
            logger.info(f"Output files prepared for {len(self.lig_names)} ligands")

    def write_ligand_files(self, prefix=None, residue_name: str = "LIG") -> None:
        """Writes the .lib, .prm and .pdb files for each ligand.

        Args:
            prefix: a custom prefix to be added to the atom types on the .lib/.prm files.
                Defaults to None.
            residue_name: name of the residue in the .lib file, matching the residue on the pdb file.
                Defaults to "LIG".
        """
        for name, _ in self:
            self.write_lib_Q(name, prefix=prefix, residue_name=residue_name)
            self.write_prm_Q(name, prefix=prefix)
            self.write_PDB(name, residue_name=residue_name)
        logger.info(f"Output files written for {len(self.lig_names)} ligands")

    def create_atom_prm_mapping(self, lname):
        """Populate ``self.mapping[lname]`` from OpenFF ``Molecule`` atom data and conformer coordinates."""
        mol = self[lname]
        if mol is None:
            raise KeyError(f"Ligand {lname!r} not found in MoleculeIO")

        n_atoms = mol.n_atoms
        if mol.n_conformers > 0 and mol.conformers[0] is not None:
            coords_arr = np.asarray(mol.conformers[0].m_as(unit.angstrom), dtype=np.float64)
        else:
            coords_arr = np.zeros((n_atoms, 3), dtype=np.float64)

        charges = self.charges_list_magnitude[lname]
        if len(charges) != n_atoms:
            raise ValueError(
                f"Ligand {lname!r}: charge count ({len(charges)}) does not match atom count ({n_atoms})"
            )

        self.mapping[lname] = {}
        for cnt, atom in enumerate(mol.atoms):
            atom_index = cnt + 1
            elem = atom.symbol
            atom_name = f"{elem}{atom_index}" if self.legacy_writer else format_atom_name(elem, atom_index)
            charge_str = f"{charges[cnt]:.3f}" if self.legacy_writer else f"{charges[cnt]:.6f}"
            xyz = coords_arr[cnt]
            self.mapping[lname][cnt] = [
                str(atom_index),
                atom_name,
                elem,
                charge_str,
                f"{xyz[0]:.4f}",
                f"{xyz[1]:.4f}",
                f"{xyz[2]:.4f}",
            ]

    def write_lib_Q(
        self,
        lname: str,
        outfile: Optional[TextIO] = None,
        prefix: Optional[str] = None,
        residue_name: str = "LIG",
    ):
        """Writes Q's .lib file for a given ligand."""
        if not self.legacy_writer:
            target: Path | TextIO = outfile if outfile is not None else (self.out_dir / f"{lname}.lib")
            write_lib(
                self.param_sets[lname],
                target,
                prefix=prefix,
                residue_name=residue_name,
                include_provenance=(outfile is None),
                generator="QligFEP.openff2Q.OpenFF2Q.write_lib_Q",
            )
            return

        parameters = self.parameters[lname]
        mapping = self.mapping[lname]
        total_charge = self.total_charges[lname]

        if outfile is None:
            libfile_out = self.out_dir / f"{lname}.lib"
            outfile = open(libfile_out, "w")  # noqa: SIM115
            should_close = True
            outfile.write(self._provenance("write_lib_Q", Ligand=lname))
        else:
            should_close = False

        try:
            label = "{" + residue_name + "}"
            outfile.write(f"{label}    ! atoms no {len(mapping)}   total charge {total_charge} \n\n")

            outfile.write("[info] \n SYBYLtype RESIDUE \n\n")

            outfile.write("[atoms] \n")
            for at in mapping:
                at_name = prefix + mapping[at][1].lower() if prefix is not None else mapping[at][1].lower()
                outfile.write(
                    f"{mapping[at][0]:>4s}   {mapping[at][1]:10}{at_name:11}{mapping[at][3]:>10s}\n"
                )
            outfile.write("\n[bonds]\n")
            for bond in parameters["Bonds"]:
                ai = mapping[bond[0]][1]
                aj = mapping[bond[1]][1]
                outfile.write(f"{ai:10s}{aj}\n")

            outfile.write("\n[impropers]\n")
            for torsion in parameters["ImproperTorsions"]:
                ai = mapping[torsion[0]][1]
                aj = mapping[torsion[1]][1]
                ak = mapping[torsion[2]][1]
                al = mapping[torsion[3]][1]
                outfile.write(f"{ai:10}{aj:10}{ak:10}{al}\n")
        finally:
            if should_close:
                outfile.close()

    def write_prm_Q(self, lname: str, outfile: Optional[TextIO] = None, prefix: Optional[str] = None):
        """Writes Q's .prm file for a given ligand."""
        if not self.legacy_writer:
            target: Path | TextIO = outfile if outfile is not None else (self.out_dir / f"{lname}.prm")
            write_prm(
                self.param_sets[lname],
                target,
                prefix=prefix,
                include_provenance=(outfile is None),
                include_options=True,
                generator="QligFEP.openff2Q.OpenFF2Q.write_prm_Q",
            )
            return

        def insert_prefix(at_name, prefix: Optional[str]):
            if prefix is not None:
                return prefix + at_name
            return at_name

        prm_template = str(FF_DIR / "NOMERGE.prm")
        parameters = self.parameters[lname]
        mapping = self.mapping[lname]

        if outfile is None:
            prmfile_out = f"{self.out_dir / lname}.prm"
            outfile = open(prmfile_out, "w")  # noqa: SIM115
            should_close = True
            outfile.write(self._provenance("write_prm_Q", Ligand=lname))
        else:
            should_close = False

        try:
            mol = self[lname]
            with open(prm_template) as infile:
                for line in infile:
                    block = 0
                    outfile.write(line)
                    if len(line) > 1:
                        if line == "! Ligand vdW parameters\n":
                            block = 1
                        if line == "! Ligand bond parameters\n":
                            block = 2
                        if line == "! Ligand angle parameters\n":
                            block = 3
                        if line == "! Ligand torsion parameters\n":
                            block = 4
                        if line == "! Ligand improper parameters\n":
                            block = 5

                    if block == 1:
                        for atom_indices, parameter in parameters["vdW"].items():
                            ai = atom_indices[0]
                            ai_name = insert_prefix(mapping[ai][1].lower(), prefix)
                            epsilon = float(parameter.epsilon.m_as(unit.kilocalorie_per_mole))
                            epsilon23 = epsilon / 2
                            Rmin = float(parameter.rmin_half.m_as(unit.angstrom))
                            assert len(atom_indices) == 1, f"More than 1 atom indices present: {atom_indices}"
                            mass = f"{round(mol.atoms[atom_indices[0]].mass.m_as(unit.dalton), 2):.2f}"
                            outfile.write(
                                f"{ai_name:<6}{Rmin:>16.3f}{0.00: 12.1f}{epsilon:>10.3f}{Rmin:>12.3f}{epsilon23:>11.5f}{mass:>11s}\n"
                            )

                    if block == 2:
                        for atom_indices, parameter in parameters["Bonds"].items():
                            ai = atom_indices[0]
                            ai_name = insert_prefix(mapping[ai][1].lower(), prefix)
                            aj = atom_indices[1]
                            aj_name = insert_prefix(mapping[aj][1].lower(), prefix)
                            fc = float(parameter.k.m_as(unit.kilocalorie_per_mole / unit.angstrom**2))
                            leng = float(parameter.length.m_as(unit.angstrom))
                            outfile.write(f"{ai_name:13}{aj_name:13}{fc:10.1f}{leng:>11.4f}\n")

                    if block == 3:
                        for atom_indices, parameter in parameters["Angles"].items():
                            ai = atom_indices[0]
                            ai_name = insert_prefix(mapping[ai][1].lower(), prefix)
                            aj = atom_indices[1]
                            aj_name = insert_prefix(mapping[aj][1].lower(), prefix)
                            ak = atom_indices[2]
                            ak_name = insert_prefix(mapping[ak][1].lower(), prefix)
                            fc = float(parameter.k.m_as(unit.kilocalorie_per_mole / unit.radian**2))
                            angle = float(parameter.angle.m_as(unit.degree))
                            outfile.write(f"{ai_name:13}{aj_name:13}{ak_name:13}{fc:>10.2f}{angle:>11.3f}\n")

                    if block == 4:
                        for atom_indices, parameter in parameters["ProperTorsions"].items():
                            forces = []
                            ai = atom_indices[0]
                            ai_name = insert_prefix(mapping[ai][1].lower(), prefix)
                            aj = atom_indices[1]
                            aj_name = insert_prefix(mapping[aj][1].lower(), prefix)
                            ak = atom_indices[2]
                            ak_name = insert_prefix(mapping[ak][1].lower(), prefix)
                            al = atom_indices[3]
                            al_name = insert_prefix(mapping[al][1].lower(), prefix)
                            max_phase = len(parameter.phase)

                            for i in range(0, max_phase):
                                fc = float(parameter.k[i].m_as(unit.kilocalorie_per_mole))
                                phase = float(parameter.phase[i].m_as(unit.degree))
                                paths = int(parameter.idivf[i])

                                if i != max_phase - 1 and max_phase > 1:
                                    minimum = float(parameter.periodicity[i]) * -1
                                else:
                                    minimum = float(parameter.periodicity[i])

                                forces.append((fc, minimum, phase, paths))

                            for force in forces:
                                outfile.write(
                                    f"""{ai_name:13}{aj_name:13}{ak_name:13}{al_name:13}{force[0]:>10.4f}{force[1]:>6.1f}{force[2]:>11.1f}{force[3]:>6.1f}\n"""
                                )

                    if block == 5:
                        for atom_indices, parameter in parameters["ImproperTorsions"].items():
                            ai = atom_indices[0]
                            ai_name = insert_prefix(mapping[ai][1].lower(), prefix)
                            aj = atom_indices[1]
                            aj_name = insert_prefix(mapping[aj][1].lower(), prefix)
                            ak = atom_indices[2]
                            ak_name = insert_prefix(mapping[ak][1].lower(), prefix)
                            al = atom_indices[3]
                            al_name = insert_prefix(mapping[al][1].lower(), prefix)
                            fc = float(parameter.k[0].m_as(unit.kilocalorie_per_mole))
                            phase = float(parameter.phase[0].m_as(unit.degree))
                            outfile.write(
                                f"""{ai_name:13}{aj_name:13}{ak_name:13}{al_name:13}{fc:10.1f}{phase:11.1f}\n"""
                            )
        finally:
            if should_close:
                outfile.close()

    def write_PDB(self, lname: str, outfile: Optional[TextIO] = None, residue_name: str = "LIG"):
        """Writes pdb file for a given ligand."""
        if not self.legacy_writer:
            target: Path | TextIO = outfile if outfile is not None else (self.out_dir / f"{lname}.pdb")
            write_pdb(self.param_sets[lname], target, residue_name=residue_name)
            return

        mapping = self.mapping[lname]

        if outfile is None:
            pdbfile_out = self.out_dir / f"{lname}.pdb"
            outfile = open(pdbfile_out, "w")  # noqa: SIM115
            should_close = True
        else:
            should_close = False

        try:
            for atom in mapping:
                ai = atom + 1
                ai_name = mapping[atom][1]
                a_el = mapping[atom][2]
                ax = float(mapping[atom][4])
                ay = float(mapping[atom][5])
                az = float(mapping[atom][6])
                at_entry = [
                    "HETATM",
                    ai,
                    ai_name,
                    "",
                    residue_name,
                    "",
                    1,
                    "",
                    ax,
                    ay,
                    az,
                    0.0,
                    0.0,
                    a_el,
                    "",
                ]
                outfile.write(pdb_parse_out(at_entry) + "\n")

        finally:
            if should_close:
                outfile.close()

    def write_cofactor_plus_ff_files(self, ff: str):
        """Method for writing the .lib, .prm and .pdb files for the cofactor and the forcefield."""
        ff_lib, ff_prm = get_force_field_paths(ff)
        protein_lib_lines = Path(ff_lib).read_text().splitlines()
        protein_prm_lines = Path(ff_prm).read_text().splitlines()
        protein_prm_sections = parse_prm(protein_prm_lines)
        protein_prm_header = [line for line in protein_prm_lines[:15] if line.startswith("*")]

        prefixes = list("QWERTY")
        residues = ["CFA", "CFB", "CFC", "CFD", "CFE", "CFF"]

        if len(self.lig_names) > len(prefixes):
            raise ValueError(
                "More cofactors than prefixes available. Are you sure you have that many "
                "cofactors? If so, add extra prefixes & to the residues list."
            )

        lig_prm_contents = {}
        for name, prefix, res in zip(self.lig_names, prefixes, residues):
            lib_out = StringIO()
            self.write_lib_Q(name, outfile=lib_out, prefix=prefix, residue_name=res)
            lib_lines = lib_out.getvalue().split("\n")
            protein_lib_lines.extend(lib_lines)
            protein_lib_lines.append("*" + ("-" * 80))
            lib_out.close()

            prm_out = StringIO()
            self.write_prm_Q(name, outfile=prm_out, prefix=prefix)
            clean_output = []
            for line in prm_out.getvalue().split("\n"):
                if not line.strip():
                    continue
                if line.startswith("!"):
                    continue
                clean_output.append(line)
            sections = parse_prm(clean_output)
            lig_prm_contents[name] = sections
            prm_out.close()

            pdb_out = StringIO()
            self.write_PDB(name, outfile=pdb_out, residue_name=res)
            if prefix == prefixes[0]:
                cofactor = read_pdb_to_dataframe(pdb_out.getvalue().split("\n"))
            else:
                cofactor = append_pdb_to_another(
                    cofactor, read_pdb_to_dataframe(pdb_out.getvalue().split("\n"))
                )
            pdb_out.close()

        final_prm_contents = [*protein_prm_header]
        for header, _lines in protein_prm_sections.items():
            final_prm_contents.append(f"[{header}]")
            final_prm_contents.append(protein_prm_sections[header])

            if header != "options":
                final_prm_contents.append(f"! Cofactor {header} parameters")

            for name in self.lig_names:
                try:
                    cofactor_contents = lig_prm_contents[name][header]
                except KeyError:
                    logger.info(f'No "{header}" parameters found for cofactor {name}')
                    continue
                if cofactor_contents:
                    final_prm_contents.append(cofactor_contents)

            if header != "options":
                final_prm_contents.append(f"! End cofactor {header} parameters")
            final_prm_contents.append("")

        ff_label = Path(ff).stem if ("/" in str(ff) or "\\" in str(ff)) else str(ff)
        lib_out = self.out_dir / f"{ff_label}_plus_cofactor.lib"
        prm_out = self.out_dir / f"{ff_label}_plus_cofactor.prm"

        cofactors = ", ".join(f"{n} -> {r}" for n, r in zip(self.lig_names, residues))
        extra_prov = {"Protein FF": Path(ff).name, "Cofactors": cofactors}
        if not self.legacy_writer and self.lig_names:
            first_ps = self.param_sets.get(self.lig_names[0])
            if first_ps is not None and first_ps.provenance.offxml_sha256:
                extra_prov["OFFXML sha256"] = first_ps.provenance.offxml_sha256

        with open(lib_out, "w") as f:
            f.write(self._provenance("write_cofactor_plus_ff_files", **extra_prov))
            f.write("\n".join(protein_lib_lines))
        with open(prm_out, "w") as f:
            f.write(self._provenance("write_cofactor_plus_ff_files", **extra_prov))
            f.write("\n".join(final_prm_contents))
        write_dataframe_to_pdb(cofactor, self.out_dir / "all_cofactors.pdb")
