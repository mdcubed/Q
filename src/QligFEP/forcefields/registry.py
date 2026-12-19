"""Force-field registry for QligFEP, QresFEP, QABFE, and Q6 preparation tools."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Mapping

from ..settings.settings import CONFIGS

_DEFAULT_DUMMY_TYPE: tuple[str, ...] = ("DUM", "0.0000", "0.0000", "0.0000", "0.0000", "1.0080")


def parse_prm_options_file(prm_path: str | Path) -> dict[str, str]:
    """Parse the ``[options]`` section of a Q force-field ``.prm`` file."""
    options: dict[str, str] = {}
    section: str | None = None
    with open(prm_path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            stripped = line.strip()
            section_match = re.match(r"^\[([^]]+)\]", stripped)
            if section_match:
                section = section_match.group(1).lower()
                continue
            if section != "options" or not stripped or stripped.startswith(("!", "*", "#")):
                continue
            parts = stripped.split("!", 1)[0].split()
            if len(parts) >= 2:
                options[parts[0].lower()] = parts[1].lower()
    return options


def _inspect_custom_lib(lib_path: Path) -> tuple[tuple[str, str] | None, set[str]]:
    """Inspect a custom ``.lib`` file for HOH water atom types and residue names."""
    water_types: list[str] = []
    residues: set[str] = set()
    current_res: str | None = None
    section: str | None = None
    try:
        text = lib_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None, residues

    for raw in text.splitlines():
        line = raw.strip()
        m = re.match(r"^\{([^}]+)\}", line)
        if m:
            current_res = m.group(1)
            residues.add(current_res)
            section = None
            continue
        if current_res is None:
            continue
        sec = re.match(r"^\[([^]]+)\]", line)
        if sec:
            section = sec.group(1).lower()
            continue
        if not line or line.startswith("*"):
            continue
        content = line.split("!", 1)[0].strip()
        if not content:
            continue
        if current_res == "HOH" and section == "atoms":
            parts = content.split()
            if len(parts) >= 3:
                water_types.append(parts[2])
    if len(water_types) >= 2:
        return (water_types[0], water_types[1]), residues
    return None, residues


@dataclass(frozen=True)
class ForceFieldSpec:
    """Metadata and conventions for a Q-compatible force field."""

    id: str = ""
    lib: Path | None = None
    prm: Path | None = None
    water_model: str = ""
    ion_names: Mapping[str, str] = field(default_factory=dict)
    ligand_offxml: str | None = None
    charge_method: str = "offxml"
    vdw_rule: Literal["arithmetic", "geometric"] = "arithmetic"
    ligand2_type_rule: Literal["prefix_X", "renumber"] = "prefix_X"
    supports: frozenset[str] = frozenset({"qligfep", "qabfe"})
    qresfep_caps: Mapping[str, tuple[str, Mapping[str, str]]] = field(default_factory=dict)
    dummy_type: tuple[str, ...] = _DEFAULT_DUMMY_TYPE
    legacy: bool = False
    status: Literal["production", "candidate", "legacy", "custom"] = "production"
    custom: bool = False
    supports_dna: bool = False
    supports_popc: bool = False
    switch_atoms: bool = False
    scale_14: float = 0.8333
    coulomb_constant: float = 332.0
    prm_options: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.lib is not None and not isinstance(self.lib, Path):
            object.__setattr__(self, "lib", Path(self.lib))
        if self.prm is not None and not isinstance(self.prm, Path):
            object.__setattr__(self, "prm", Path(self.prm))

        if not self.custom:
            return

        if self.prm is None and self.lib is not None:
            object.__setattr__(self, "prm", self.lib.with_suffix(".prm"))
        if self.lib is None and self.prm is not None:
            object.__setattr__(self, "lib", self.prm.with_suffix(".lib"))
        if not self.id and self.prm is not None:
            object.__setattr__(self, "id", self.prm.stem)

        options = dict(self.prm_options)
        if not options and self.prm is not None and self.prm.is_file():
            options = parse_prm_options_file(self.prm)
            object.__setattr__(self, "prm_options", options)

        raw_rule = options.get("vdw_rule", "").lower()
        if raw_rule in ("arithmetic", "geometric"):
            vdw_rule: Literal["arithmetic", "geometric"] = raw_rule  # type: ignore[assignment]
        elif options.get("type", "").lower() == "amber" or options.get("force_field", "").lower() == "charmm":
            vdw_rule = "arithmetic"
        else:
            vdw_rule = "geometric"
        object.__setattr__(self, "vdw_rule", vdw_rule)

        if "scale_14" in options:
            try:
                object.__setattr__(self, "scale_14", float(options["scale_14"]))
            except ValueError:
                pass
        else:
            object.__setattr__(self, "scale_14", 0.8333 if vdw_rule == "arithmetic" else 0.5)

        if "coulomb_constant" in options:
            try:
                object.__setattr__(self, "coulomb_constant", float(options["coulomb_constant"]))
            except ValueError:
                pass

        if "switch_atoms" in options:
            object.__setattr__(self, "switch_atoms", options["switch_atoms"].lower() == "on")
        else:
            object.__setattr__(self, "switch_atoms", vdw_rule == "geometric")

        object.__setattr__(
            self,
            "ligand2_type_rule",
            "prefix_X" if vdw_rule == "arithmetic" else "renumber",
        )

        water_types, residues = (
            _inspect_custom_lib(self.lib) if self.lib is not None and self.lib.is_file() else (None, set())
        )
        if not self.water_model:
            if vdw_rule == "arithmetic":
                if water_types == ("OT", "HT") or options.get("force_field", "").lower() == "charmm":
                    inferred_wm = "TIP3P_CHARMM"
                else:
                    inferred_wm = "TIP3P_JC"
            else:
                if water_types == ("OW", "HW"):
                    inferred_wm = "TIP3P_OPLS_OW"
                else:
                    inferred_wm = "TIP3P_OPLS"
            object.__setattr__(self, "water_model", inferred_wm)

        if not self.ion_names:
            inferred_ions: dict[str, str] = {}
            if "SOD" in residues:
                inferred_ions["Na+"] = "SOD"
            elif "Na+" in residues:
                inferred_ions["Na+"] = "Na+"
            else:
                inferred_ions["Na+"] = "SOD"

            if "CHL" in residues:
                inferred_ions["Cl-"] = "CHL"
            elif "CLA" in residues:
                inferred_ions["Cl-"] = "CLA"
            elif "Cl-" in residues:
                inferred_ions["Cl-"] = "Cl-"
            else:
                inferred_ions["Cl-"] = "CHL" if vdw_rule == "arithmetic" else "CLA"

            if "MAG" in residues:
                inferred_ions["Mg2+"] = "MAG"
            elif "MG" in residues:
                inferred_ions["Mg2+"] = "MG"
            if "ZIN" in residues:
                inferred_ions["Zn2+"] = "ZIN"
            elif "ZN" in residues:
                inferred_ions["Zn2+"] = "ZN"
            if "CAL" in residues:
                inferred_ions["Ca2+"] = "CAL"
            if "K" in residues:
                inferred_ions["K+"] = "K"
            elif "K+" in residues:
                inferred_ions["K+"] = "K+"
            object.__setattr__(self, "ion_names", inferred_ions)

        if residues:
            object.__setattr__(self, "supports_popc", "POP" in residues)
            object.__setattr__(self, "supports_dna", {"DA", "DC", "DG", "DT"}.issubset(residues))

        if self.status == "production":
            object.__setattr__(self, "status", "custom")


def _ff_dir() -> Path:
    return Path(CONFIGS["FF_DIR"])


def _build_builtin_specs() -> dict[str, ForceFieldSpec]:
    ff_dir = _ff_dir()
    return {
        "AMBER14sb": ForceFieldSpec(
            id="AMBER14sb",
            lib=ff_dir / "AMBER14sb.lib",
            prm=ff_dir / "AMBER14sb.prm",
            water_model="TIP3P_JC",
            ion_names={
                "Na+": "SOD",
                "Cl-": "CHL",
                "Mg2+": "MAG",
                "Zn2+": "ZIN",
                "Ca2+": "CAL",
            },
            ligand_offxml=None,
            charge_method="offxml",
            vdw_rule="arithmetic",
            ligand2_type_rule="prefix_X",
            supports=frozenset({"qligfep", "qresfep", "qabfe", "membrane", "dna"}),
            qresfep_caps={
                "ACE": ("ACE", {"HH31": "H1", "HH32": "H2", "HH33": "H3"}),
                "NMA": ("NME", {"CA": "C", "HA1": "H1", "HA2": "H2", "HA3": "H3"}),
            },
            dummy_type=_DEFAULT_DUMMY_TYPE,
            legacy=False,
            status="production",
            supports_dna=True,
            supports_popc=True,
            switch_atoms=False,
            scale_14=0.8333,
            coulomb_constant=332.0,
        ),
        "OFF230_ff14SB": ForceFieldSpec(
            id="OFF230_ff14SB",
            lib=ff_dir / "OFF230_ff14SB.lib",
            prm=ff_dir / "OFF230_ff14SB.prm",
            water_model="TIP3P",
            ion_names={
                "Na+": "SOD",
                "Cl-": "CHL",
                "Mg2+": "MAG",
                "Zn2+": "ZIN",
                "Ca2+": "CAL",
            },
            ligand_offxml="openff_unconstrained-2.3.0.offxml",
            charge_method="offxml",
            vdw_rule="arithmetic",
            ligand2_type_rule="prefix_X",
            supports=frozenset({"qligfep", "qresfep", "qabfe", "membrane"}),
            qresfep_caps={
                "ACE": ("ACE", {"HH31": "H1", "HH32": "H2", "HH33": "H3"}),
                "NMA": ("NME", {"CA": "C", "HA1": "H1", "HA2": "H2", "HA3": "H3"}),
            },
            dummy_type=_DEFAULT_DUMMY_TYPE,
            legacy=False,
            status="production",
            supports_dna=True,
            supports_popc=True,
            switch_atoms=False,
            scale_14=0.833333,
            coulomb_constant=332.0637,
        ),
        "OFF300rc1": ForceFieldSpec(
            id="OFF300rc1",
            lib=ff_dir / "OFF300rc1.lib",
            prm=ff_dir / "OFF300rc1.prm",
            water_model="OPC3",
            ion_names={
                "Li+": "LIT",
                "Na+": "SOD",
                "K+": "POT",
                "Rb+": "RUB",
                "Cs+": "CES",
                "F-": "FLU",
                "Cl-": "CHL",
                "Br-": "BRM",
                "I-": "IOD",
                "Mg2+": "MAG",
                "Ca2+": "CAL",
                "Zn2+": "ZIN",
            },
            ligand_offxml="openff_unconstrained-3.0.0-rc1.offxml",
            charge_method="offxml",
            vdw_rule="arithmetic",
            ligand2_type_rule="prefix_X",
            supports=frozenset({"qligfep", "qresfep", "qabfe", "membrane"}),
            qresfep_caps={
                "ACE": ("ACE", {"HH31": "H1", "HH32": "H2", "HH33": "H3"}),
                "NMA": ("NME", {"CA": "C", "HA1": "H1", "HA2": "H2", "HA3": "H3"}),
            },
            dummy_type=_DEFAULT_DUMMY_TYPE,
            legacy=False,
            status="candidate",
            supports_dna=False,
            supports_popc=True,
            switch_atoms=False,
            scale_14=0.833333,
            coulomb_constant=332.0637,
        ),
        "OPLS2015": ForceFieldSpec(
            id="OPLS2015",
            lib=ff_dir / "OPLS2015.lib",
            prm=ff_dir / "OPLS2015.prm",
            water_model="TIP3P_OPLS",
            ion_names={"Na+": "SOD", "Cl-": "CLA", "Zn2+": "ZN"},
            ligand_offxml=None,
            charge_method="offxml",
            vdw_rule="geometric",
            ligand2_type_rule="renumber",
            supports=frozenset({"qligfep", "qabfe", "qlie"}),
            legacy=False,
            status="production",
            switch_atoms=True,
            scale_14=0.5,
            coulomb_constant=332.0716,
        ),
        "OPLS2005": ForceFieldSpec(
            id="OPLS2005",
            lib=ff_dir / "OPLS2005.lib",
            prm=ff_dir / "OPLS2005.prm",
            water_model="TIP3P_OPLS_OW",
            ion_names={"Na+": "Na+", "Cl-": "Cl-", "K+": "K+", "Ca2+": "CAL"},
            ligand_offxml=None,
            charge_method="offxml",
            vdw_rule="geometric",
            ligand2_type_rule="renumber",
            supports=frozenset({"qligfep", "qabfe", "qlie"}),
            legacy=False,
            status="production",
            switch_atoms=True,
            scale_14=0.5,
            coulomb_constant=332.0716,
        ),
        "OPLSAAM": ForceFieldSpec(
            id="OPLSAAM",
            lib=ff_dir / "OPLSAAM.lib",
            prm=ff_dir / "OPLSAAM.prm",
            water_model="TIP3P_OPLS",
            ion_names={"Na+": "SOD", "Cl-": "CLA", "Zn2+": "ZN"},
            ligand_offxml=None,
            charge_method="offxml",
            vdw_rule="geometric",
            ligand2_type_rule="renumber",
            supports=frozenset({"qligfep", "qresfep", "qabfe"}),
            qresfep_caps={},
            dummy_type=_DEFAULT_DUMMY_TYPE,
            legacy=False,
            status="production",
            switch_atoms=True,
            scale_14=0.5,
            coulomb_constant=332.0716,
        ),
        "CHARMM36": ForceFieldSpec(
            id="CHARMM36",
            lib=ff_dir / "CHARMM36.lib",
            prm=ff_dir / "CHARMM36.prm",
            water_model="TIP3P_CHARMM",
            ion_names={"Na+": "SOD", "Cl-": "CLA", "K+": "K", "Mg2+": "MG", "Zn2+": "ZN"},
            ligand_offxml=None,
            charge_method="offxml",
            vdw_rule="arithmetic",
            ligand2_type_rule="prefix_X",
            supports=frozenset({"qligfep", "qabfe"}),
            legacy=False,
            status="production",
            switch_atoms=False,
            scale_14=1.0,
            coulomb_constant=332.0716,
        ),
    }


FORCEFIELDS: dict[str, ForceFieldSpec] = _build_builtin_specs()

_WORKFLOW_DEFAULTS: dict[str, str] = {
    "qligfep": "AMBER14sb",
    "qprep": "AMBER14sb",
    "qparams": "AMBER14sb",
    "qabfe": "AMBER14sb",
    "qresfep": "OPLSAAM",
    "qlie": "OPLS2015",
    "membrane": "AMBER14sb",
    "dna": "AMBER14sb",
}


def is_registered_forcefield(force_field: str | Path) -> bool:
    """Return True if ``force_field`` names a built-in force field in the registry."""
    return isinstance(force_field, str) and force_field in FORCEFIELDS


def get_forcefield(force_field: str | Path) -> ForceFieldSpec:
    """Return the :class:`ForceFieldSpec` for a registered name or custom ``.lib``/``.prm`` path."""
    if is_registered_forcefield(force_field):
        spec = FORCEFIELDS[force_field]  # type: ignore[index]
        ff_dir = _ff_dir()
        expected_lib = ff_dir / f"{spec.id}.lib"
        if spec.lib != expected_lib:
            from dataclasses import replace

            spec = replace(spec, lib=expected_lib, prm=ff_dir / f"{spec.id}.prm")
        return spec

    ff_path_obj = Path(force_field)
    for ext in (".lib", ".prm"):
        if not ff_path_obj.with_suffix(ext).exists():
            raise FileNotFoundError(f"Could not find the {ext} file for the force field: {ff_path_obj}")

    lib_file = ff_path_obj.with_suffix(".lib").resolve().absolute()
    prm_file = ff_path_obj.with_suffix(".prm").resolve().absolute()
    return ForceFieldSpec(
        id=ff_path_obj.stem,
        lib=lib_file,
        prm=prm_file,
        custom=True,
    )


def list_forcefields(
    supports: str | None = None,
    *,
    include_legacy: bool = True,
) -> tuple[str, ...]:
    """Return registered force-field IDs, optionally filtered by workflow support."""
    names: list[str] = []
    for ff_id, spec in FORCEFIELDS.items():
        if not include_legacy and spec.legacy:
            continue
        if supports is not None and supports not in spec.supports:
            continue
        names.append(ff_id)

    preferred = _WORKFLOW_DEFAULTS.get(supports) if supports is not None else None
    if preferred and preferred in names:
        names.remove(preferred)
        names.insert(0, preferred)
    return tuple(names)


def default_forcefield(workflow: str = "qligfep") -> str:
    """Return the default registered force-field ID for ``workflow``."""
    key = workflow.strip().lower()
    if key in _WORKFLOW_DEFAULTS:
        return _WORKFLOW_DEFAULTS[key]
    raise KeyError(f"Unknown workflow {workflow!r}; expected one of {sorted(_WORKFLOW_DEFAULTS)}")


__all__ = [
    "ForceFieldSpec",
    "FORCEFIELDS",
    "parse_prm_options_file",
    "is_registered_forcefield",
    "get_forcefield",
    "list_forcefields",
    "default_forcefield",
]
