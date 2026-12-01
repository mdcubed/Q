"""Water-model and ion-parameter definitions for Q force fields."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Literal, Mapping

import numpy as np


@dataclass(frozen=True)
class IonParameters:
    """Force-field ion parameters for counter-ions and co-alchemical CWT swaps."""

    symbol: str
    q_name: str
    charge: float
    mass: float
    r_star: float | None = None
    eps: float | None = None
    avdw1: float | None = None
    avdw2: float | None = None
    bvdw1: float | None = None
    avdw3: float | None = None
    bvdw23: float | None = None

    def to_jc_dict(self) -> dict[str, Any]:
        """Return a Joung-Cheatham style parameter dictionary."""
        return {
            "r_star": self.r_star,
            "eps": self.eps,
            "mass": self.mass,
            "charge": self.charge,
            "q_name": self.q_name,
        }

    def to_opls_dict(self) -> dict[str, Any]:
        """Return an OPLS geometric LJ parameter dictionary."""
        return {
            "avdw1": self.avdw1,
            "avdw2": self.avdw2,
            "bvdw1": self.bvdw1,
            "avdw3": self.avdw3,
            "bvdw23": self.bvdw23,
            "mass": self.mass,
            "charge": self.charge,
            "q_name": self.q_name,
        }


@dataclass(frozen=True)
class WaterModel:
    """Rigid 3-site water model and companion ion parameter table."""

    id: str
    name: str
    resname: str
    atom_names: tuple[str, str, str]
    atom_types: tuple[str, str]
    q_O: float
    q_H: float
    r_OH: float
    r_HH: float
    angle_HOH: float
    lj_rule: Literal["arithmetic", "geometric"]
    o_lj: Mapping[str, float]
    h_lj: Mapping[str, float]
    k_bond: float = 1106.0
    k_angle: float = 200.0
    angle_HHO: float = 127.74
    dielectric: float = 80.0
    ions: Mapping[str, IonParameters] = field(default_factory=dict)

    @property
    def o_type(self) -> str:
        """Q force-field atom type name for water oxygen."""
        return self.atom_types[0]

    @property
    def h_type(self) -> str:
        """Q force-field atom type name for water hydrogen."""
        return self.atom_types[1]

    def hydrogen_positions(
        self,
        o_pos: np.ndarray | list[float] | tuple[float, float, float],
        direction: np.ndarray | list[float] | tuple[float, float, float],
        *,
        perp_axis: tuple[float, float, float] = (1.0, 0.0, 0.0),
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute H1 and H2 Cartesian positions from oxygen position and symmetry axis."""
        o_arr = np.asarray(o_pos, dtype=float)
        dir_arr = np.asarray(direction, dtype=float)
        norm = float(np.linalg.norm(dir_arr))
        if norm < 1e-12:
            raise ValueError("direction must be non-zero")
        z = dir_arr / norm
        half_angle = np.radians(self.angle_HOH / 2.0)
        perp = np.cross(z, np.asarray(perp_axis, dtype=float))
        if np.linalg.norm(perp) < 1e-6:
            perp = np.cross(z, np.array([0.0, 1.0, 0.0], dtype=float))
        x = perp / np.linalg.norm(perp)
        h1_pos = o_arr + self.r_OH * (z * np.cos(half_angle) + x * np.sin(half_angle))
        h2_pos = o_arr + self.r_OH * (z * np.cos(half_angle) - x * np.sin(half_angle))
        return h1_pos, h2_pos


# Joung & Cheatham (2008) J. Phys. Chem. B 112, 9020 TIP3P parameters (R* = Rmin/2 in A, eps in kcal/mol)
_TIP3P_JC_IONS: dict[str, IonParameters] = {
    "Na+": IonParameters(
        symbol="Na+",
        q_name="SOD",
        charge=1.0,
        mass=22.9900,
        r_star=1.3690,
        eps=0.0874393,
    ),
    "Cl-": IonParameters(
        symbol="Cl-",
        q_name="CHL",
        charge=-1.0,
        mass=35.4500,
        r_star=2.5130,
        eps=0.0355910,
    ),
}

# OPLS geometric LJ parameters matching geometric OPLS .prm files (Avdw, Bvdw in kcal/mol * A^n)
_TIP3P_OPLS_IONS: dict[str, IonParameters] = {
    "Na+": IonParameters(
        symbol="Na+",
        q_name="SOD",
        charge=1.0,
        mass=22.9898,
        avdw1=1036.9613,
        avdw2=1036.9613,
        bvdw1=6.8099,
        avdw3=733.2424,
        bvdw23=4.8153,
    ),
    "Cl-": IonParameters(
        symbol="Cl-",
        q_name="CLA",
        charge=-1.0,
        mass=35.4500,
        avdw1=7112.3885,
        avdw2=7112.3885,
        bvdw1=109.4806,
        avdw3=5029.2181,
        bvdw23=77.4145,
    ),
}

# Legacy OPLS library ion names (Na+, Cl-, K+) with OPLS geometric LJ fallback
_TIP3P_OPLS_OW_IONS: dict[str, IonParameters] = {
    "Na+": IonParameters(
        symbol="Na+",
        q_name="Na+",
        charge=1.0,
        mass=22.9898,
        avdw1=1036.9613,
        avdw2=1036.9613,
        bvdw1=6.8099,
        avdw3=733.2424,
        bvdw23=4.8153,
    ),
    "Cl-": IonParameters(
        symbol="Cl-",
        q_name="Cl-",
        charge=-1.0,
        mass=35.4500,
        avdw1=7112.3885,
        avdw2=7112.3885,
        bvdw1=109.4806,
        avdw3=5029.2181,
        bvdw23=77.4145,
    ),
}

_TIP3P_CHARMM_IONS: dict[str, IonParameters] = {
    "Na+": IonParameters(
        symbol="Na+",
        q_name="SOD",
        charge=1.0,
        mass=22.9900,
        r_star=1.5320,
        eps=0.1000,
    ),
    "Cl-": IonParameters(
        symbol="Cl-",
        q_name="CLA",
        charge=-1.0,
        mass=35.4500,
    ),
}

TIP3P_JC = WaterModel(
    id="TIP3P_JC",
    name="TIP3P",
    resname="HOH",
    atom_names=("O", "H1", "H2"),
    atom_types=("OW", "HW"),
    q_O=-0.834,
    q_H=0.417,
    r_OH=0.9572,
    r_HH=1.5136,
    angle_HOH=104.52,
    lj_rule="arithmetic",
    o_lj={"r_star": 1.7683, "eps": 0.1520, "mass": 16.0000},
    h_lj={"r_star": 0.0, "eps": 0.0, "mass": 1.0080},
    k_bond=1106.0,
    k_angle=200.0,
    angle_HHO=127.74,
    dielectric=80.0,
    ions=_TIP3P_JC_IONS,
)

TIP3P_OPLS = WaterModel(
    id="TIP3P_OPLS",
    name="TIP3P",
    resname="HOH",
    atom_names=("O", "H1", "H2"),
    atom_types=("OT", "HT"),
    q_O=-0.834,
    q_H=0.417,
    r_OH=0.9572,
    r_HH=1.5136,
    angle_HOH=104.52,
    lj_rule="geometric",
    o_lj={
        "avdw1": 762.89,
        "avdw2": 762.89,
        "bvdw1": 24.39,
        "avdw3": 539.45,
        "bvdw23": 17.25,
        "mass": 15.9994,
    },
    h_lj={
        "avdw1": 0.0,
        "avdw2": 0.0,
        "bvdw1": 0.0,
        "avdw3": 0.0,
        "bvdw23": 0.0,
        "mass": 1.0080,
    },
    k_bond=1106.0,
    k_angle=200.0,
    angle_HHO=127.74,
    dielectric=80.0,
    ions=_TIP3P_OPLS_IONS,
)

TIP3P_OPLS_OW = WaterModel(
    id="TIP3P_OPLS_OW",
    name="TIP3P",
    resname="HOH",
    atom_names=("O", "H1", "H2"),
    atom_types=("OW", "HW"),
    q_O=-0.834,
    q_H=0.417,
    r_OH=0.9572,
    r_HH=1.5136,
    angle_HOH=104.52,
    lj_rule="geometric",
    o_lj={
        "avdw1": 762.89,
        "avdw2": 762.89,
        "bvdw1": 24.39,
        "avdw3": 539.45,
        "bvdw23": 17.25,
        "mass": 16.0000,
    },
    h_lj={
        "avdw1": 0.0,
        "avdw2": 0.0,
        "bvdw1": 0.0,
        "avdw3": 0.0,
        "bvdw23": 0.0,
        "mass": 1.0080,
    },
    k_bond=1106.0,
    k_angle=200.0,
    angle_HHO=127.74,
    dielectric=80.0,
    ions=_TIP3P_OPLS_OW_IONS,
)

TIP3P_CHARMM = WaterModel(
    id="TIP3P_CHARMM",
    name="TIPS3P",
    resname="HOH",
    atom_names=("O", "H1", "H2"),
    atom_types=("OT", "HT"),
    q_O=-0.834,
    q_H=0.417,
    r_OH=0.9572,
    r_HH=1.514,
    angle_HOH=104.52,
    lj_rule="arithmetic",
    o_lj={"r_star": 1.7682, "eps": 0.1521, "mass": 15.9990},
    h_lj={"r_star": 0.2245, "eps": 0.0460, "mass": 1.0080},
    k_bond=900.0,
    k_angle=110.0,
    angle_HHO=127.74,
    dielectric=80.0,
    ions=_TIP3P_CHARMM_IONS,
)

# OPC3 (Izadi, Anandakrishnan, Onufriev, J. Phys. Chem. Lett. 2014, 5, 3863) and
# Sengupta et al. (JCIM 2021, 61, 869) ionslm_126_opc3 monovalent ions from
# openff-3.0.0-rc1.offxml (verified by scripts/build_opc3_fragments.py --check).
_OPC3_IONS: dict[str, IonParameters] = {
    "Li+": IonParameters(
        symbol="Li+",
        q_name="LIT",
        charge=1.0,
        mass=6.941200,
        r_star=1.270000,
        eps=0.00325650,
    ),
    "Na+": IonParameters(
        symbol="Na+",
        q_name="SOD",
        charge=1.0,
        mass=22.989769,
        r_star=1.469000,
        eps=0.03012160,
    ),
    "K+": IonParameters(
        symbol="K+",
        q_name="POT",
        charge=1.0,
        mass=39.098310,
        r_star=1.703000,
        eps=0.14021803,
    ),
    "Rb+": IonParameters(
        symbol="Rb+",
        q_name="RUB",
        charge=1.0,
        mass=85.467830,
        r_star=1.800000,
        eps=0.21312875,
    ),
    "Cs+": IonParameters(
        symbol="Cs+",
        q_name="CES",
        charge=1.0,
        mass=132.905452,
        r_star=1.965000,
        eps=0.35762995,
    ),
    "F-": IonParameters(
        symbol="F-",
        q_name="FLU",
        charge=-1.0,
        mass=18.998403,
        r_star=1.818000,
        eps=0.22795460,
    ),
    "Cl-": IonParameters(
        symbol="Cl-",
        q_name="CHL",
        charge=-1.0,
        mass=35.453200,
        r_star=2.306000,
        eps=0.64226672,
    ),
    "Br-": IonParameters(
        symbol="Br-",
        q_name="BRM",
        charge=-1.0,
        mass=79.904100,
        r_star=2.501000,
        eps=0.76074098,
    ),
    "I-": IonParameters(
        symbol="I-",
        q_name="IOD",
        charge=-1.0,
        mass=126.904473,
        r_star=2.780000,
        eps=0.87175814,
    ),
}

_OPC3_R_OH = 0.978882
_OPC3_R_HH = 1.598507
_OPC3_ANGLE_HOH = math.degrees(2.0 * math.asin(_OPC3_R_HH / (2.0 * _OPC3_R_OH)))

OPC3 = WaterModel(
    id="OPC3",
    name="OPC3",
    resname="HOH",
    atom_names=("O", "H1", "H2"),
    atom_types=("OW", "HW"),
    q_O=-0.89517,
    q_H=0.447585,
    r_OH=_OPC3_R_OH,
    r_HH=_OPC3_R_HH,
    angle_HOH=_OPC3_ANGLE_HOH,
    lj_rule="arithmetic",
    o_lj={"r_star": 1.781499, "eps": 0.163406, "mass": 15.99943},
    h_lj={"r_star": 0.0, "eps": 0.0, "mass": 1.007947},
    k_bond=1106.0,
    k_angle=200.0,
    angle_HHO=(180.0 - _OPC3_ANGLE_HOH) / 2.0,
    dielectric=78.4,
    ions=_OPC3_IONS,
)

WATER_MODELS: dict[str, WaterModel] = {
    "TIP3P": TIP3P_JC,
    "TIP3P_JC": TIP3P_JC,
    "TIP3P_OPLS": TIP3P_OPLS,
    "TIP3P_OPLS_OW": TIP3P_OPLS_OW,
    "TIP3P_CHARMM": TIP3P_CHARMM,
    "OPC3": OPC3,
}


def get_water_model(name: str) -> WaterModel:
    """Look up a registered :class:`WaterModel` by id or canonical name."""
    if name in WATER_MODELS:
        return WATER_MODELS[name]
    upper = name.upper()
    for key, model in WATER_MODELS.items():
        if key.upper() == upper:
            return model
    raise KeyError(f"Unknown water model {name!r}; available: {sorted(WATER_MODELS)}")


def list_water_models() -> tuple[str, ...]:
    """Return canonical registered water-model identifiers."""
    return ("TIP3P_JC", "TIP3P_OPLS", "TIP3P_OPLS_OW", "TIP3P_CHARMM", "OPC3")


__all__ = [
    "IonParameters",
    "WaterModel",
    "TIP3P_JC",
    "TIP3P_OPLS",
    "TIP3P_OPLS_OW",
    "TIP3P_CHARMM",
    "OPC3",
    "WATER_MODELS",
    "get_water_model",
    "list_water_models",
]
