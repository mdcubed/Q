"""Named protocol settings for residue FEP."""

from .forcefields.registry import default_forcefield

DEFAULT_PRODUCTION_STEPS = 10_000

MANUSCRIPT_SEEDS = (
    971,
    2856,
    8253,
    1405,
    5342,
    7486,
    5374,
    1123,
    8397,
    8884,
)

MANUSCRIPT_SETTINGS = {
    "force_field": default_forcefield("qresfep"),
    "tripeptide_flanks": "A",
    "windows": 50,
    "sampling": "exponential",
    "start": "1",
    "timestep": "2fs",
    "temperature": "298",
    "replicates": len(MANUSCRIPT_SEEDS),
    "eq5_steps": 2_500_000,
    "production_steps": DEFAULT_PRODUCTION_STEPS,
    "separate_scaling": "off",
    "random_state": None,
    "seeds": MANUSCRIPT_SEEDS,
}

MANUSCRIPT_PREPARATION_SETTINGS = {
    "radius": 25.0,
    "center": None,
    "neutralization_offset": 3.0,
    "legs": ("protein", "tripeptide"),
}


RESFEP_PROTOCOLS = ("qresfep2", "manuscript", "custom")

QRESFEP2_SETTINGS = {
    "windows": 50,
    "sampling": "sigmoidal",
    "tripeptide_flanks": "Z",
    "production_steps": DEFAULT_PRODUCTION_STEPS,
}


def apply_qresfep2_settings(namespace: object) -> None:
    """Apply QresFEP-2 sampling defaults (50 sigmoidal windows, -t Z, 10k steps/window).

    Preserves user-selected timestep (2fs/3fs/4fs), HMR, thermostat, and force field.
    """
    for name, value in QRESFEP2_SETTINGS.items():
        if name == "tripeptide_flanks":
            if hasattr(namespace, "tripeptide"):
                setattr(namespace, "tripeptide", value)
            if hasattr(namespace, "tripeptide_flanks"):
                setattr(namespace, "tripeptide_flanks", value)
        else:
            setattr(namespace, name, value)


def apply_manuscript_settings(namespace: object, *, include_preparation: bool = False) -> None:
    """Apply the manuscript protocol to a parsed CLI namespace."""
    settings = MANUSCRIPT_SETTINGS
    if include_preparation:
        settings = {**settings, **MANUSCRIPT_PREPARATION_SETTINGS}

    for name, value in settings.items():
        val = list(value) if isinstance(value, tuple) else value
        if name == "force_field" and hasattr(namespace, "ff") and not hasattr(namespace, "force_field"):
            setattr(namespace, "ff", val)
        elif name == "tripeptide_flanks":
            if hasattr(namespace, "tripeptide"):
                setattr(namespace, "tripeptide", val)
            if hasattr(namespace, "tripeptide_flanks"):
                setattr(namespace, "tripeptide_flanks", val)
        else:
            setattr(namespace, name, val)


def apply_protocol(
    namespace: object,
    protocol: str,
    *,
    include_preparation: bool = False,
) -> None:
    """Apply a named QresFEP protocol preset (``qresfep2``, ``manuscript``, ``custom``)."""
    mode = str(protocol).strip().lower()
    if mode not in RESFEP_PROTOCOLS:
        raise ValueError(f"Unsupported QresFEP protocol {protocol!r}; expected {', '.join(RESFEP_PROTOCOLS)}")
    if mode == "qresfep2":
        apply_qresfep2_settings(namespace)
    elif mode == "manuscript":
        apply_manuscript_settings(namespace, include_preparation=include_preparation)
