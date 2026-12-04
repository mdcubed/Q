"""Tests for Track F5: P5 IMERGE-FEP intermediate design, konnektor --imerge, and qligfep_setup bridging."""

from __future__ import annotations

import importlib
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from QligFEP.restraints.intermediates import (
    _trim_states_for_branch,
    bridge_low_similarity_edges,
    compute_pair_similarity,
    design_imerge_intermediates,
    harmonic_mean_similarity,
    parse_intermediates_smi,
    write_intermediates_smi,
)


EXPECTED_GUI_KEYS = {
    "name",
    "smiles",
    "sim_to_a",
    "sim_to_b",
    "mcs_to_a",
    "mcs_to_b",
    "direct_sim",
    "min_leg_sim",
    "harmonic_score",
    "sim_gain",
    "formal_charge",
    "n_heavy_atoms",
    "rationale",
    "grade",
}


class TestImergeCoreAlgorithm:
    def test_schema_dedup_sorting_and_pruning(self):
        # 2-site biphenyl/ether pair with low direct similarity
        smi_a = "COc1ccc(C(=O)N)cc1"
        smi_b = "FC(F)(F)c1ccc(C(=O)Nc2ccccc2)cc1"
        cands = design_imerge_intermediates(
            smi_a, smi_b, name_a="ligA", name_b="ligB", max_candidates=4
        )
        assert len(cands) >= 1
        seen = set()
        prev_min_leg = float("inf")
        for c in cands:
            assert EXPECTED_GUI_KEYS.issubset(c.keys())
            assert c["min_leg_sim"] > c["direct_sim"]
            assert c["sim_gain"] == pytest.approx(round(c["min_leg_sim"] - c["direct_sim"], 4))
            assert c["harmonic_score"] == pytest.approx(
                harmonic_mean_similarity(c["sim_to_a"], c["sim_to_b"])
            )
            assert c["smiles"] not in seen
            seen.add(c["smiles"])
            assert c["min_leg_sim"] <= prev_min_leg + 1e-6
            prev_min_leg = c["min_leg_sim"]
            assert Chem.MolFromSmiles(c["smiles"]) is not None

    def test_identical_and_invalid_smiles_return_empty(self):
        assert design_imerge_intermediates("c1ccccc1C", "Cc1ccccc1") == []
        assert design_imerge_intermediates("not_a_smiles", "c1ccccc1") == []
        assert design_imerge_intermediates("c1ccccc1", "") == []

    def test_fused_ring_protection(self):
        # Indole-acetamide vs benzene-ethyl-sulfonyl: fused indole ring must stay intact (never cleaved open)
        smi_a = "O=C(N)Cc1c[nH]c2ccccc12"
        smi_b = "CS(=O)(=O)c1ccc(CC)cc1"
        mol_a = Chem.MolFromSmiles(smi_a)
        indole_ring_atoms = {
            a.GetIdx() for a in mol_a.GetAtoms() if a.IsInRing()
        }
        # Trimming the indole substituent relative to an arbitrary external attachment must keep
        # fused ring atoms all-or-nothing.
        states = _trim_states_for_branch(mol_a, 0, set(range(1, mol_a.GetNumAtoms())))
        for state in states:
            present = state & indole_ring_atoms
            assert len(present) in (0, len(indole_ring_atoms)), (
                f"Fused indole ring partially split in trim state: {present}"
            )

        cands = design_imerge_intermediates(
            "c1ccccc1-c2ccc3[nH]ccc3c2",  # phenyl-indole
            "c1ccccc1",  # benzene
            prune_no_gain=False,
        )
        for c in cands:
            mol = Chem.MolFromSmiles(c["smiles"])
            assert mol is not None
            # Every ring atom in candidate must still reside in a closed aromatic/aliphatic ring
            for atom in mol.GetAtoms():
                if atom.GetIsAromatic():
                    assert atom.IsInRing()

    def test_chiral_center_preserved_on_core_and_substituent(self):
        # Shared chiral core with divergent distal R-groups
        smi_a = "C[C@H](O)c1ccc(OC)cc1"
        smi_b = "C[C@H](O)c1ccc(CC(F)(F)F)cc1"
        cands = design_imerge_intermediates(smi_a, smi_b, max_candidates=4, prune_no_gain=False)
        assert cands
        for c in cands:
            mol = Chem.MolFromSmiles(c["smiles"])
            assert mol is not None
            chiral = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
            # The chiral center has distinct neighbors in all non-symmetric intermediates
            if chiral:
                assert all(cfg != "?" for _, cfg in chiral), f"Lost chiral label in {c['smiles']}"

        # Explicit check: chiral substituent grafted onto achiral core preserves CIP config
        smi_p1 = "Fc1ccccc1"
        smi_p2 = "c1ccc([C@@H](C)CF)cc1Cl"
        cands2 = design_imerge_intermediates(smi_p1, smi_p2, max_candidates=10, prune_no_gain=False)
        chiral_cands = [
            c for c in cands2
            if Chem.FindMolChiralCenters(Chem.MolFromSmiles(c["smiles"]), includeUnassigned=True)
        ]
        assert chiral_cands, "Expected chiral hybrid intermediate from chiral substituent"
        for c in chiral_cands:
            centers = Chem.FindMolChiralCenters(Chem.MolFromSmiles(c["smiles"]), includeUnassigned=True)
            assert all(cfg in ("R", "S") for _, cfg in centers), f"Unassigned chirality in {c['smiles']}"

    def test_ez_double_bond_preserved(self):
        # E-stilbene derivative with differing substituent on distal phenyl ring
        smi_a = "COc1ccc(/C=C/c2ccccc2)cc1"
        smi_b = "FC(F)(F)c1ccc(/C=C/c2cccc(Cl)c2)cc1"
        cands = design_imerge_intermediates(smi_a, smi_b, max_candidates=6)
        assert cands
        # At least the top multi-site cross-hybrids keep the E double bond explicitly
        e_preserved = [
            c for c in cands
            if "/" in c["smiles"] or "\\" in c["smiles"]
        ]
        assert e_preserved, f"Expected E/Z geometry preserved in candidates: {[c['smiles'] for c in cands]}"
        for c in e_preserved:
            mol = Chem.MolFromSmiles(c["smiles"])
            double_stereos = [
                b.GetStereo()
                for b in mol.GetBonds()
                if b.GetBondType() == Chem.BondType.DOUBLE and not b.IsInRing()
            ]
            assert Chem.BondStereo.STEREOE in double_stereos

    def test_multi_site_substituent_recombination(self):
        # Core: benzene differing at two para/meta sites:
        # A has (-OCH3, -CH2CH2CH3); B has (-OCF3, -C(=O)N)
        smi_a = "COc1ccc(CCC)cc1"
        smi_b = "FC(F)(F)Oc1ccc(C(=O)N)cc1"
        cands = design_imerge_intermediates(smi_a, smi_b, max_candidates=8)
        cand_smiles = {c["smiles"] for c in cands}

        # Hybrid 1: A's OCH3 at site 1 + B's amide at site 2 -> COc1ccc(C(=O)N)cc1
        hybrid_ab = Chem.MolToSmiles(Chem.MolFromSmiles("COc1ccc(C(=O)N)cc1"), isomericSmiles=True)
        # Hybrid 2: B's OCF3 at site 1 + A's propyl at site 2 -> CCCc1ccc(OC(F)(F)F)cc1
        hybrid_ba = Chem.MolToSmiles(Chem.MolFromSmiles("CCCc1ccc(OC(F)(F)F)cc1"), isomericSmiles=True)
        assert hybrid_ab in cand_smiles or hybrid_ba in cand_smiles, (
            f"Expected multi-site hybrid in {cand_smiles}"
        )


class TestIntermediatesSmiAndNetworkBridging:
    def test_smi_roundtrip_two_and_four_columns(self, tmp_path):
        smi_file = tmp_path / "intermediates.smi"
        write_intermediates_smi(
            [
                {"smiles": "COc1ccccc1", "name": "INT_A_B", "parent_a": "ligA", "parent_b": "ligB"},
                {"smiles": "Cc1ccccc1", "name": "INT_MANUAL"},
            ],
            smi_file,
        )
        parsed = parse_intermediates_smi(smi_file)
        assert len(parsed) == 2
        assert parsed[0] == {
            "smiles": "COc1ccccc1",
            "name": "INT_A_B",
            "parent_a": "ligA",
            "parent_b": "ligB",
        }
        assert parsed[1] == {
            "smiles": "Cc1ccccc1",
            "name": "INT_MANUAL",
            "parent_a": None,
            "parent_b": None,
        }

    def test_bridge_low_similarity_edges_dict_nodes(self):
        smi_a = "COc1ccc(CCC)cc1"
        smi_b = "FC(F)(F)Oc1ccc(C(=O)Nc2ccccc2)cc1"
        smi_c = "COc1ccc(CC)cc1"
        sim_ab, _ = compute_pair_similarity(smi_a, smi_b)
        sim_ac, _ = compute_pair_similarity(smi_a, smi_c)
        assert sim_ab < 0.4
        assert sim_ac >= 0.4

        net = {
            "nodes": {
                "ligA": {"smiles": smi_a, "formal_charge": 0},
                "ligB": {"smiles": smi_b, "formal_charge": 0},
                "ligC": {"smiles": smi_c, "formal_charge": 0},
            },
            "edges": [
                {"from": "ligA", "to": "ligB", "source": 0, "target": 1, "weight": sim_ab, "same_charge": True},
                {"from": "ligA", "to": "ligC", "source": 0, "target": 2, "weight": sim_ac, "same_charge": True},
            ],
        }
        updated, intermediates = bridge_low_similarity_edges(
            net,
            {"ligA": smi_a, "ligB": smi_b, "ligC": smi_c},
            threshold=0.4,
            max_intermediates_per_edge=1,
        )
        assert len(intermediates) == 1
        int_name = intermediates[0]["name"]
        assert int_name in updated["nodes"]
        assert updated["nodes"][int_name]["is_intermediate"] is True
        edge_pairs = {(e["from"], e["to"]) for e in updated["edges"]}
        assert ("ligA", "ligB") not in edge_pairs
        assert ("ligA", int_name) in edge_pairs
        assert (int_name, "ligB") in edge_pairs
        assert ("ligA", "ligC") in edge_pairs


class TestKonnektorCliImerge:
    def test_konnektor_wrap_imerge_end_to_end(self, tmp_path, monkeypatch):
        # Provide lightweight stub modules if gufe/kartograf are absent in the Python env
        class _FakeComp:
            def __init__(self, rdmol, name=None):
                self._mol = rdmol
                self.name = name or (rdmol.GetProp("_Name") if rdmol.HasProp("_Name") else "lig")

            @classmethod
            def from_sdf_file(cls, path):
                mol = next(m for m in Chem.SDMolSupplier(str(path), removeHs=False) if m is not None)
                name = mol.GetProp("_Name") if mol.HasProp("_Name") else Path(path).stem
                return cls(mol, name)

            def to_rdkit(self):
                return self._mol

        class _FakeMapping:
            def __init__(self, a, b, score):
                self.componentA = a
                self.componentB = b
                self.annotations = {"score": score}

        class _FakeNetwork:
            def __init__(self, nodes, edges):
                self.nodes = nodes
                self.edges = edges

        def _ensure_stub(name, attrs):
            if name in sys.modules:
                return
            mod = types.ModuleType(name)
            for k, v in attrs.items():
                setattr(mod, k, v)
            monkeypatch.setitem(sys.modules, name, mod)

        _ensure_stub("gufe", {"LigandNetwork": _FakeNetwork})
        _ensure_stub(
            "kartograf",
            {
                "KartografAtomMapper": lambda **kw: object(),
                "SmallMoleculeComponent": _FakeComp,
            },
        )
        _ensure_stub(
            "QligFEP.scoring",
            {
                "RestraintLomapScorer": type("RestraintLomapScorer", (), {"__init__": lambda self, **kw: None}),
                "RestraintScorer": type("RestraintScorer", (), {"__init__": lambda self, **kw: None}),
            },
        )
        class _FakeMoleculeIO:
            def __init__(self, sdf_path):
                self._sdf = sdf_path

            def write_sdf_separate(self, out_dir):
                for m in Chem.SDMolSupplier(str(self._sdf), removeHs=False):
                    if m is None:
                        continue
                    w = Chem.SDWriter(str(Path(out_dir) / f"{m.GetProp('_Name')}.sdf"))
                    w.write(m)
                    w.close()

        class _FakeOffMol:
            def __init__(self, rdmol):
                self._rdmol = rdmol

            def to_rdkit(self):
                return self._rdmol

        class _FakeConformerGen:
            def __init__(self, refs, **kw):
                assert not isinstance(refs, (list, tuple)), "BiasedConformerGenerator expects a single SDF/MoleculeIO"
                self._refs = [m for m in Chem.SDMolSupplier(str(refs), removeHs=False) if m is not None]
                self._items = []
                self.molecules = []
                self.lig_names = []

            def add(self, name, smiles, **props):
                self._items.append((name, smiles))

            def generate(self):
                for nm, smi in self._items:
                    m = Chem.AddHs(Chem.MolFromSmiles(smi))
                    AllChem.EmbedMolecule(m, randomSeed=42)
                    m.SetProp("_Name", nm)
                    self.molecules.append(_FakeOffMol(m))
                    self.lig_names.append(nm)
                return None

        _ensure_stub("QligFEP.chemIO", {"MoleculeIO": _FakeMoleculeIO})
        try:
            import openff.toolkit  # noqa: F401
        except ImportError:
            _ensure_stub("QligFEP.conformer_generator", {"BiasedConformerGenerator": _FakeConformerGen})
        _ensure_stub("QligFEP.CLI.lomap_wrap_cli", {"LomapWrap": type("LomapWrap", (), {"extract_user_defined_properties": staticmethod(lambda p: {})})})

        konnektor_cli = importlib.import_module("QligFEP.CLI.konnektor_cli")

        # Write 2 distant 3D ligands into an SDF file
        smi_a = "COc1ccc(CCC)cc1"
        smi_b = "FC(F)(F)Oc1ccc(C(=O)Nc2ccccc2)cc1"
        sdf_path = tmp_path / "ligands.sdf"
        writer = Chem.SDWriter(str(sdf_path))
        for nm, smi in (("ligA", smi_a), ("ligB", smi_b)):
            m = Chem.AddHs(Chem.MolFromSmiles(smi))
            AllChem.EmbedMolecule(m, randomSeed=42)
            m.SetProp("_Name", nm)
            writer.write(m)
        writer.close()

        sim_ab, _ = compute_pair_similarity(smi_a, smi_b)

        class _FakeGen:
            def generate_ligand_network(self, components, **kw):
                return _FakeNetwork(components, [_FakeMapping(components[0], components[1], sim_ab)])

        monkeypatch.setattr(konnektor_cli.KonnektorWrap, "_build_scorer", lambda self: object())
        monkeypatch.setattr(konnektor_cli.KonnektorWrap, "_build_generator", lambda self, m, s: _FakeGen())
        monkeypatch.setattr(konnektor_cli, "validate_edge_alignment", lambda *a, **kw: False)

        # Verify CLI parser flags
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "qkonnektor",
                "-i",
                str(sdf_path),
                "-o",
                str(tmp_path / "net_out"),
                "--imerge",
                "--imerge-threshold",
                "0.45",
                "--imerge-max-intermediates",
                "1",
            ],
        )
        args = konnektor_cli.parse_arguments()
        assert args.imerge is True
        assert args.imerge_threshold == pytest.approx(0.45)
        assert args.imerge_max_intermediates == 1

        konnektor_cli.main(args)

        out_dir = tmp_path / "net_out"
        mapping = json.loads((out_dir / "mapping.json").read_text())
        smi_out = out_dir / "intermediates.smi"
        assert smi_out.is_file()
        parsed_ints = parse_intermediates_smi(smi_out)
        assert len(parsed_ints) == 1
        int_name = parsed_ints[0]["name"]
        assert parsed_ints[0]["parent_a"] == "ligA"
        assert parsed_ints[0]["parent_b"] == "ligB"
        edge_pairs = {(e["from"], e["to"]) for e in mapping["edges"]}
        assert ("ligA", "ligB") not in edge_pairs
        assert ("ligA", int_name) in edge_pairs
        assert (int_name, "ligB") in edge_pairs
        assert (out_dir / f"{int_name}.sdf").is_file()

    def test_c24_biased_conformer_generator_contract_and_loud_failure(self, tmp_path, monkeypatch):
        from QligFEP.pipeline import qligfep_setup

        class _StubOffMol:
            def __init__(self, rdmol):
                self._rdmol = rdmol

            def to_rdkit(self):
                return self._rdmol

        class _ContractConformerGen:
            calls = []

            def __init__(self, refs, random_seed=42, **kw):
                if isinstance(refs, (list, tuple)):
                    raise TypeError("Expected single SDF path, not list")
                sup = [m for m in Chem.SDMolSupplier(str(refs), removeHs=False) if m is not None]
                self._refs = sup
                self._items = []
                self.molecules = []
                self.lig_names = []
                _ContractConformerGen.calls.append((str(refs), len(sup), random_seed))

            def add(self, name, smiles, **props):
                self._items.append((name, smiles))

            def generate(self):
                for nm, smi in self._items:
                    m = Chem.AddHs(Chem.MolFromSmiles(smi))
                    AllChem.EmbedMolecule(m, randomSeed=42)
                    m.SetProp("_Name", nm)
                    self.molecules.append(_StubOffMol(m))
                    self.lig_names.append(nm)
                return None

        # 1. qligfep_setup.load_and_align_intermediates uses BiasedConformerGenerator contract cleanly
        mol_a = Chem.AddHs(Chem.MolFromSmiles("COc1ccc(CCC)cc1"))
        AllChem.EmbedMolecule(mol_a, randomSeed=11)
        mol_a.SetProp("_Name", "ligA")
        mol_b = Chem.AddHs(Chem.MolFromSmiles("FC(F)(F)Oc1ccc(C(=O)N)cc1"))
        AllChem.EmbedMolecule(mol_b, randomSeed=12)
        mol_b.SetProp("_Name", "ligB")

        smi_path = tmp_path / "ints.smi"
        write_intermediates_smi(
            [{"smiles": "COc1ccc(C(=O)N)cc1", "name": "INT_C24", "parent_a": "ligA", "parent_b": "ligB"}],
            smi_path,
        )

        monkeypatch.setitem(
            sys.modules,
            "QligFEP.conformer_generator",
            types.SimpleNamespace(BiasedConformerGenerator=_ContractConformerGen),
        )
        ligands = [
            {"name": "ligA", "mol": mol_a, "charge": 0, "smiles": "COc1ccc(CCC)cc1", "dg_exp": None},
            {"name": "ligB", "mol": mol_b, "charge": 0, "smiles": "FC(F)(F)Oc1ccc(C(=O)N)cc1", "dg_exp": None},
        ]
        added = qligfep_setup.load_and_align_intermediates(smi_path, ligands, seed=77)
        assert len(added) == 1
        assert added[0]["name"] == "INT_C24"
        assert _ContractConformerGen.calls and _ContractConformerGen.calls[0][1] == 2
        assert _ContractConformerGen.calls[0][2] == 77

        # 2. konnektor_cli._apply_imerge fails loud on programming errors (e.g. AttributeError/TypeError)
        def _ensure_stub(name, attrs):
            if name in sys.modules:
                return
            mod = types.ModuleType(name)
            for k, v in attrs.items():
                setattr(mod, k, v)
            monkeypatch.setitem(sys.modules, name, mod)

        _ensure_stub("gufe", {"LigandNetwork": type("LigandNetwork", (), {})})
        _ensure_stub(
            "kartograf",
            {
                "KartografAtomMapper": lambda **kw: object(),
                "SmallMoleculeComponent": object,
            },
        )
        _ensure_stub(
            "QligFEP.scoring",
            {
                "RestraintLomapScorer": type("RestraintLomapScorer", (), {"__init__": lambda self, **kw: None}),
                "RestraintScorer": type("RestraintScorer", (), {"__init__": lambda self, **kw: None}),
            },
        )
        _ensure_stub("QligFEP.chemIO", {"MoleculeIO": object})
        _ensure_stub("QligFEP.CLI.lomap_wrap_cli", {"LomapWrap": object})

        konnektor_cli = importlib.import_module("QligFEP.CLI.konnektor_cli")
        out_dir = tmp_path / "kwrap_out"
        out_dir.mkdir()
        for nm, m in (("ligA", mol_a), ("ligB", mol_b)):
            w = Chem.SDWriter(str(out_dir / f"{nm}.sdf"))
            w.write(m)
            w.close()

        class _BuggyConformerGen:
            def __init__(self, *a, **kw):
                raise AttributeError("simulated programming bug")

        monkeypatch.setattr(konnektor_cli, "BiasedConformerGenerator", _BuggyConformerGen)
        kw_inst = object.__new__(konnektor_cli.KonnektorWrap)
        kw_inst.out = str(out_dir)
        kw_inst._sdf_dir = str(out_dir)
        kw_inst.imerge_threshold = 0.99
        kw_inst.imerge_max_intermediates = 1
        sim_ab, _ = compute_pair_similarity("COc1ccc(CCC)cc1", "FC(F)(F)Oc1ccc(C(=O)Nc2ccccc2)cc1")
        net = {
            "nodes": {
                "ligA": {"smiles": "COc1ccc(CCC)cc1", "formal_charge": 0},
                "ligB": {"smiles": "FC(F)(F)Oc1ccc(C(=O)Nc2ccccc2)cc1", "formal_charge": 0},
            },
            "edges": [{"from": "ligA", "to": "ligB", "weight": sim_ab, "same_charge": True}],
        }
        with pytest.raises(AttributeError, match="simulated programming bug"):
            kw_inst._apply_imerge(net, out_dir / "mapping.json")


class TestQligfepSetupIntermediates:
    def test_cli_flags_and_parent_3d_alignment(self, tmp_path):
        from QligFEP.pipeline import qligfep_setup

        args = qligfep_setup.parser().parse_args(
            [
                "--system",
                "sys.pdb",
                "--ligands",
                "ligs.sdf",
                "--out",
                str(tmp_path / "out"),
                "-c",
                "LOCAL",
                "--intermediates-smi",
                str(tmp_path / "ints.smi"),
                "--chain-intermediate-poses",
            ]
        )
        assert args.intermediates_smi == tmp_path / "ints.smi"
        assert args.chain_intermediate_poses is True

        # Embed two co-aligned posed parent ligands sharing the para-substituted phenyl core
        mol_a = Chem.AddHs(Chem.MolFromSmiles("COc1ccc(CCC)cc1"))
        AllChem.EmbedMolecule(mol_a, randomSeed=11)
        mol_a.SetProp("_Name", "ligA")

        core_template = Chem.MolFromSmiles("Oc1ccc(C)cc1")
        match_core = Chem.RemoveHs(mol_a).GetSubstructMatch(core_template)
        rw_core = Chem.RWMol(core_template)
        core_conf = Chem.Conformer(rw_core.GetNumAtoms())
        heavy_a = [a.GetIdx() for a in mol_a.GetAtoms() if a.GetAtomicNum() != 1]
        for ci, ai in enumerate(match_core):
            core_conf.SetAtomPosition(ci, mol_a.GetConformer().GetAtomPosition(heavy_a[ai]))
        rw_core.AddConformer(core_conf)

        mol_b = Chem.AddHs(Chem.MolFromSmiles("FC(F)(F)Oc1ccc(C(=O)N)cc1"))
        AllChem.ConstrainedEmbed(mol_b, rw_core.GetMol(), randomseed=12)
        mol_b.SetProp("_Name", "ligB")

        ligands = [
            {"name": "ligA", "mol": mol_a, "charge": 0, "smiles": "COc1ccc(CCC)cc1", "dg_exp": None},
            {"name": "ligB", "mol": mol_b, "charge": 0, "smiles": "FC(F)(F)Oc1ccc(C(=O)N)cc1", "dg_exp": None},
        ]
        smi_path = tmp_path / "ints.smi"
        write_intermediates_smi(
            [{"smiles": "COc1ccc(C(=O)N)cc1", "name": "INT_AB", "parent_a": "ligA", "parent_b": "ligB"}],
            smi_path,
        )

        added = qligfep_setup.load_and_align_intermediates(smi_path, ligands, seed=42)
        assert len(added) == 1
        assert len(ligands) == 3
        int_lig = added[0]
        assert int_lig["name"] == "INT_AB"
        assert int_lig["is_intermediate"] is True
        assert int_lig["parents"] == ["ligA", "ligB"]
        assert int_lig["mol"].GetNumConformers() == 1

        # Verify shared core heavy atoms align tightly onto parent coordinates (< 0.5 Å RMSD)
        match_b = mol_b.GetSubstructMatch(core_template)
        match_int = int_lig["mol"].GetSubstructMatch(core_template)
        pos_b = np.array([mol_b.GetConformer().GetAtomPosition(i) for i in match_b])
        pos_int = np.array([int_lig["mol"].GetConformer().GetAtomPosition(i) for i in match_int])
        rmsd = float(np.sqrt(np.mean(np.sum((pos_b - pos_int) ** 2, axis=1))))
        assert rmsd < 0.5

    def test_stage_network_and_stage_fep_pose_chaining_hooks(self, tmp_path, monkeypatch):
        from QligFEP.pipeline import qligfep_setup

        out = tmp_path / "run_out"
        for sub in ("2_sphere", "3_ligands"):
            (out / sub).mkdir(parents=True)
        (out / "2_sphere" / "protein.pdb").write_text("END\n")
        (out / "2_sphere" / "water.pdb").write_text("END\n")

        # Write two posed parents and align an intermediate
        ligands = []
        for nm, smi in (("ligA", "COc1ccc(CCC)cc1"), ("ligB", "FC(F)(F)Oc1ccc(C(=O)N)cc1")):
            m = Chem.AddHs(Chem.MolFromSmiles(smi))
            AllChem.EmbedMolecule(m, randomSeed=7)
            m.SetProp("_Name", nm)
            ligands.append({"name": nm, "mol": m, "charge": 0, "smiles": smi, "dg_exp": None})

        smi_path = tmp_path / "ints.smi"
        write_intermediates_smi(
            [{"smiles": "COc1ccc(C(=O)N)cc1", "name": "INT_AB", "parent_a": "ligA", "parent_b": "ligB"}],
            smi_path,
        )
        qligfep_setup.load_and_align_intermediates(smi_path, ligands, seed=42)

        # Populate mock parameterized files in 3_ligands/ for all 3 ligands (including INT_AB)
        for lig in ligands:
            nm = lig["name"]
            pos = lig["mol"].GetConformer().GetPositions()[0]
            (out / "3_ligands" / f"{nm}.pdb").write_text(
                f"HETATM    1  C1  LIG     1    {pos[0]:8.3f}{pos[1]:8.3f}{pos[2]:8.3f}  1.00  0.00\n"
            )
            (out / "3_ligands" / f"{nm}.lib").write_text("* dummy lib\n")
            (out / "3_ligands" / f"{nm}.prm").write_text("* dummy prm\n")
            w = Chem.SDWriter(str(out / "3_ligands" / f"{nm}.sdf"))
            w.write(lig["mol"])
            w.close()

        args = qligfep_setup.parser().parse_args(
            [
                "--system",
                "sys.pdb",
                "--ligands",
                "ligs.sdf",
                "--out",
                str(out),
                "--intermediates-smi",
                str(smi_path),
                "--chain-intermediate-poses",
                "--cluster",
                "LOCAL",
                "--allow-misaligned",
            ]
        )

        net_res = qligfep_setup.stage_network(args, out, ligands)
        assert net_res["edges"] == [["ligA", "INT_AB"], ["INT_AB", "ligB"]]
        mapping = json.loads((out / "4_fep" / "mapping.json").read_text())
        assert "INT_AB" in mapping["nodes"]
        assert [(e["from"], e["to"]) for e in mapping["edges"]] == [
            ("ligA", "INT_AB"),
            ("INT_AB", "ligB"),
        ]

        # Stub setupFEP run() to materialize expected FEP directories & Q outputs
        def _fake_run(command, cwd, log_file):
            if command[0] == "setupFEP":
                for leg in ("1.water", "2.protein"):
                    for a, b in (("ligA", "INT_AB"), ("INT_AB", "ligB")):
                        inputs = cwd / leg / f"FEP_{a}_{b}" / "inputfiles"
                        inputs.mkdir(parents=True, exist_ok=True)
                        (inputs / "eq1.inp").write_text("# eq1\n")
                        (inputs / "dualtop.top").write_text("! top\n")
                        (inputs / "complexnotexcluded.pdb").write_text("END\n")
                        (inputs / "qprep.out").write_text("Qprep OK\n")
                return "INFO - restraints set with heavyatom_p\n"
            return ""

        monkeypatch.setattr(qligfep_setup, "run", _fake_run)
        monkeypatch.setattr(qligfep_setup, "_sphere_center_for_fep", lambda a, o, s, l: [0.0, 0.0, 0.0])
        # Use large sphere radius so random embedded coordinates easily satisfy clearance
        args.radius = 80.0

        fep_res = qligfep_setup.stage_fep(args, out, ligands)
        assert "pose_chaining_hooks" in fep_res
        hooks_info = fep_res["pose_chaining_hooks"]
        stage_hook = Path(hooks_info["script"])
        assert stage_hook.is_file()
        assert os.access(stage_hook, os.X_OK)
        assert len(hooks_info["chains"]) == 2  # 1.water + 2.protein for ligA -> INT_AB -> ligB
        for hook in hooks_info["chains"]:
            per_edge = Path(hook["hook_script"])
            assert per_edge.is_file()
            assert os.access(per_edge, os.X_OK)
            assert "INT_AB" in per_edge.read_text()
