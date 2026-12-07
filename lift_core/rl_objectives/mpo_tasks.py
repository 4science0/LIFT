from dataclasses import dataclass
import math
from typing import Any
import warnings
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import QED, Crippen, rdMolDescriptors, AllChem, rdFreeSASA, rdShapeAlign, rdShapeHelpers
from rdkit.Chem.AtomPairs import Pairs
from .desirability import gaussian, max_gaussian, min_gaussian, thresholded, weighted_geometric_mean, weighted_linear_sum, tchebycheff_score
from .diversity import canonical_smiles, murcko_scaffold_smiles, morgan_fp
from ..util.rdkit import _compute_single_mol_strain_energy

@dataclass
class ScoringResult:
    score: torch.Tensor
    component_scores: dict[str, torch.Tensor]
    raw_properties: dict[str, torch.Tensor]
    feasible: torch.BoolTensor
    severe_violation: torch.BoolTensor
    valid: torch.BoolTensor
    connected: torch.BoolTensor
    smiles: list[str | None]
    canonical_smiles: list[str | None]
    scaffolds: list[str | None]
    fps: list[Any]
    mols: list[Any]
    metadata: dict

class BaseObjective:
    name = "base"
    component_names = []
    pareto_component_names = []
    def __init__(self, cfg=None): self.cfg = cfg or {}
    def score_mols(self, mols, device=None, dtype=torch.float32): raise NotImplementedError



# -----------------------------------------------------------------------------
# xTB force-reward helpers
# -----------------------------------------------------------------------------
def _xtb_force_worker(payload):
    """Compute a single-molecule xTB force RMS in a subprocess-safe way.

    The payload is intentionally a tuple/list of plain Python objects so this
    function can be used with ProcessPoolExecutor. The reward follows the
    convention in xtb_reward_workflow.md for the raw physical cost. The worker
    returns force_rms and legacy neg-force reward; the objective can then map it
    to a bounded 0-1 score.
    """
    symbols, positions, method, force_norm, fail_penalty, reward_scale = payload
    try:
        import numpy as _np
        from ase import Atoms as _Atoms
        from xtb.ase.calculator import XTB as _XTB

        atoms = _Atoms(symbols=list(symbols), positions=_np.asarray(positions, dtype=float))
        atoms.calc = _XTB(method=str(method))
        forces = _np.asarray(atoms.get_forces(), dtype=float)
        energy = float(atoms.get_potential_energy())
        if forces.ndim != 2 or forces.shape[1] != 3 or (not _np.all(_np.isfinite(forces))):
            raise RuntimeError("xTB returned invalid force array")

        if str(force_norm).lower() in {"component_rms", "component", "xyz_rms"}:
            force_rms = float(_np.sqrt(_np.mean(forces ** 2)))
        else:
            # sqrt(1/N * sum_i ||F_i||^2), matching the workflow document.
            force_rms = float(_np.sqrt(_np.mean(_np.sum(forces ** 2, axis=1))))

        reward = -float(reward_scale) * force_rms
        return {
            "reward": reward,
            "force_rms": force_rms,
            "energy": energy,
            "success": True,
            "error": "",
        }
    except Exception as exc:
        fail_force = abs(float(fail_penalty)) / max(abs(float(reward_scale)), 1e-12)
        return {
            "reward": float(fail_penalty),
            "force_rms": float(fail_force),
            "energy": 0.0,
            "success": False,
            "error": repr(exc)[:300],
        }


def _xtb_process_entry(payload, queue):
    """Child-process entry used to enforce a real per-molecule timeout.

    ASE/xTB calls can occasionally hang inside native code on malformed generated
    geometries. concurrent.futures timeout does not kill a stuck worker, so we run
    each molecule in a short-lived child process when timeout is enabled.
    """
    try:
        queue.put(_xtb_force_worker(payload))
    except Exception as exc:
        queue.put({
            "reward": float(payload[4]),
            "force_rms": abs(float(payload[4])) / max(abs(float(payload[5])), 1e-12),
            "energy": 0.0,
            "success": False,
            "error": repr(exc)[:300],
        })


def _xtb_failure_result(payload, error="xTB failed"):
    fail_penalty = float(payload[4])
    reward_scale = float(payload[5])
    fail_force = abs(fail_penalty) / max(abs(reward_scale), 1e-12)
    return {
        "reward": fail_penalty,
        "force_rms": fail_force,
        "energy": 0.0,
        "success": False,
        "error": str(error)[:300],
    }


def _run_xtb_force_job_hard_timeout(payload, timeout):
    """Run one xTB job with a killable wall-time timeout."""
    if timeout is None or float(timeout) <= 0:
        return _xtb_force_worker(payload)

    import multiprocessing as _mp

    try:
        ctx = _mp.get_context("fork")
    except ValueError:
        ctx = _mp.get_context()

    queue = ctx.Queue(maxsize=1)
    proc = ctx.Process(target=_xtb_process_entry, args=(payload, queue))
    proc.daemon = True
    proc.start()
    proc.join(float(timeout))

    if proc.is_alive():
        proc.terminate()
        proc.join(2.0)
        if proc.is_alive() and hasattr(proc, "kill"):
            proc.kill()
            proc.join(2.0)
        return _xtb_failure_result(payload, error=f"xTB hard timeout after {timeout}s")

    if proc.exitcode != 0:
        return _xtb_failure_result(payload, error=f"xTB child exitcode={proc.exitcode}")

    try:
        return queue.get_nowait()
    except Exception:
        return _xtb_failure_result(payload, error="xTB child produced no result")


def _run_xtb_force_jobs(payloads, max_workers=1, timeout=None):
    """Run xTB jobs with optional hard per-molecule timeout.

    If timeout is provided, every molecule is isolated in a killable child process.
    This avoids a single pathological generated geometry blocking the whole RL step
    for hours. Parallelism is implemented at the Python thread level, with each
    thread supervising one child process.
    """
    max_workers = max(1, int(max_workers or 1))
    if len(payloads) == 0:
        return []

    if max_workers <= 1 or len(payloads) <= 1:
        return [_run_xtb_force_job_hard_timeout(p, timeout) for p in payloads]

    from concurrent.futures import ThreadPoolExecutor

    results = [None] * len(payloads)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(_run_xtb_force_job_hard_timeout, p, timeout) for p in payloads]
        for i, fut in enumerate(futures):
            try:
                results[i] = fut.result(timeout=(None if timeout is None else float(timeout) + 10.0))
            except Exception as exc:
                results[i] = _xtb_failure_result(payloads[i], error=repr(exc))
    return results

class QEDObjective(BaseObjective):
    name = "qed"; component_names=["qed"]
    def score_mols(self,mols,device=None,dtype=torch.float32):
        with torch.no_grad():
            vals=[]; valid=[]; conn=[]; cs=[]; sc=[]; fps=[]
            for m in mols:
                v=m is not None; c=v and len(Chem.GetMolFrags(m))==1
                vals.append(QED.qed(m) if v else 0.0); valid.append(v); conn.append(c)
                cs.append(canonical_smiles(m) if v else None); sc.append(murcko_scaffold_smiles(m) if v else None); fps.append(morgan_fp(m) if v else None)
            s=torch.tensor(vals,dtype=dtype,device=device); vb=torch.tensor(valid,dtype=torch.bool,device=device); cb=torch.tensor(conn,dtype=torch.bool,device=device)
            return ScoringResult(s,{"qed":s},{"QED":s},vb&cb,(~vb)|(~cb),vb,cb,cs,cs,sc,fps,mols,{"official_guacamol":False})


class TargetSimilarityObjective(BaseObjective):
    """Single-target Tanimoto-similarity objective with a small extension hook.

    Default use case here is Celecoxib similarity-guided RL:
        objective_name="celecoxib_similarity"
        objective_config={"target_smiles": CELECOXIB_SMILES, "fp_type": "morgan"}

    By default, the optimized score is raw Tanimoto similarity in [0, 1]. If
    similarity_threshold is set, the score becomes min(sim, threshold)/threshold,
    matching the capped similarity reward used in some scaffold-hopping papers.

    Extra RDKit properties are computed and logged as raw_properties so that QED,
    TPSA, or logP can later be promoted into component_scores without touching the
    training loop.
    """
    name = "target_similarity"
    component_names = ["similarity"]
    pareto_component_names = ["similarity"]

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.target_smiles = self.cfg.get("target_smiles") or self.cfg.get("reference_smiles")
        if not self.target_smiles:
            raise ValueError("TargetSimilarityObjective requires objective_config['target_smiles'].")
        self.target = Chem.MolFromSmiles(self.target_smiles)
        if self.target is None:
            raise ValueError(f"Invalid target_smiles for TargetSimilarityObjective: {self.target_smiles}")
        self.target = Chem.RemoveHs(self.target)
        Chem.SanitizeMol(self.target)
        self.ref_canonical = canonical_smiles(self.target)

        self.target_name = str(self.cfg.get("target_name", "target")).lower()
        self.fp_type = str(self.cfg.get("fp_type", "morgan")).lower()
        self.radius = int(self.cfg.get("radius", 2))
        self.n_bits = int(self.cfg.get("n_bits", 2048))
        threshold = self.cfg.get("similarity_threshold", self.cfg.get("threshold", None))
        self.similarity_threshold = None if threshold is None else float(threshold)
        self.sim_key = str(self.cfg.get("similarity_key", f"sim_{self.target_name}"))
        self.component_names = [self.sim_key]
        self.pareto_component_names = self.cfg.get("pareto_component_names", [self.sim_key])
        self.target_fp = self._fingerprint(self.target)

    def _fingerprint(self, mol):
        if mol is None:
            return None
        if self.fp_type in {"morgan", "ecfp", "ecfp4"}:
            return AllChem.GetMorganFingerprintAsBitVect(mol, self.radius, nBits=self.n_bits)
        if self.fp_type in {"ap", "atom_pair", "atom-pair"}:
            return Pairs.GetAtomPairFingerprint(mol)
        if self.fp_type in {"rdkit", "rdk"}:
            return Chem.RDKFingerprint(mol, fpSize=self.n_bits)
        raise ValueError(f"Unsupported fp_type={self.fp_type}; use morgan, ap, or rdkit.")

    def _similarity_score(self, raw_sim: torch.Tensor) -> torch.Tensor:
        if self.similarity_threshold is None:
            return raw_sim.clamp(0, 1)
        thr = max(float(self.similarity_threshold), 1e-8)
        return (torch.minimum(raw_sim, torch.tensor(thr, dtype=raw_sim.dtype, device=raw_sim.device)) / thr).clamp(0, 1)

    def score_mols(self, mols, device=None, dtype=torch.float32):
        with torch.no_grad():
            sim_vals=[]; qed_vals=[]; tpsa_vals=[]; logp_vals=[]; hac_vals=[]
            valid=[]; conn=[]; cs=[]; sc=[]; fps=[]
            for m in mols:
                v = m is not None
                c = v and len(Chem.GetMolFrags(m)) == 1
                if v:
                    try:
                        m = Chem.RemoveHs(Chem.Mol(m))
                        Chem.SanitizeMol(m)
                    except Exception:
                        v = False
                        c = False

                valid.append(v); conn.append(c)
                cs.append(canonical_smiles(m) if v else None)
                sc.append(murcko_scaffold_smiles(m) if v else None)
                fps.append(morgan_fp(m) if v else None)

                if not (v and c):
                    sim_vals.append(0.0); qed_vals.append(0.0); tpsa_vals.append(0.0); logp_vals.append(0.0); hac_vals.append(0.0)
                    continue

                fp = self._fingerprint(m)
                sim = DataStructs.TanimotoSimilarity(fp, self.target_fp) if fp is not None else 0.0
                sim_vals.append(float(sim))
                qed_vals.append(float(QED.qed(m)))
                tpsa_vals.append(float(rdMolDescriptors.CalcTPSA(m)))
                logp_vals.append(float(Crippen.MolLogP(m)))
                hac_vals.append(float(m.GetNumHeavyAtoms()))

            raw_sim = torch.tensor(sim_vals, dtype=dtype, device=device).clamp(0, 1)
            comp_sim = self._similarity_score(raw_sim)
            raw_qed = torch.tensor(qed_vals, dtype=dtype, device=device).clamp(0, 1)
            raw_tpsa = torch.tensor(tpsa_vals, dtype=dtype, device=device)
            raw_logp = torch.tensor(logp_vals, dtype=dtype, device=device)
            raw_hac = torch.tensor(hac_vals, dtype=dtype, device=device)
            vb = torch.tensor(valid, dtype=torch.bool, device=device)
            cb = torch.tensor(conn, dtype=torch.bool, device=device)

            score = torch.where(vb & cb, comp_sim, torch.zeros_like(comp_sim))
            component_scores = {self.sim_key: score}
            raw_properties = {
                self.sim_key: raw_sim,
                "QED": raw_qed,
                "TPSA": raw_tpsa,
                "logP": raw_logp,
                "heavy_atom_count": raw_hac,
            }
            metadata = {
                "official_guacamol": False,
                "objective": "target_similarity",
                "target_name": self.target_name,
                "reference_canonical_smiles": self.ref_canonical,
                "fp_type": self.fp_type,
                "radius": self.radius,
                "n_bits": self.n_bits,
                "similarity_threshold": self.similarity_threshold,
                "geometric_score": score,
                "linear_score": score,
                "tchebycheff_score": score,
                "min_component_score": score,
            }
            return ScoringResult(score, component_scores, raw_properties, vb & cb, (~vb) | (~cb), vb, cb, cs, cs, sc, fps, mols, metadata)


class PerindoprilSimilarityAromaticObjective(BaseObjective):
    """Perindopril similarity + aromatic-ring-count objective.

    Final score is a weighted linear combination:
        score = w_sim * sim(perindopril, mol) + w_arom * aromatic_component

    aromatic_component:
        1.0  if number of aromatic rings == target_aromatic_rings, default 2
        0.5  if number of aromatic rings is in near_aromatic_rings, default {1, 3}
        0.0  otherwise

    This keeps similarity as the dominant term while giving an explicit scaffold-hopping
    incentive toward aromatic-ring-containing scaffolds.
    """
    name = "perindopril_similarity_aromatic"
    component_names = ["sim_perindopril", "aromatic_ring_reward"]
    pareto_component_names = ["sim_perindopril", "aromatic_ring_reward"]

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.target_smiles = self.cfg.get(
            "target_smiles",
            "CCC[C@@H](C(=O)OCC)N[C@@H](C)C(=O)N1[C@H]2CCCC[C@H]2C[C@H]1C(=O)O",
        )
        self.target = Chem.MolFromSmiles(self.target_smiles)
        if self.target is None:
            raise ValueError(f"Invalid Perindopril target_smiles: {self.target_smiles}")
        self.target = Chem.RemoveHs(self.target)
        Chem.SanitizeMol(self.target)
        self.ref_canonical = canonical_smiles(self.target)

        self.fp_type = str(self.cfg.get("fp_type", "morgan")).lower()
        self.radius = int(self.cfg.get("radius", 2))
        self.n_bits = int(self.cfg.get("n_bits", 2048))
        threshold = self.cfg.get("similarity_threshold", self.cfg.get("threshold", None))
        self.similarity_threshold = None if threshold is None else float(threshold)

        self.sim_key = str(self.cfg.get("similarity_key", "sim_perindopril"))
        self.arom_key = str(self.cfg.get("aromatic_key", "aromatic_ring_reward"))
        self.raw_arom_key = str(self.cfg.get("raw_aromatic_key", "num_aromatic_rings"))

        self.target_aromatic_rings = int(self.cfg.get("target_aromatic_rings", 2))
        near = self.cfg.get("near_aromatic_rings", [1, 3])
        if isinstance(near, str):
            near = [int(x.strip()) for x in near.split(",") if x.strip()]
        self.near_aromatic_rings = {int(x) for x in near}
        self.near_aromatic_score = float(self.cfg.get("near_aromatic_score", 0.5))

        self.similarity_weight = float(self.cfg.get("similarity_weight", 0.8))
        self.aromatic_weight = float(self.cfg.get("aromatic_weight", 0.2))
        weight_sum = max(self.similarity_weight + self.aromatic_weight, 1e-8)
        self.similarity_weight = self.similarity_weight / weight_sum
        self.aromatic_weight = self.aromatic_weight / weight_sum

        self.component_names = [self.sim_key, self.arom_key]
        self.pareto_component_names = self.cfg.get("pareto_component_names", [self.sim_key, self.arom_key])
        self.target_fp = self._fingerprint(self.target)

    def _fingerprint(self, mol):
        if mol is None:
            return None
        if self.fp_type in {"morgan", "ecfp", "ecfp4"}:
            return AllChem.GetMorganFingerprintAsBitVect(mol, self.radius, nBits=self.n_bits)
        if self.fp_type in {"ap", "atom_pair", "atom-pair"}:
            return Pairs.GetAtomPairFingerprint(mol)
        if self.fp_type in {"rdkit", "rdk"}:
            return Chem.RDKFingerprint(mol, fpSize=self.n_bits)
        raise ValueError(f"Unsupported fp_type={self.fp_type}; use morgan, ap, or rdkit.")

    def _similarity_score(self, raw_sim: torch.Tensor) -> torch.Tensor:
        if self.similarity_threshold is None:
            return raw_sim.clamp(0, 1)
        thr = max(float(self.similarity_threshold), 1e-8)
        return (torch.minimum(raw_sim, torch.tensor(thr, dtype=raw_sim.dtype, device=raw_sim.device)) / thr).clamp(0, 1)

    def _aromatic_component_value(self, n_arom: int) -> float:
        if int(n_arom) == self.target_aromatic_rings:
            return 1.0
        if int(n_arom) in self.near_aromatic_rings:
            return self.near_aromatic_score
        return 0.0

    def score_mols(self, mols, device=None, dtype=torch.float32):
        with torch.no_grad():
            sim_vals = []
            arom_counts = []
            arom_scores = []
            qed_vals = []
            tpsa_vals = []
            logp_vals = []
            hac_vals = []
            valid = []
            conn = []
            cs = []
            sc = []
            fps = []

            for m in mols:
                v = m is not None
                c = v and len(Chem.GetMolFrags(m)) == 1
                if v:
                    try:
                        m = Chem.RemoveHs(Chem.Mol(m))
                        Chem.SanitizeMol(m)
                    except Exception:
                        v = False
                        c = False

                valid.append(v)
                conn.append(c)
                cs.append(canonical_smiles(m) if v else None)
                sc.append(murcko_scaffold_smiles(m) if v else None)
                fps.append(morgan_fp(m) if v else None)

                if not (v and c):
                    sim_vals.append(0.0)
                    arom_counts.append(0.0)
                    arom_scores.append(0.0)
                    qed_vals.append(0.0)
                    tpsa_vals.append(0.0)
                    logp_vals.append(0.0)
                    hac_vals.append(0.0)
                    continue

                fp = self._fingerprint(m)
                sim = DataStructs.TanimotoSimilarity(fp, self.target_fp) if fp is not None else 0.0
                n_arom = int(rdMolDescriptors.CalcNumAromaticRings(m))
                sim_vals.append(float(sim))
                arom_counts.append(float(n_arom))
                arom_scores.append(float(self._aromatic_component_value(n_arom)))
                qed_vals.append(float(QED.qed(m)))
                tpsa_vals.append(float(rdMolDescriptors.CalcTPSA(m)))
                logp_vals.append(float(Crippen.MolLogP(m)))
                hac_vals.append(float(m.GetNumHeavyAtoms()))

            raw_sim = torch.tensor(sim_vals, dtype=dtype, device=device).clamp(0, 1)
            sim_component = self._similarity_score(raw_sim)
            arom_raw = torch.tensor(arom_counts, dtype=dtype, device=device)
            arom_component = torch.tensor(arom_scores, dtype=dtype, device=device).clamp(0, 1)
            raw_qed = torch.tensor(qed_vals, dtype=dtype, device=device).clamp(0, 1)
            raw_tpsa = torch.tensor(tpsa_vals, dtype=dtype, device=device)
            raw_logp = torch.tensor(logp_vals, dtype=dtype, device=device)
            raw_hac = torch.tensor(hac_vals, dtype=dtype, device=device)
            vb = torch.tensor(valid, dtype=torch.bool, device=device)
            cb = torch.tensor(conn, dtype=torch.bool, device=device)

            score = self.similarity_weight * sim_component + self.aromatic_weight * arom_component
            score = torch.where(vb & cb, score.clamp(0, 1), torch.zeros_like(score))

            component_scores = {
                self.sim_key: torch.where(vb & cb, sim_component, torch.zeros_like(sim_component)),
                self.arom_key: torch.where(vb & cb, arom_component, torch.zeros_like(arom_component)),
            }
            raw_properties = {
                self.sim_key: raw_sim,
                self.raw_arom_key: arom_raw,
                "QED": raw_qed,
                "TPSA": raw_tpsa,
                "logP": raw_logp,
                "heavy_atom_count": raw_hac,
            }
            metadata = {
                "official_guacamol": False,
                "objective": "perindopril_similarity_aromatic",
                "reference_canonical_smiles": self.ref_canonical,
                "fp_type": self.fp_type,
                "radius": self.radius,
                "n_bits": self.n_bits,
                "similarity_threshold": self.similarity_threshold,
                "target_aromatic_rings": self.target_aromatic_rings,
                "near_aromatic_rings": sorted(self.near_aromatic_rings),
                "near_aromatic_score": self.near_aromatic_score,
                "similarity_weight": self.similarity_weight,
                "aromatic_weight": self.aromatic_weight,
                "geometric_score": score,
                "linear_score": score,
                "tchebycheff_score": score,
                "min_component_score": torch.stack([component_scores[self.sim_key], component_scores[self.arom_key]], dim=1).min(dim=1).values,
            }
            return ScoringResult(score, component_scores, raw_properties, vb & cb, (~vb) | (~cb), vb, cb, cs, cs, sc, fps, mols, metadata)


class PSA3DMinObjective(BaseObjective):
    """3D PSA minimization objective.

    This follows the PSA definition described in RL-semla: PSA is the solvent-accessible
    surface area (SASA) contribution of polar atoms, computed with RDKit rdFreeSASA and
    van der Waals radii. By default, attached hydrogens on polar atoms are also included.

    Reward transform:
        score = sigmoid(-k * (PSA - center))

    Thus lower PSA gives higher reward. Defaults are intentionally configurable because
    the paper states that sigmoid/reverse-sigmoid parameters are selected empirically from
    the prior distribution and desired training speed.
    """
    name = "psa_min"
    component_names = ["PSA"]
    pareto_component_names = ["PSA"]
    _polar_symbols_default = ("N", "O", "S", "P")

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.center = float(self.cfg.get("psa_center", self.cfg.get("psa_b", 75.0)))
        self.k = float(self.cfg.get("psa_k", 0.05))
        self.add_hs = bool(self.cfg.get("psa_add_hs", True))
        self.include_polar_hs = bool(self.cfg.get("psa_include_polar_hs", True))
        self.embed_if_missing = bool(self.cfg.get("psa_embed_if_missing", False))
        self.mmff_opt_if_embedded = bool(self.cfg.get("psa_mmff_opt_if_embedded", False))
        polar_symbols = self.cfg.get("psa_polar_symbols", self._polar_symbols_default)
        if isinstance(polar_symbols, str):
            polar_symbols = [x.strip() for x in polar_symbols.split(",") if x.strip()]
        self.polar_symbols = set(polar_symbols)

    def _prepare_mol_for_sasa(self, mol):
        if mol is None:
            return None
        m = Chem.Mol(mol)
        if self.add_hs:
            try:
                m = Chem.AddHs(m, addCoords=True)
            except Exception:
                m = Chem.AddHs(m)

        if m.GetNumConformers() == 0:
            if not self.embed_if_missing:
                return None
            try:
                params = AllChem.ETKDGv3()
                params.randomSeed = int(self.cfg.get("psa_embed_seed", 0xC0FFEE))
                if AllChem.EmbedMolecule(m, params) != 0:
                    return None
                if self.mmff_opt_if_embedded and AllChem.MMFFHasAllMoleculeParams(m):
                    AllChem.MMFFOptimizeMolecule(m, maxIters=int(self.cfg.get("psa_mmff_max_iters", 100)))
            except Exception:
                return None
        return m

    def _atom_is_polar_surface_atom(self, atom):
        symbol = atom.GetSymbol()
        if symbol in self.polar_symbols:
            return True
        if self.include_polar_hs and atom.GetAtomicNum() == 1:
            nbrs = atom.GetNeighbors()
            if len(nbrs) == 1 and nbrs[0].GetSymbol() in self.polar_symbols:
                return True
        return False

    def _calc_psa(self, mol):
        m = self._prepare_mol_for_sasa(mol)
        if m is None:
            return 0.0, False
        try:
            pt = Chem.GetPeriodicTable()
            radii = [float(pt.GetRvdw(atom.GetAtomicNum())) for atom in m.GetAtoms()]
            rdFreeSASA.CalcSASA(m, radii, confIdx=int(self.cfg.get("psa_conf_idx", 0)))
            psa = 0.0
            for atom in m.GetAtoms():
                if self._atom_is_polar_surface_atom(atom) and atom.HasProp("SASA"):
                    psa += float(atom.GetDoubleProp("SASA"))
            return psa, True
        except Exception:
            return 0.0, False

    def _reverse_sigmoid(self, raw_psa: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(-self.k * (raw_psa - self.center))

    def score_mols(self, mols, device=None, dtype=torch.float32):
        with torch.no_grad():
            vals=[]; valid=[]; conn=[]; psa_ok=[]; cs=[]; sc=[]; fps=[]; natoms=[]
            for m in mols:
                v=m is not None; c=v and len(Chem.GetMolFrags(m))==1
                valid.append(v); conn.append(c)
                cs.append(canonical_smiles(m) if v else None)
                sc.append(murcko_scaffold_smiles(m) if v else None)
                fps.append(morgan_fp(m) if v else None)
                natoms.append(float(m.GetNumAtoms()) if v else 0.0)
                if v:
                    psa, ok = self._calc_psa(m)
                    vals.append(float(psa)); psa_ok.append(bool(ok))
                else:
                    vals.append(0.0); psa_ok.append(False)

            raw_psa=torch.tensor(vals,dtype=dtype,device=device)
            vb=torch.tensor(valid,dtype=torch.bool,device=device)
            cb=torch.tensor(conn,dtype=torch.bool,device=device)
            okb=torch.tensor(psa_ok,dtype=torch.bool,device=device)
            nat=torch.tensor(natoms,dtype=dtype,device=device)
            score=self._reverse_sigmoid(raw_psa).clamp(0,1)
            score=torch.where(vb & cb & okb, score, torch.zeros_like(score))
            metadata={
                "official_guacamol":False,
                "property":"PSA",
                "psa_definition":"3D polar SASA from RDKit rdFreeSASA using periodic-table vdW radii; summed over polar atoms and, by default, attached polar hydrogens.",
                "score_transform":"reverse_sigmoid",
                "lower_is_better":True,
                "psa_center":self.center,
                "psa_k":self.k,
                "psa_add_hs":self.add_hs,
                "psa_include_polar_hs":self.include_polar_hs,
                "psa_polar_symbols":sorted(self.polar_symbols),
                "psa_embed_if_missing":self.embed_if_missing,
                "psa_ok":okb,
            }
            return ScoringResult(
                score=score,
                component_scores={"PSA":score},
                raw_properties={"PSA":raw_psa,"num_atoms":nat},
                feasible=vb&cb&okb,
                severe_violation=(~vb)|(~cb)|(~okb),
                valid=vb,
                connected=cb,
                smiles=cs,
                canonical_smiles=cs,
                scaffolds=sc,
                fps=fps,
                mols=mols,
                metadata=metadata,
            )


class QEDSAObjective(BaseObjective):
    """Dual-objective optimization: maximize QED and minimize synthetic accessibility score.

    Raw properties:
      - QED: RDKit QED.qed(mol), higher is better, already in [0, 1].
      - SA: Ertl-Schuffenhauer synthetic accessibility score from RDKit Contrib SA_Score
            (typically 1 = easy synthesis, 10 = hard synthesis), lower is better.

    Component scores:
      - qed component = raw QED.
      - SA component = transformed SA desirability, by default linear mapping
            sa_component = clamp((10 - SA) / 9, 0, 1)
        so SA=1 gives 1 and SA=10 gives 0.
      - Optional reverse sigmoid can be used by objective_config["sa_transform"] = "reverse_sigmoid".

    Final score:
      - weighted geometric mean of QED component and SA component by default.
    """
    name = "qed_sa"
    component_names = ["qed", "SA"]
    pareto_component_names = ["qed", "SA"]
    _sascorer = None
    _sascorer_error = None

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.sa_transform = str(self.cfg.get("sa_transform", "linear")).lower()
        self.sa_center = float(self.cfg.get("sa_center", 3.0))
        self.sa_k = float(self.cfg.get("sa_k", 1.0))
        self.component_weights = self.cfg.get("component_weights", {"qed": 1.0, "SA": 1.0})
        self.aggregate = str(self.cfg.get("aggregate", "geometric")).lower()
        self.allow_sa_proxy = bool(self.cfg.get("sa_allow_proxy", False))

    @classmethod
    def _load_sascorer(cls):
        if cls._sascorer is not None:
            return cls._sascorer
        if cls._sascorer_error is not None:
            raise cls._sascorer_error
        try:
            from rdkit.Contrib.SA_Score import sascorer
            cls._sascorer = sascorer
            return cls._sascorer
        except Exception as e1:
            try:
                from rdkit import RDConfig
                import sys
                from pathlib import Path as _Path
                sa_path = _Path(RDConfig.RDContribDir) / "SA_Score"
                if str(sa_path) not in sys.path:
                    sys.path.append(str(sa_path))
                import sascorer
                cls._sascorer = sascorer
                return cls._sascorer
            except Exception as e2:
                cls._sascorer_error = ImportError(
                    "Cannot import RDKit Contrib SA_Score/sascorer. "
                    "Install/enable RDKit Contrib, or set objective_config['sa_allow_proxy']=True "
                    "to use a crude fallback proxy. Original errors: "
                    f"{repr(e1)} ; {repr(e2)}"
                )
                raise cls._sascorer_error

    def _proxy_sa_score(self, mol):
        """Crude fallback only; not Ertl SA. Disabled by default."""
        heavy = max(1, mol.GetNumHeavyAtoms())
        rings = rdMolDescriptors.CalcNumRings(mol)
        hetero = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() not in (1, 6))
        chiral = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
        spiro = rdMolDescriptors.CalcNumSpiroAtoms(mol)
        bridge = rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
        raw = 1.0 + 0.04 * heavy + 0.25 * rings + 0.15 * hetero + 0.25 * chiral + 0.3 * spiro + 0.3 * bridge
        return float(max(1.0, min(10.0, raw)))

    def _calc_sa(self, mol):
        try:
            scorer = self._load_sascorer()
            return float(scorer.calculateScore(mol)), False
        except Exception:
            if self.allow_sa_proxy:
                return self._proxy_sa_score(mol), True
            raise

    def _sa_desirability(self, raw_sa: torch.Tensor) -> torch.Tensor:
        if self.sa_transform in {"reverse_sigmoid", "sigmoid", "rsigmoid"}:
            return torch.sigmoid(-self.sa_k * (raw_sa - self.sa_center)).clamp(0, 1)
        if self.sa_transform in {"min_gaussian", "mingaussian"}:
            return min_gaussian(raw_sa, self.sa_center, self.sa_k).clamp(0, 1)
        # Default: SA is usually in [1, 10], where 1 is easy and 10 is hard.
        return ((10.0 - raw_sa) / 9.0).clamp(0, 1)

    def score_mols(self, mols, device=None, dtype=torch.float32):
        with torch.no_grad():
            qed_vals=[]; sa_vals=[]; proxy_flags=[]; valid=[]; conn=[]; cs=[]; sc=[]; fps=[]
            for m in mols:
                v=m is not None; c=v and len(Chem.GetMolFrags(m))==1
                valid.append(v); conn.append(c)
                
                if v:
                    try:
                        m = Chem.RemoveHs(m)
                        Chem.SanitizeMol(m)
                    except Exception:
                        v = False
    
                cs.append(canonical_smiles(m) if v else None)
                sc.append(murcko_scaffold_smiles(m) if v else None)
                fps.append(morgan_fp(m) if v else None)
                if not v:
                    qed_vals.append(0.0); sa_vals.append(10.0); proxy_flags.append(False)
                    continue
                qed_vals.append(float(QED.qed(m)))
                sa, used_proxy = self._calc_sa(m)
                sa_vals.append(float(sa)); proxy_flags.append(bool(used_proxy))

            raw_qed=torch.tensor(qed_vals,dtype=dtype,device=device).clamp(0,1)
            raw_sa=torch.tensor(sa_vals,dtype=dtype,device=device)
            sa_score=self._sa_desirability(raw_sa)
            comp_t={"qed":raw_qed,"SA":sa_score}
            if self.aggregate == "linear":
                score=weighted_linear_sum(comp_t,self.component_weights)
            elif self.aggregate == "tchebycheff":
                score=tchebycheff_score(comp_t,self.component_weights)
            else:
                score=weighted_geometric_mean(comp_t,self.component_weights)
            vb=torch.tensor(valid,dtype=torch.bool,device=device)
            cb=torch.tensor(conn,dtype=torch.bool,device=device)
            score=torch.where(vb & cb, score.clamp(0,1), torch.zeros_like(score))
            proxy_t=torch.tensor(proxy_flags,dtype=torch.bool,device=device)
            metadata={
                "official_guacamol":False,
                "objective":"QED_SA",
                "lower_is_better_for_SA":True,
                "SA_definition":"Ertl-Schuffenhauer synthetic accessibility score via RDKit Contrib SA_Score/sascorer; lower is easier to synthesize.",
                "sa_transform":self.sa_transform,
                "sa_center":self.sa_center,
                "sa_k":self.sa_k,
                "component_weights":self.component_weights,
                "aggregate":self.aggregate,
                "used_sa_proxy":proxy_t,
                "geometric_score":weighted_geometric_mean(comp_t,self.component_weights),
                "linear_score":weighted_linear_sum(comp_t,self.component_weights),
                "tchebycheff_score":tchebycheff_score(comp_t,self.component_weights),
                "min_component_score":torch.stack([comp_t["qed"], comp_t["SA"]],dim=1).min(dim=1).values,
            }
            return ScoringResult(
                score=score,
                component_scores=comp_t,
                raw_properties={"QED":raw_qed,"SA":raw_sa},
                feasible=vb&cb,
                severe_violation=(~vb)|(~cb),
                valid=vb,
                connected=cb,
                smiles=cs,
                canonical_smiles=cs,
                scaffolds=sc,
                fps=fps,
                mols=mols,
                metadata=metadata,
            )


class StrainEnergyObjective(BaseObjective):
    """RDKit strain-energy-per-atom objective.

    The raw physical cost is the strain energy per atom returned by
    sot_mol.util.rdkit._compute_single_mol_strain_energy(...). In the existing
    generation-quality logger this is reported as "strain-energy-per-atom".

    Lower strain energy per atom indicates that the generated coordinates are
    closer to a local force-field minimum. The default reward maps this cost to
    a bounded [0, 1] score:

        score = 1 / (1 + max(strain_energy_per_atom, 0) / strain_scale)

    Thus lower strain gives higher reward; failed strain calculations receive
    fail_score, default 0.0.
    """
    name = "strain_energy_per_atom"
    component_names = ["strain_reward"]
    pareto_component_names = ["strain_reward"]

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.score_key = str(self.cfg.get("score_key", "strain_reward"))
        self.component_names = [self.score_key]
        self.pareto_component_names = self.cfg.get("pareto_component_names", [self.score_key])
        self.reward_transform = str(self.cfg.get("reward_transform", "bounded_inverse")).lower()
        self.strain_scale = max(float(self.cfg.get("strain_scale", self.cfg.get("scale", 10.0))), 1e-8)
        self.linear_cutoff = max(float(self.cfg.get("linear_cutoff", 50.0)), 1e-8)
        self.reward_scale = float(self.cfg.get("reward_scale", 1.0))
        self.fail_score = float(self.cfg.get("fail_score", 0.0))
        self.fail_penalty = float(self.cfg.get("fail_penalty", -5.0))
        self.require_connected = bool(self.cfg.get("require_connected", True))
        self.require_strain_success_for_feasible = bool(self.cfg.get("require_strain_success_for_feasible", True))
        self.use_heavy_atom_norm = bool(self.cfg.get("use_heavy_atom_norm", True))

    def _score_from_strain(self, raw_strain: torch.Tensor) -> torch.Tensor:
        x = torch.clamp(raw_strain, min=0.0)
        if self.reward_transform in {"bounded_inverse", "inverse", "one_over_one_plus"}:
            return (1.0 / (1.0 + x / self.strain_scale)).clamp(0, 1)
        if self.reward_transform in {"bounded_exp", "exp", "exponential"}:
            return torch.exp(-x / self.strain_scale).clamp(0, 1)
        if self.reward_transform in {"linear_cutoff", "linear"}:
            return (1.0 - x / self.linear_cutoff).clamp(0, 1)
        if self.reward_transform in {"neg_strain", "negative", "raw_negative"}:
            # Legacy-style unbounded reward. Kept as an option, but not the default.
            return -self.reward_scale * x
        raise ValueError(
            f"Unsupported strain reward_transform={self.reward_transform}; "
            "use bounded_inverse, bounded_exp, linear_cutoff, or neg_strain."
        )

    def _failure_score_tensor(self, shape_like: torch.Tensor) -> torch.Tensor:
        if self.reward_transform in {"neg_strain", "negative", "raw_negative"}:
            return torch.full_like(shape_like, float(self.fail_penalty))
        return torch.full_like(shape_like, float(self.fail_score))

    def score_mols(self, mols, device=None, dtype=torch.float32):
        with torch.no_grad():
            valid=[]; conn=[]; cs=[]; sc=[]; fps=[]
            strain_vals=[]; strain_per_atom_vals=[]; success=[]; heavy_counts=[]; atom_counts=[]; errors=[]

            for m in mols:
                v = m is not None
                c = False
                err = ""
                if v:
                    try:
                        c = len(Chem.GetMolFrags(m)) == 1
                    except Exception as exc:
                        c = False
                        err = f"fragment_check_failed:{repr(exc)[:120]}"

                valid.append(v)
                conn.append(c)
                cs.append(canonical_smiles(m) if v else None)
                sc.append(murcko_scaffold_smiles(m) if v else None)
                fps.append(morgan_fp(m) if v else None)
                heavy_counts.append(float(m.GetNumHeavyAtoms()) if v else 0.0)
                atom_counts.append(float(m.GetNumAtoms()) if v else 0.0)

                if (not v) or (self.require_connected and not c):
                    strain_vals.append(0.0)
                    strain_per_atom_vals.append(0.0)
                    success.append(False)
                    errors.append(err or ("invalid" if not v else "disconnected"))
                    continue

                try:
                    res = _compute_single_mol_strain_energy(m, use_heavy_atom_norm=self.use_heavy_atom_norm)
                    se = res.get("strain_energy", None) if isinstance(res, dict) else None
                    sep = res.get("strain_energy_per_atom", None) if isinstance(res, dict) else None
                    ok = (se is not None) and (sep is not None) and math.isfinite(float(se)) and math.isfinite(float(sep))
                    if ok:
                        strain_vals.append(float(se))
                        strain_per_atom_vals.append(float(sep))
                        success.append(True)
                        errors.append("")
                    else:
                        strain_vals.append(0.0)
                        strain_per_atom_vals.append(0.0)
                        success.append(False)
                        errors.append("strain_energy_failed")
                except Exception as exc:
                    strain_vals.append(0.0)
                    strain_per_atom_vals.append(0.0)
                    success.append(False)
                    errors.append(repr(exc)[:300])

            raw_strain = torch.tensor(strain_per_atom_vals, dtype=dtype, device=device)
            raw_total_strain = torch.tensor(strain_vals, dtype=dtype, device=device)
            vb = torch.tensor(valid, dtype=torch.bool, device=device)
            cb = torch.tensor(conn, dtype=torch.bool, device=device)
            sb = torch.tensor(success, dtype=torch.bool, device=device)
            heavy_t = torch.tensor(heavy_counts, dtype=dtype, device=device)
            atom_t = torch.tensor(atom_counts, dtype=dtype, device=device)

            score = self._score_from_strain(raw_strain)
            fail_score = self._failure_score_tensor(score)
            score = torch.where(vb & cb & sb, score, fail_score)

            feasible = vb & cb
            if self.require_strain_success_for_feasible:
                feasible = feasible & sb

            component_scores = {self.score_key: score}
            raw_properties = {
                "strain_energy_per_atom": raw_strain,
                "strain_energy": raw_total_strain,
                "strain_success": sb.to(dtype=dtype),
                "strain_fail": (~sb).to(dtype=dtype),
                "num_heavy_atoms": heavy_t,
                "num_atoms": atom_t,
            }
            metadata = {
                "official_guacamol": False,
                "objective": "strain_energy_per_atom",
                "reward_transform": self.reward_transform,
                "lower_is_better": True,
                "strain_scale": self.strain_scale,
                "linear_cutoff": self.linear_cutoff,
                "fail_score": self.fail_score,
                "fail_penalty": self.fail_penalty,
                "use_heavy_atom_norm": self.use_heavy_atom_norm,
                "require_connected": self.require_connected,
                "require_strain_success_for_feasible": self.require_strain_success_for_feasible,
                "errors": errors,
                "geometric_score": score,
                "linear_score": score,
                "tchebycheff_score": score,
                "min_component_score": score,
            }
            return ScoringResult(
                score=score,
                component_scores=component_scores,
                raw_properties=raw_properties,
                feasible=feasible,
                severe_violation=(~vb) | (~cb) | (~sb),
                valid=vb,
                connected=cb,
                smiles=cs,
                canonical_smiles=cs,
                scaffolds=sc,
                fps=fps,
                mols=mols,
                metadata=metadata,
            )


class TroglitazoneShapeStrainObjective(BaseObjective):
    """Troglitazone-guided 3D shape and/or total strain-energy objective.

    Modes:
      - mode="strain": optimize total strain_energy, not strain_energy_per_atom.
      - mode="shape": optimize 3D shape similarity to a reference conformer.
      - mode="shape_strain": optimize a weighted aggregate of shape similarity and
        total-strain reward.

    Shape backends:
      - rdkit: rdShapeAlign.AlignMol followed by rdShapeHelpers.ShapeTanimotoDist.
      - openeye_rocs: optional OpenEye ROCS ShapeTanimoto; requires OpenEye tools
        and a valid license.

    Strain reward uses total strain energy:
        strain_reward = 1 / (1 + max(strain_energy, 0) / strain_scale)
    by default. This intentionally differs from StrainEnergyObjective, which uses
    strain_energy_per_atom, because Troglitazone-sized templates are restricted to
    a narrow 50-65 atom-count window.
    """
    name = "troglitazone_shape_strain"
    component_names = ["shape_similarity", "strain_reward"]
    pareto_component_names = ["shape_similarity", "strain_reward"]

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.mode = str(self.cfg.get("mode", "shape_strain")).lower()
        if self.mode not in {"strain", "shape", "shape_strain", "combined"}:
            raise ValueError(f"Unsupported Troglitazone objective mode={self.mode}")
        if self.mode == "combined":
            self.mode = "shape_strain"

        self.target_name = str(self.cfg.get("target_name", "troglitazone"))
        self.target_smiles = str(self.cfg.get("target_smiles", "CC1=C(C2=C(CCC(O2)(C)COC3=CC=C(C=C3)CC4C(=O)NC(=O)S4)C(=C1O)C)C"))
        self.ref_sdf = self.cfg.get("target_sdf") or self.cfg.get("reference_sdf") or self.cfg.get("ref_sdf")

        self.shape_backend = str(self.cfg.get("shape_backend", "rdkit")).lower()
        self.shape_key = str(self.cfg.get("shape_key", "shape_similarity"))
        self.strain_key = str(self.cfg.get("strain_key", "strain_reward"))
        self.score_key = str(self.cfg.get("score_key", "troglitazone_score"))

        self.shape_fail_score = float(self.cfg.get("shape_fail_score", self.cfg.get("fail_score", 0.0)))
        self.strain_fail_score = float(self.cfg.get("strain_fail_score", self.cfg.get("fail_score", 0.0)))
        self.require_connected = bool(self.cfg.get("require_connected", True))
        self.require_shape_success_for_feasible = bool(self.cfg.get("require_shape_success_for_feasible", self.mode in {"shape", "shape_strain"}))
        self.require_strain_success_for_feasible = bool(self.cfg.get("require_strain_success_for_feasible", self.mode in {"strain", "shape_strain"}))

        self.shape_remove_hs = bool(self.cfg.get("shape_remove_hs", True))
        self.shape_use_colors = bool(self.cfg.get("shape_use_colors", False))
        self.shape_opt_param = float(self.cfg.get("shape_opt_param", 1.0))
        self.shape_max_preiters = int(self.cfg.get("shape_max_preiters", 10))
        self.shape_max_postiters = int(self.cfg.get("shape_max_postiters", 30))

        self.strain_reward_transform = str(self.cfg.get("strain_reward_transform", self.cfg.get("reward_transform", "bounded_inverse"))).lower()
        self.strain_scale = max(float(self.cfg.get("strain_scale", self.cfg.get("scale", 100.0))), 1e-8)
        self.strain_linear_cutoff = max(float(self.cfg.get("strain_linear_cutoff", self.cfg.get("linear_cutoff", 500.0))), 1e-8)
        self.strain_reward_scale = float(self.cfg.get("strain_reward_scale", self.cfg.get("reward_scale", 1.0)))
        self.strain_fail_penalty = float(self.cfg.get("strain_fail_penalty", self.cfg.get("fail_penalty", -5.0)))
        self.use_heavy_atom_norm = bool(self.cfg.get("use_heavy_atom_norm", True))

        self.shape_weight = float(self.cfg.get("shape_weight", 0.7))
        self.strain_weight = float(self.cfg.get("strain_weight", 0.3))
        wsum = max(self.shape_weight + self.strain_weight, 1e-8)
        self.shape_weight = self.shape_weight / wsum
        self.strain_weight = self.strain_weight / wsum
        self.aggregate = str(self.cfg.get("aggregate", "linear")).lower()

        if self.mode == "shape":
            self.component_names = [self.shape_key]
            self.pareto_component_names = self.cfg.get("pareto_component_names", [self.shape_key])
        elif self.mode == "strain":
            self.component_names = [self.strain_key]
            self.pareto_component_names = self.cfg.get("pareto_component_names", [self.strain_key])
        else:
            self.component_names = [self.shape_key, self.strain_key]
            self.pareto_component_names = self.cfg.get("pareto_component_names", [self.shape_key, self.strain_key])

        self.ref_mol = None
        if self.mode in {"shape", "shape_strain"}:
            self.ref_mol = self._load_reference_mol()
            self.ref_canonical = canonical_smiles(Chem.RemoveHs(Chem.Mol(self.ref_mol))) if self.ref_mol is not None else None
        else:
            tm = Chem.MolFromSmiles(self.target_smiles)
            self.ref_canonical = canonical_smiles(tm) if tm is not None else None

    def _load_reference_mol(self):
        mol = None
        if self.ref_sdf:
            suppl = Chem.SDMolSupplier(str(self.ref_sdf), removeHs=False, sanitize=False)
            for m in suppl:
                if m is not None:
                    mol = Chem.Mol(m)
                    break
            if mol is None:
                raise ValueError(f"Could not read a valid reference conformer from target_sdf={self.ref_sdf}")
        else:
            mol = Chem.MolFromSmiles(self.target_smiles)
            if mol is None:
                raise ValueError("TroglitazoneShapeStrainObjective needs a valid target_smiles or target_sdf.")
            mol = Chem.AddHs(mol)
            params = AllChem.ETKDGv3()
            params.randomSeed = int(self.cfg.get("shape_ref_embed_seed", 0xC0FFEE))
            if AllChem.EmbedMolecule(mol, params) != 0:
                raise ValueError("No target_sdf was provided and RDKit failed to embed Troglitazone target_smiles.")
            try:
                if AllChem.MMFFHasAllMoleculeParams(mol):
                    AllChem.MMFFOptimizeMolecule(mol, maxIters=int(self.cfg.get("shape_ref_mmff_max_iters", 200)))
                else:
                    AllChem.UFFOptimizeMolecule(mol, maxIters=int(self.cfg.get("shape_ref_uff_max_iters", 200)))
            except Exception:
                pass

        try:
            Chem.SanitizeMol(mol)
        except Exception:
            # SDF files with nonstandard valence can still have useful coordinates;
            # keep the molecule for shape scoring if it has a conformer.
            pass
        if mol.GetNumConformers() == 0:
            raise ValueError(f"Reference molecule for {self.target_name} has no 3D conformer.")
        if self.shape_remove_hs:
            try:
                mol = Chem.RemoveHs(mol, sanitize=False)
            except Exception:
                mol = Chem.RemoveHs(mol)
        return mol

    def _prepare_probe_for_shape(self, mol):
        if mol is None or mol.GetNumConformers() == 0:
            return None, "no_conformer"
        probe = Chem.Mol(mol)
        try:
            Chem.SanitizeMol(probe)
        except Exception as exc:
            return None, f"sanitize_failed:{repr(exc)[:120]}"
        if self.shape_remove_hs:
            try:
                probe = Chem.RemoveHs(probe, sanitize=False)
            except Exception:
                try:
                    probe = Chem.RemoveHs(probe)
                except Exception as exc:
                    return None, f"remove_hs_failed:{repr(exc)[:120]}"
        if probe.GetNumConformers() == 0:
            return None, "no_conformer_after_remove_hs"
        return probe, ""

    def _rdkit_shape_similarity(self, mol):
        probe, err = self._prepare_probe_for_shape(mol)
        if probe is None:
            return 0.0, False, err, 0.0
        try:
            aligned = Chem.Mol(probe)
            align_shape_score, color_score = rdShapeAlign.AlignMol(
                self.ref_mol,
                aligned,
                -1,
                -1,
                bool(self.shape_use_colors),
                float(self.shape_opt_param),
                int(self.shape_max_preiters),
                int(self.shape_max_postiters),
            )
            try:
                sim = 1.0 - float(rdShapeHelpers.ShapeTanimotoDist(self.ref_mol, aligned, -1, -1))
            except Exception:
                sim = float(align_shape_score)
            if not math.isfinite(sim):
                raise RuntimeError("non-finite RDKit shape similarity")
            return max(0.0, min(1.0, float(sim))), True, "", float(align_shape_score)
        except Exception as exc:
            return 0.0, False, repr(exc)[:300], 0.0

    def _openeye_mol_from_rdkit(self, mol):
        from openeye import oechem
        block = Chem.MolToMolBlock(mol)
        ims = oechem.oemolistream()
        ims.SetFormat(oechem.OEFormat_SDF)
        if not ims.openstring(block):
            raise RuntimeError("OpenEye failed to open RDKit mol block string")
        oemol = oechem.OEGraphMol()
        if not oechem.OEReadMolecule(ims, oemol):
            raise RuntimeError("OpenEye failed to read molecule from RDKit mol block")
        return oemol

    def _openeye_rocs_shape_similarity(self, mol):
        probe, err = self._prepare_probe_for_shape(mol)
        if probe is None:
            return 0.0, False, err, 0.0
        try:
            from openeye import oeshape
            ref_oe = self._openeye_mol_from_rdkit(self.ref_mol)
            fit_oe = self._openeye_mol_from_rdkit(probe)
            prep = oeshape.OEOverlapPrep()
            prep.Prep(ref_oe)
            prep.Prep(fit_oe)
            overlay = oeshape.OEOverlay()
            overlay.SetupRef(ref_oe)
            score = oeshape.OEBestOverlayScore()
            ok = overlay.BestOverlay(score, fit_oe)
            if ok is False:
                raise RuntimeError("OpenEye ROCS BestOverlay returned False")
            sim = float(score.GetShapeTanimoto())
            if not math.isfinite(sim):
                raise RuntimeError("non-finite OpenEye ShapeTanimoto")
            return max(0.0, min(1.0, sim)), True, "", sim
        except Exception as exc:
            return 0.0, False, repr(exc)[:300], 0.0

    def _shape_similarity(self, mol):
        if self.shape_backend in {"rdkit", "rdkit_shape", "rdshape"}:
            return self._rdkit_shape_similarity(mol)
        if self.shape_backend in {"openeye", "openeye_rocs", "rocs"}:
            return self._openeye_rocs_shape_similarity(mol)
        return 0.0, False, f"unsupported_shape_backend:{self.shape_backend}", 0.0

    def _score_from_total_strain(self, total_strain: torch.Tensor) -> torch.Tensor:
        x = torch.clamp(total_strain, min=0.0)
        if self.strain_reward_transform in {"bounded_inverse", "inverse", "one_over_one_plus"}:
            return (1.0 / (1.0 + x / self.strain_scale)).clamp(0, 1)
        if self.strain_reward_transform in {"bounded_exp", "exp", "exponential"}:
            return torch.exp(-x / self.strain_scale).clamp(0, 1)
        if self.strain_reward_transform in {"linear_cutoff", "linear"}:
            return (1.0 - x / self.strain_linear_cutoff).clamp(0, 1)
        if self.strain_reward_transform in {"neg_strain", "negative", "raw_negative"}:
            return -self.strain_reward_scale * x
        raise ValueError(
            f"Unsupported total-strain reward transform={self.strain_reward_transform}; "
            "use bounded_inverse, bounded_exp, linear_cutoff, or neg_strain."
        )

    def _combine_scores(self, shape_score: torch.Tensor, strain_score: torch.Tensor) -> torch.Tensor:
        if self.mode == "shape":
            return shape_score
        if self.mode == "strain":
            return strain_score
        if self.aggregate in {"geometric", "geom", "weighted_geometric"}:
            eps = 1e-8
            return torch.exp(self.shape_weight * torch.log(shape_score.clamp_min(eps)) + self.strain_weight * torch.log(strain_score.clamp_min(eps))).clamp(0, 1)
        if self.aggregate in {"min", "minimum"}:
            return torch.minimum(shape_score, strain_score).clamp(0, 1)
        return (self.shape_weight * shape_score + self.strain_weight * strain_score).clamp(0, 1)

    def score_mols(self, mols, device=None, dtype=torch.float32):
        with torch.no_grad():
            valid=[]; conn=[]; cs=[]; sc=[]; fps=[]
            shape_vals=[]; shape_success=[]; shape_errors=[]; shape_align_scores=[]
            strain_vals=[]; strain_per_atom_vals=[]; strain_success=[]; strain_errors=[]
            heavy_counts=[]; atom_counts=[]

            need_shape = self.mode in {"shape", "shape_strain"}
            need_strain = self.mode in {"strain", "shape_strain"}

            for m in mols:
                v = m is not None
                c = False
                if v:
                    try:
                        c = len(Chem.GetMolFrags(m)) == 1
                    except Exception:
                        c = False
                valid.append(v)
                conn.append(c)
                cs.append(canonical_smiles(m) if v else None)
                sc.append(murcko_scaffold_smiles(m) if v else None)
                fps.append(morgan_fp(m) if v else None)
                heavy_counts.append(float(m.GetNumHeavyAtoms()) if v else 0.0)
                atom_counts.append(float(m.GetNumAtoms()) if v else 0.0)

                if (not v) or (self.require_connected and not c):
                    shape_vals.append(0.0); shape_success.append(False); shape_errors.append("invalid" if not v else "disconnected"); shape_align_scores.append(0.0)
                    strain_vals.append(0.0); strain_per_atom_vals.append(0.0); strain_success.append(False); strain_errors.append("invalid" if not v else "disconnected")
                    continue

                if need_shape:
                    sv, sok, serr, align_score = self._shape_similarity(m)
                    shape_vals.append(float(sv)); shape_success.append(bool(sok)); shape_errors.append(serr); shape_align_scores.append(float(align_score))
                else:
                    shape_vals.append(0.0); shape_success.append(True); shape_errors.append(""); shape_align_scores.append(0.0)

                if need_strain:
                    try:
                        res = _compute_single_mol_strain_energy(m, use_heavy_atom_norm=self.use_heavy_atom_norm)
                        se = res.get("strain_energy", None) if isinstance(res, dict) else None
                        sep = res.get("strain_energy_per_atom", None) if isinstance(res, dict) else None
                        ok = (se is not None) and math.isfinite(float(se))
                        if ok:
                            strain_vals.append(float(se))
                            strain_per_atom_vals.append(float(sep) if sep is not None and math.isfinite(float(sep)) else 0.0)
                            strain_success.append(True)
                            strain_errors.append("")
                        else:
                            strain_vals.append(0.0); strain_per_atom_vals.append(0.0); strain_success.append(False); strain_errors.append("strain_energy_failed")
                    except Exception as exc:
                        strain_vals.append(0.0); strain_per_atom_vals.append(0.0); strain_success.append(False); strain_errors.append(repr(exc)[:300])
                else:
                    strain_vals.append(0.0); strain_per_atom_vals.append(0.0); strain_success.append(True); strain_errors.append("")

            raw_shape = torch.tensor(shape_vals, dtype=dtype, device=device).clamp(0, 1)
            raw_strain = torch.tensor(strain_vals, dtype=dtype, device=device)
            raw_strain_pa = torch.tensor(strain_per_atom_vals, dtype=dtype, device=device)
            vb = torch.tensor(valid, dtype=torch.bool, device=device)
            cb = torch.tensor(conn, dtype=torch.bool, device=device)
            shape_ok = torch.tensor(shape_success, dtype=torch.bool, device=device)
            strain_ok = torch.tensor(strain_success, dtype=torch.bool, device=device)
            heavy_t = torch.tensor(heavy_counts, dtype=dtype, device=device)
            atom_t = torch.tensor(atom_counts, dtype=dtype, device=device)
            align_t = torch.tensor(shape_align_scores, dtype=dtype, device=device)

            shape_score = torch.where(shape_ok, raw_shape, torch.full_like(raw_shape, self.shape_fail_score))
            strain_score = self._score_from_total_strain(raw_strain)
            if self.strain_reward_transform in {"neg_strain", "negative", "raw_negative"}:
                strain_fail = torch.full_like(strain_score, self.strain_fail_penalty)
            else:
                strain_fail = torch.full_like(strain_score, self.strain_fail_score)
            strain_score = torch.where(strain_ok, strain_score, strain_fail)

            score = self._combine_scores(shape_score, strain_score)

            feasible = vb & cb
            if self.require_shape_success_for_feasible:
                feasible = feasible & shape_ok
            if self.require_strain_success_for_feasible:
                feasible = feasible & strain_ok
            score = torch.where(feasible, score, torch.zeros_like(score))

            component_scores = {}
            if self.mode in {"shape", "shape_strain"}:
                component_scores[self.shape_key] = shape_score
            if self.mode in {"strain", "shape_strain"}:
                component_scores[self.strain_key] = strain_score

            raw_properties = {
                "shape_similarity": raw_shape,
                "shape_success": shape_ok.to(dtype=dtype),
                "shape_fail": (~shape_ok).to(dtype=dtype),
                "rdkit_shape_align_score": align_t,
                "strain_energy": raw_strain,
                "strain_energy_per_atom": raw_strain_pa,
                "strain_success": strain_ok.to(dtype=dtype),
                "strain_fail": (~strain_ok).to(dtype=dtype),
                "num_heavy_atoms": heavy_t,
                "num_atoms": atom_t,
            }
            metadata = {
                "official_guacamol": False,
                "objective": f"troglitazone_{self.mode}",
                "mode": self.mode,
                "target_name": self.target_name,
                "target_sdf": str(self.ref_sdf) if self.ref_sdf else None,
                "target_smiles": self.target_smiles,
                "reference_canonical_smiles": self.ref_canonical,
                "shape_backend": self.shape_backend,
                "shape_remove_hs": self.shape_remove_hs,
                "shape_errors": shape_errors,
                "strain_errors": strain_errors,
                "lower_strain_is_better": True,
                "strain_uses_total_energy": True,
                "strain_scale": self.strain_scale,
                "strain_reward_transform": self.strain_reward_transform,
                "aggregate": self.aggregate,
                "shape_weight": self.shape_weight,
                "strain_weight": self.strain_weight,
                "geometric_score": torch.exp(self.shape_weight * torch.log(shape_score.clamp_min(1e-8)) + self.strain_weight * torch.log(strain_score.clamp_min(1e-8))).clamp(0, 1) if self.mode == "shape_strain" else score,
                "linear_score": (self.shape_weight * shape_score + self.strain_weight * strain_score).clamp(0, 1) if self.mode == "shape_strain" else score,
                "tchebycheff_score": score,
                "min_component_score": torch.stack(list(component_scores.values()), dim=1).min(dim=1).values if component_scores else score,
            }
            return ScoringResult(
                score=score,
                component_scores=component_scores,
                raw_properties=raw_properties,
                feasible=feasible,
                severe_violation=(~vb) | (~cb) | ((~shape_ok) if self.require_shape_success_for_feasible else torch.zeros_like(vb)) | ((~strain_ok) if self.require_strain_success_for_feasible else torch.zeros_like(vb)),
                valid=vb,
                connected=cb,
                smiles=cs,
                canonical_smiles=cs,
                scaffolds=sc,
                fps=fps,
                mols=mols,
                metadata=metadata,
            )

class MPOObjective(BaseObjective):
    _warned=False
    def __init__(self,name,target_smiles,components,cfg=None):
        super().__init__(cfg); self.name=name; self.component_defs=components; self.component_names=[c[0] for c in components]
        self.pareto_component_names=self.cfg.get("pareto_component_names", self.component_names)
        self.target = Chem.MolFromSmiles(target_smiles)
        self.target_ap=Pairs.GetAtomPairFingerprint(self.target)
        self.ref_canonical=canonical_smiles(self.target)
        self.ap_self=DataStructs.TanimotoSimilarity(self.target_ap, self.target_ap)
    def _official_scores(self, smiles):
        if not self.cfg.get("use_official_guacamol", True): return None
        try:
            import guacamol.standard_benchmarks as sb
            fn = getattr(sb, self.name.lower(), None)
            if fn is None: return None
            obj = fn().objective
            if hasattr(obj, "score_list"):
                out = obj.score_list(smiles)
                return out if isinstance(out, list) else list(out)
            return [obj.score(s) for s in smiles]
        except Exception:
            if not MPOObjective._warned:
                warnings.warn("Using local fallback scorer (official GuacaMol unavailable/API mismatch).")
                MPOObjective._warned=True
            return None
    def score_mols(self,mols,device=None,dtype=torch.float32):
        with torch.no_grad():
            valid=[]; conn=[]; cs=[]; scaf=[]; fps=[]
            raws={"sim_ranolazine_AP":[],"logP":[],"TPSA":[],"num_F":[]}
            comps={k:[] for k in self.component_names}
            for m in mols:
                v=m is not None; c=v and len(Chem.GetMolFrags(m))==1; valid.append(v); conn.append(c)
                cs.append(canonical_smiles(m) if v else None); scaf.append(murcko_scaffold_smiles(m) if v else None); fps.append(morgan_fp(m) if v else None)
                if not v:
                    for k in raws: raws[k].append(0.0)
                    for k in comps: comps[k].append(0.0)
                    continue
                ap = Pairs.GetAtomPairFingerprint(m)
                sim_ap = DataStructs.TanimotoSimilarity(ap, self.target_ap)
                logp = Crippen.MolLogP(m); tpsa = rdMolDescriptors.CalcTPSA(m); nF = float(sum(1 for a in m.GetAtoms() if a.GetSymbol()=="F"))
                raws["sim_ranolazine_AP"].append(sim_ap); raws["logP"].append(logp); raws["TPSA"].append(tpsa); raws["num_F"].append(nF)
                local={"sim_AP":sim_ap,"logP":logp,"TPSA":tpsa,"num_F":nF,"formula":rdMolDescriptors.CalcMolFormula(m)}
                for n, fn in self.component_defs: comps[n].append(float(fn(local)))
            comp_t={k:torch.tensor(v,dtype=dtype,device=device).clamp(0,1) for k,v in comps.items()}
            raw_t={k:torch.tensor(v,dtype=dtype,device=device) for k,v in raws.items()}
            geo=weighted_geometric_mean(comp_t,self.cfg.get("component_weights"))
            lin=weighted_linear_sum(comp_t,self.cfg.get("component_weights"))
            tch=tchebycheff_score(comp_t,self.cfg.get("component_weights"))
            agg=self.cfg.get("aggregate","geometric")
            score={"geometric":geo,"linear":lin,"tchebycheff":tch}.get(agg,geo)
            official=self._official_scores([s or "" for s in cs]); off=False
            if agg=="official" and official is not None:
                score=torch.tensor(official,dtype=dtype,device=device).clamp(0,1); off=True
            vb=torch.tensor(valid,dtype=torch.bool,device=device); cb=torch.tensor(conn,dtype=torch.bool,device=device)
            metadata={"official_guacamol":off,"using_local_fallback":not off,"reference_canonical_smiles":self.ref_canonical,"ranolazine_AP_self_similarity":float(self.ap_self),"official_score":torch.tensor(official,dtype=dtype,device=device).clamp(0,1) if official is not None else None,"geometric_score":geo,"linear_score":lin,"tchebycheff_score":tch,"min_component_score":torch.stack([comp_t[k] for k in self.pareto_component_names if k in comp_t],dim=1).min(dim=1).values}
            return ScoringResult(score,comp_t,raw_t,vb&cb,(~vb)|(~cb),vb,cb,cs,cs,scaf,fps,mols,metadata)

def build_objective(name, objective_config=None):
    cfg=objective_config or {}; n=(name or "qed").lower()
    if n=="qed": return QEDObjective(cfg)
    if n in {"strain", "strain_energy", "strain_energy_per_atom", "strain_stability", "strain_reward", "rdkit_strain"}: return StrainEnergyObjective(cfg)
    if n in {"strain_energy_total", "total_strain_energy", "troglitazone_strain", "troglitazone_strain_energy", "troglitazone_strain_energy_total"}:
        local_cfg = {"mode": "strain", "score_key": "strain_reward", "strain_key": "strain_reward", **cfg}
        return TroglitazoneShapeStrainObjective(local_cfg)
    if n in {"troglitazone_shape", "troglitazone_shape_similarity", "shape_similarity_3d", "rdkit_shape", "rocs_shape"}:
        local_cfg = {"mode": "shape", "score_key": "shape_similarity", "shape_key": "shape_similarity", **cfg}
        return TroglitazoneShapeStrainObjective(local_cfg)
    if n in {"troglitazone_shape_strain", "troglitazone_shape_plus_strain", "shape_strain", "shape_strain_3d"}:
        local_cfg = {"mode": "shape_strain", "score_key": "troglitazone_shape_strain", **cfg}
        return TroglitazoneShapeStrainObjective(local_cfg)
    if n in {"celecoxib_similarity", "celecoxib_sim", "celecoxib_scaffold_hopping"}:
        celecoxib_smiles = "CC1=CC=C(C=C1)C2=CC(=NN2C3=CC=C(C=C3)S(=O)(=O)N)C(F)(F)F"
        local_cfg = {"target_name": "celecoxib", "target_smiles": celecoxib_smiles, "fp_type": "morgan", "radius": 2, "n_bits": 2048, **cfg}
        return TargetSimilarityObjective(local_cfg)
    if n in {"perindopril_similarity_aromatic", "perindopril_aromatic", "perindopril_scaffold_hopping"}:
        perindopril_smiles = "CCC[C@@H](C(=O)OCC)N[C@@H](C)C(=O)N1[C@H]2CCCC[C@H]2C[C@H]1C(=O)O"
        local_cfg = {
            "target_smiles": perindopril_smiles,
            "fp_type": "morgan",
            "radius": 2,
            "n_bits": 2048,
            "similarity_key": "sim_perindopril",
            "aromatic_key": "aromatic_ring_reward",
            "raw_aromatic_key": "num_aromatic_rings",
            "target_aromatic_rings": 2,
            "near_aromatic_rings": [1, 3],
            "near_aromatic_score": 0.5,
            "similarity_weight": 0.8,
            "aromatic_weight": 0.2,
            **cfg,
        }
        return PerindoprilSimilarityAromaticObjective(local_cfg)
    if n in {"target_similarity", "similarity", "tanimoto_similarity"}: return TargetSimilarityObjective(cfg)
    if n in {"psa_min", "psa3d_min", "polar_surface_area_min", "psamin"}: return PSA3DMinObjective(cfg)
    if n in {"qed_sa", "qed_sa_min", "qedsa", "qed_sa_mpo"}: return QEDSAObjective(cfg)
    tasks={"ranolazine_mpo":("Ranolazine_MPO","COc1ccc2nc(S(N)(=O)=O)sc2c1CCN1CCC(CC1)C(O)(c1ccccc1)c1ccccc1",[("sim_ranolazine_AP",lambda p: thresholded(torch.tensor(p["sim_AP"]),0.7)),("logP",lambda p:max_gaussian(torch.tensor(p["logP"]),7,1)),("TPSA",lambda p:max_gaussian(torch.tensor(p["TPSA"]),95,20)),("num_F",lambda p:gaussian(torch.tensor(p["num_F"]),1,1))]),
"osimertinib_mpo":("Osimertinib_MPO","COc1cc(Nc2ncnc3cc(OCCCN4CCOCC4)c(OC)c23)ccc1N(C)C",[("sim_osimertinib_FCFC4",lambda p: thresholded(torch.tensor(p.get("sim_ECFC4",0.0)),0.8)),("sim_osimertinib_ECFC6",lambda p:min_gaussian(torch.tensor(p.get("sim_ECFC6",0.0)),0.85,2)),("TPSA",lambda p:max_gaussian(torch.tensor(p["TPSA"]),100,2)),("logP",lambda p:min_gaussian(torch.tensor(p["logP"]),1,2))])}
    if n in tasks: t=tasks[n]; return MPOObjective(t[0],t[1],t[2],cfg)
    raise ValueError(f"Unknown objective: {name}")
