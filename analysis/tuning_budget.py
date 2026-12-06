#!/usr/bin/env python
"""Tuning budget of each model (inner-loop evaluations per outer fold) and the equalized length grid.

Grids are read from the source files that define them (SOURCES): module-level literals with
`ast.literal_eval`, other names (e.g. distance_family.GRIDS) from the imported module, with the route
per name in `_const_source`. Tuner bodies are parsed to record whether each model's inner loop is
scored at the distance cut or on all valid contacts. Per model the output lists free parameters,
grid points per fold, the largest kernel width, the inner-fold count (median training-set size over
the cohort, capped where the source caps it) and their product, the tuning budget. The script also
checks on the first cached subject that the propagation operator with steps = 0 equals the Gaussian
kernel exp(-D^2 / 2 sigma^2), and measures the distance distribution of scored contacts at cuts
0 / 40 / 60 mm. `equalised_budget` gives the shared length grid (5-150 mm) for every length-scale
parameter of every model, read by model_comparison.py.

    python3 analysis/tuning_budget.py

Writes reports/results/TUNING_BUDGET.json.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

import loso as L  # noqa: E402
import propagation_operator as OP  # noqa: E402
import provenance_stamp as P  # noqa: E402
from data.ccep_pipeline import CCEPSubject  # noqa: E402
from cache_contract import declare  # noqa: E402

OUT = ROOT / "reports" / "results"
EXP = ROOT / "analysis"
DUP = {"4457/sub-1", "4457/sub-2", "4457/sub-4", "3708/sub-01"}

SOURCES = {
    "operator": EXP / "propagation_operator.py",
    "family": EXP / "distance_family.py",
    "ladder": EXP / "model_ladder.py",
    "distance_tuner": EXP / "distance_tuner.py",
    "loso": EXP / "loso.py",
}


# ---------------------------------------------------------------- source parsing


def _module_consts(path):
    """Module-level constants of a source file, by name.

    Literals are read with `ast.literal_eval`, so no code runs. Names built by comprehension
    (`distance_family.GRIDS`) cannot be literal-evaluated and are taken from the imported module's
    attribute instead. The route taken for each name is recorded in `_const_source`.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mod = _import_for(path)
    out, how = {}, {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        tgt = node.targets[0]
        if not isinstance(tgt, ast.Name):
            continue
        try:
            out[tgt.id] = ast.literal_eval(node.value)
            how[tgt.id] = "ast_literal"
        except (ValueError, SyntaxError):
            if mod is not None and hasattr(mod, tgt.id):
                out[tgt.id] = getattr(mod, tgt.id)
                how[tgt.id] = "imported_attribute"
    out["_const_source"] = how
    return out


_MODULES = {}


def _import_for(path):
    """Import the module a source path defines, once, for names AST cannot evaluate."""
    name = path.stem
    if name not in _MODULES:
        try:
            _MODULES[name] = __import__(name)
        except Exception:
            _MODULES[name] = None
    return _MODULES[name]


def _func_src(path, name):
    """Source segment of a top-level or nested function, by name. First match wins."""
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return ast.get_source_segment(src, node), node.lineno
    return None, None


def _scores_at_cut(body):
    """Whether a tuner scores at the distance cut or on all valid contacts.

    True if a line with `_valid_mask` also has a `>= cut` distance term; returns (bool, that line).
    """
    if body is None:
        return None, None
    for line in body.splitlines():
        s = line.strip()
        if "_valid_mask" in s and ">=" in s and "cut" in s:
            return True, s
        if "_valid_mask" in s and "mj" in s and ">=" in s:
            return True, s
    for line in body.splitlines():
        s = line.strip()
        if "_valid_mask" in s:
            return False, s
    return None, None


def _grid_size(spec):
    return len(spec) if isinstance(spec, (list, tuple)) else None


# ---------------------------------------------------------------- per-model grids


def audit_arms():
    """Per-model tuning description: parameters, grid size, largest width, inner-fold cap, fit region."""
    op = _module_consts(SOURCES["operator"])
    fam = _module_consts(SOURCES["family"])
    rep = _module_consts(SOURCES["ladder"])
    reg = _module_consts(SOURCES["distance_tuner"])
    lo = _module_consts(SOURCES["loso"])

    # Propagation operator: joint search over four grids, with alpha set to 0.0 when steps == 0, so
    # count the configurations the loop evaluates rather than the full product.
    n_sigma, n_step = len(op["SIGMA_GRID"]), len(op["STEP_GRID"])
    n_alpha, n_mode = len(op["ALPHA_GRID"]), len(op["MODE_GRID"])
    per_mode_sigma = sum(1 if s == 0 else n_alpha for s in op["STEP_GRID"])
    op_grid = n_mode * n_sigma * per_mode_sigma
    op_distinct = op_grid  # every (sigma, alpha, steps, mode) key is distinct in `agg`
    # Functionally distinct configurations: at steps == 0 the prediction depends on sigma only.
    op_functional = n_sigma * (1 + n_mode * sum(1 for s in op["STEP_GRID"] if s > 0) * n_alpha)

    bp_src, bp_line = _func_src(SOURCES["operator"], "_best_params")
    op_at_cut, op_mask_line = _scores_at_cut(bp_src)

    tf_src, tf_line = _func_src(SOURCES["ladder"], "_tune_family")
    fam_at_cut, fam_mask_line = _scores_at_cut(tf_src)

    fs_src, fs_line = _func_src(SOURCES["distance_tuner"], "far_tune")
    reg_at_cut, reg_mask_line = _scores_at_cut(fs_src)

    families_defined = sorted(fam["GRIDS"].keys())
    families_run = list(rep.get("FAMILIES", []))

    arms = {}

    arms["operator_v2"] = {
        "source": f"{SOURCES['operator'].name}:{bp_line} (_best_params)",
        "free_params": 4,
        "param_names": ["sigma", "alpha", "steps", "mode"],
        "search": "joint",
        "grid_points_per_fold": op_grid,
        "grid_points_functionally_distinct": op_functional,
        "grid_detail": {"SIGMA_GRID": op["SIGMA_GRID"], "ALPHA_GRID": op["ALPHA_GRID"],
                        "STEP_GRID": op["STEP_GRID"], "MODE_GRID": op["MODE_GRID"]},
        "kernel_width_max_mm": max(op["SIGMA_GRID"]),
        "inner_folds": "all_training_sites",
        "inner_folds_capped_at": None,
        "tuned_at_scoring_cut": op_at_cut,
        "tuner_mask_line": op_mask_line,
        "n_model_families": 1,
    }

    for f in families_defined:
        run = f in families_run
        arms[f"family_{f}"] = {
            "source": f"{SOURCES['family'].name}:GRIDS[{f!r}]",
            "free_params": len(fam["GRIDS"][f][0]) if fam["GRIDS"][f] else 0,
            "param_names": sorted(fam["GRIDS"][f][0].keys()) if fam["GRIDS"][f] else [],
            "search": "joint",
            "grid_points_per_fold": _grid_size(fam["GRIDS"][f]),
            "grid_points_functionally_distinct": _grid_size(fam["GRIDS"][f]),
            "grid_detail": {"GRIDS": fam["GRIDS"][f]},
            "kernel_width_max_mm": _max_width(f, fam["GRIDS"][f]),
            "inner_folds": f"capped at MAX_INNER={rep.get('MAX_INNER')}",
            "inner_folds_capped_at": rep.get("MAX_INNER"),
            "tuned_at_scoring_cut": fam_at_cut,
            "tuner_mask_line": fam_mask_line,
            "n_model_families": 1,
            "_run_in_ladder": run,
        }

    arms["distance_retuned"] = {
        "source": f"{SOURCES['distance_tuner'].name}:far_tune (SIGMA_FAR)",
        "free_params": 1, "param_names": ["sigma"], "search": "joint",
        "grid_points_per_fold": len(reg["SIGMA_FAR"]),
        "grid_points_functionally_distinct": len(reg["SIGMA_FAR"]),
        "grid_detail": {"SIGMA_FAR": reg["SIGMA_FAR"]},
        "kernel_width_max_mm": max(reg["SIGMA_FAR"]),
        "inner_folds": "all_training_sites", "inner_folds_capped_at": None,
        "tuned_at_scoring_cut": reg_at_cut, "tuner_mask_line": reg_mask_line,
        "n_model_families": 1,
    }
    arms["exponential"] = {
        "source": f"{SOURCES['distance_tuner'].name}:far_tune (LAM_FAR)",
        "free_params": 1, "param_names": ["lam"], "search": "joint",
        "grid_points_per_fold": len(reg["LAM_FAR"]),
        "grid_points_functionally_distinct": len(reg["LAM_FAR"]),
        "grid_detail": {"LAM_FAR": reg["LAM_FAR"]},
        "kernel_width_max_mm": max(reg["LAM_FAR"]),
        "inner_folds": "all_training_sites", "inner_folds_capped_at": None,
        "tuned_at_scoring_cut": reg_at_cut, "tuner_mask_line": reg_mask_line,
        "n_model_families": 1,
    }

    # combo: sigma and tau tuned separately, then beta given both (greedy search).
    combo_grid = len(lo["SIGMA_GRID"]) + len(lo["TAU_GRID"]) + len(lo["BETA_GRID"])
    combo_joint = len(lo["SIGMA_GRID"]) * len(lo["TAU_GRID"]) * len(lo["BETA_GRID"])
    cb_at_cut, cb_mask_line = _combo_fit_region()
    arms["combo"] = {
        "source": f"{SOURCES['ladder'].name} (sig_full/tau/beta via L._tune)",
        "free_params": 3, "param_names": ["sigma", "tau", "beta"],
        "search": "greedy",
        "grid_points_per_fold": combo_grid,
        "grid_points_if_joint": combo_joint,
        "grid_points_functionally_distinct": combo_grid,
        "grid_detail": {"SIGMA_GRID": lo["SIGMA_GRID"], "TAU_GRID": lo["TAU_GRID"],
                        "BETA_GRID": lo["BETA_GRID"]},
        "kernel_width_max_mm": max(lo["SIGMA_GRID"]),
        "inner_folds": "all_training_sites", "inner_folds_capped_at": None,
        "tuned_at_scoring_cut": cb_at_cut, "tuner_mask_line": cb_mask_line,
        "n_model_families": 1,
    }
    return arms, {"families_defined": families_defined, "families_run": families_run,
                  "MAX_INNER": rep.get("MAX_INNER")}


def _max_width(name, grid):
    """Largest length-scale in a family's grid, in mm, where the parameter is a length.

    powerlaw's `g` is an exponent, not a length, so it has no width and returns None. twocomp's
    reach is its slower component, l2.
    """
    if name == "twocomp":
        return max(p["l2"] for p in grid)
    key = {"gaussian": "s", "exponential": "lam", "matern32": "l", "gravity": "lam"}.get(name)
    if key is None:
        return None
    return max(p[key] for p in grid)


def _combo_fit_region():
    """Whether combo's beta is tuned at the cut. Searches model_ladder.py for a `predict_combo` call
    whose mask argument is a `_valid_mask(...)` call (all valid contacts, no distance cut) and returns
    (False, that call) if one is found.
    """
    src = SOURCES["ladder"].read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "predict_combo"):
            continue
        for arg in node.args:
            if (isinstance(arg, ast.Call) and isinstance(arg.func, ast.Attribute)
                    and arg.func.attr == "_valid_mask"):
                seg = ast.get_source_segment(src, node)
                return False, " ".join(seg.split()) if seg else None
    return None, None


# ---------------------------------------------------------------- operator / Gaussian nesting


def check_nesting():
    """Check that the operator prediction at steps == 0 equals exp(-D^2 / 2 sigma^2).

    Evaluated for every sigma and mode of the operator grid on the first cached subject. If it holds,
    family_gaussian is a submodel of the propagation operator over a common sigma grid.
    """
    caches = [p for ds in L.DATASETS for p in sorted((L.PROCESSED / ds).glob("sub-*.npz"))]
    if not caches:
        return {"checked": False, "reason": "no cache"}
    cs = CCEPSubject.load(str(caches[0]))
    sites = np.arange(len(cs.sites))
    keep = sites[(np.isfinite(cs.reliability)) & (cs.reliability >= L.REL_MIN)]
    if len(keep) < 6:
        return {"checked": False, "reason": "subject has too few reliable sites"}
    test_i = int(keep[0])
    train = [int(t) for t in keep if t != test_i]
    D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[test_i][None], axis=1)
    worst = 0.0
    for sigma in OP.SIGMA_GRID:
        for mode in OP.MODE_GRID:
            y = OP.predict_operator_v2(cs, test_i, train, sigma, 0.5, 0, mode)
            g = np.exp(-(D ** 2) / (2 * sigma ** 2))
            worst = max(worst, float(np.nanmax(np.abs(y - g))))
    return {"checked": True, "subject": caches[0].parent.name + "/" + caches[0].stem,
            "max_abs_deviation": worst, "nests_gaussian": bool(worst < 1e-12),
            "_meaning": "the propagation operator with steps=0 is the Gaussian kernel, so "
                        "family_gaussian is a submodel of it over a common sigma grid."}


# ---------------------------------------------------------------- cohort scale


def scored_geometry():
    """Distance distribution of scored contacts at each cut, over the cohort (DUP excluded).

    Scored contacts are valid contacts >= cut from the held-out pair in folds with >= 8 of them.
    Reports the median, 90th, 99th percentile and maximum distance and the fractions beyond 50 and
    100 mm.
    """
    out = {}
    for cut in (0.0, 40.0, 60.0):
        d_all = []
        for ds in L.DATASETS:
            for p in sorted((L.PROCESSED / ds).glob("sub-*.npz")):
                if f"{ds[-4:]}/{p.stem}" in DUP:
                    continue
                cs = CCEPSubject.load(str(p))
                rel = cs.reliability
                keep = np.arange(len(cs.sites))[(np.isfinite(rel)) & (rel >= L.REL_MIN)]
                if len(keep) < 6:
                    continue
                for test_i in keep:
                    train = [int(t) for t in keep if t != test_i]
                    base = L._valid_mask(cs, int(test_i), train)
                    D = np.linalg.norm(cs.contact_xyz - cs.stim_xyz[int(test_i)][None], axis=1)
                    m = base & np.isfinite(D) & (D >= cut)
                    if m.sum() < 8:
                        continue
                    d_all.append(D[m])
        v = np.concatenate(d_all)
        out[str(int(cut))] = {
            "n_scored_contact_evaluations": int(v.size),
            "median_mm": float(np.median(v)),
            "p90_mm": float(np.percentile(v, 90)),
            "p99_mm": float(np.percentile(v, 99)),
            "max_mm": float(v.max()),
            "frac_beyond_50mm": float((v > 50).mean()),
            "frac_beyond_100mm": float((v > 100).mean()),
        }
    return out


def cohort_training_sizes():
    """Training sites per outer fold (reliable sites minus one) over the cohort: median, IQR, range.
    Each training site is one inner fold, so a model's budget is grid points x inner folds."""
    rows = {}
    for ds in L.DATASETS:
        for p in sorted((L.PROCESSED / ds).glob("sub-*.npz")):
            key = f"{ds[-4:]}/{p.stem}"
            if key in DUP:
                continue
            cs = CCEPSubject.load(str(p))
            rel = cs.reliability
            n_keep = int(((np.isfinite(rel)) & (rel >= L.REL_MIN)).sum())
            if n_keep < 6:
                continue
            rows[key] = n_keep - 1          # training sites in one outer fold
    v = np.array(sorted(rows.values()), float)
    return {"n_subjects": len(rows), "median_training_sites": float(np.median(v)),
            "iqr": [float(np.percentile(v, 25)), float(np.percentile(v, 75))],
            "min": float(v.min()), "max": float(v.max())}


# ---------------------------------------------------------------- evaluations per fold


def evaluations_per_fold(arms, cohort):
    """grid_points x inner_folds, with the cap applied where the source applies it."""
    med = cohort["median_training_sites"]
    out = {}
    for name, a in arms.items():
        cap = a["inner_folds_capped_at"]
        inner = min(med, cap) if cap else med
        out[name] = {"grid_points": a["grid_points_per_fold"], "inner_folds": inner,
                     "evaluations_per_outer_fold": a["grid_points_per_fold"] * inner}
    return out


def main():
    declare("cache_main", script="tuning_budget.py")  # records the cache this script's outputs come from
    OUT.mkdir(parents=True, exist_ok=True)
    arms, fam_meta = audit_arms()
    cohort = cohort_training_sizes()
    evals = evaluations_per_fold(arms, cohort)
    nesting = check_nesting()
    geom = scored_geometry()

    op = evals["operator_v2"]["evaluations_per_outer_fold"]
    fg = evals["family_gaussian"]["evaluations_per_outer_fold"]

    asym = {
        "operator_vs_family_gaussian_evaluation_ratio": round(op / fg, 2) if fg else None,
        "operator_vs_family_gaussian_grid_ratio":
            round(arms["operator_v2"]["grid_points_per_fold"]
                  / arms["family_gaussian"]["grid_points_per_fold"], 2),
        "operator_vs_family_gaussian_inner_ratio":
            round(evals["operator_v2"]["inner_folds"] / evals["family_gaussian"]["inner_folds"], 2),
        "families_not_in_ladder":
            sorted(set(fam_meta["families_defined"]) - set(fam_meta["families_run"])),
        "kernel_width_max_mm": {k: v["kernel_width_max_mm"] for k, v in arms.items()
                                if v["kernel_width_max_mm"] is not None},
        "arms_tuned_off_the_scoring_region":
            sorted(k for k, v in arms.items() if v["tuned_at_scoring_cut"] is False),
    }

    findings = []
    if asym["operator_vs_family_gaussian_evaluation_ratio"] and \
            asym["operator_vs_family_gaussian_evaluation_ratio"] > 1:
        findings.append(
            f"OPERATOR-FAVORING: operator_v2 spends "
            f"{asym['operator_vs_family_gaussian_evaluation_ratio']}x more inner-loop evaluations "
            f"per outer fold than family_gaussian "
            f"({asym['operator_vs_family_gaussian_grid_ratio']}x the grid, "
            f"{asym['operator_vs_family_gaussian_inner_ratio']}x the inner folds). "
            f"MAX_INNER={fam_meta['MAX_INNER']} applies to the families and not to the operator.")
    if asym["families_not_in_ladder"]:
        findings.append(
            f"OPERATOR-FAVORING: the model ladder runs "
            f"{len(fam_meta['families_run'])} of {len(fam_meta['families_defined'])} defined "
            f"families; {asym['families_not_in_ladder']} are not run, so the "
            f"baselines have fewer model forms to choose from than the operator.")
    reg_w = arms["distance_retuned"]["kernel_width_max_mm"]
    op_w = arms["operator_v2"]["kernel_width_max_mm"]
    if op_w < reg_w:
        findings.append(
            f"BASELINE-FAVORING: the operator's seed-width grid ends at {op_w} mm while the "
            f"distance_retuned grid reaches {reg_w} mm. Beyond the 40 mm cut scored contacts lie "
            f"40-{reg_w} mm from the stimulated pair, beyond the operator's widest seed kernel.")
    off = asym["arms_tuned_off_the_scoring_region"]
    if off:
        findings.append(
            f"BASELINE-FAVORING: {off} are tuned on all valid contacts while the families are "
            f"tuned at the cut they are scored at.")
    if nesting.get("nests_gaussian"):
        findings.append(
            "NESTING: operator_v2 with steps=0 reproduces exp(-D^2/2s^2) to "
            f"{nesting['max_abs_deviation']:.2e}. family_gaussian is a strict submodel, so the "
            "operator has more free parameters than this arm.")

    # Scored-contact geometry at the 40 mm cut, which the equalized length grid has to cover.
    g40 = geom["40"]
    findings.append(
        f"GEOMETRY: at the 40 mm cut the scored contacts reach a 99th percentile of "
        f"{g40['p99_mm']:.0f} mm and a max of {g40['max_mm']:.0f} mm, with "
        f"{100 * g40['frac_beyond_50mm']:.1f}% beyond 50 mm. A grid whose widest setting is 50 mm "
        f"cannot reach the upper {100 * g40['frac_beyond_50mm']:.1f}% of what it is scored on.")

    equalised = {
        "_derivation": f"scored contacts at the 40 mm cut reach a 99th percentile of "
                       f"{g40['p99_mm']:.0f} mm; the length grid extends to 150 mm for every "
                       f"length-scale parameter on every arm to cover this range.",
        "length_grid_mm": [5, 10, 15, 20, 30, 50, 75, 100, 125, 150],
        "applies_to": {"operator_v2": "SIGMA_GRID", "family_gaussian": "s",
                       "family_matern32": "l", "family_exponential": "lam",
                       "family_gravity": "lam", "family_twocomp": "l2",
                       "combo": "sigma", "distance_retuned": "sigma", "exponential": "lam"},
        "inner_folds": "uncapped on every arm, or one common cap on every arm, never a cap "
                       "on the families alone",
        "families_added": ["powerlaw", "twocomp"],
        "search": "joint on every arm; combo's greedy (sigma, tau, beta) becomes a joint search",
        "fit_region": "every arm tuned at the cut it is scored at; this creates combo_farfit and "
                      "operator_farfit",
        "_direction": "budgets are equalized upward: the smaller budget is raised to the larger "
                      "rather than the larger lowered",
    }

    doc = {
        "_design": {
            "question": "Is the inner-loop tuning budget the same for every arm?",
            "measurement": "grid points per fold x inner folds, per arm, parsed from source",
            "direction_rule": "an asymmetry is removed by equalizing upward, whichever arm it "
                              "favors: the smaller budget is raised to match the larger one.",
        },
        "arms": arms,
        "families": fam_meta,
        "cohort": cohort,
        "scored_geometry": geom,
        "evaluations_per_outer_fold": evals,
        "asymmetry": asym,
        "nesting_check": nesting,
        "equalised_budget": equalised,
        "findings": findings,
        "provenance": P.provenance(__file__, n_loaded=cohort["n_subjects"],
                                   n_scored=cohort["n_subjects"], cache=L.PROCESSED),
    }
    (OUT / "TUNING_BUDGET.json").write_text(json.dumps(doc, indent=2))

    print(f"\n{'arm':24s} {'params':>7s} {'grid':>6s} {'inner':>7s} {'evals':>9s} "
          f"{'max mm':>7s}  at cut?")
    for name in sorted(arms, key=lambda k: -evals[k]["evaluations_per_outer_fold"]):
        a, e = arms[name], evals[name]
        w = a["kernel_width_max_mm"]
        print(f"{name:24s} {a['free_params']:>7d} {a['grid_points_per_fold']:>6d} "
              f"{e['inner_folds']:>7.0f} {e['evaluations_per_outer_fold']:>9.0f} "
              f"{('-' if w is None else w):>7}  {a['tuned_at_scoring_cut']}")
    print()
    for f in findings:
        print(" *", f, "\n")
    print(f"-> {OUT / 'TUNING_BUDGET.json'}")


if __name__ == "__main__":
    main()
