"""Reproduce and extend the manuscript analyses from the supplied archives.

The script is intentionally model-free.  It reads the Phase-1 JSONL package,
the Phase-2 records/manifests, the WS4 attacker/evaluator output, and the WS5
synthetic records.  It writes a machine-readable audit plus the complete
90-cell inclusion matrix used by the revised paper.

Usage:
    python audit/analyze_archives.py
    python audit/analyze_archives.py --bootstrap 10000
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, rankdata, spearmanr


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PHASE1 = ROOT / "phase1" / "records"
DEFAULT_CODE = ROOT / "reported_code"
DEFAULT_CODE_ZIP = None


def _jsonl_files(path: Path) -> list[Path]:
    return sorted(path.glob("*.jsonl"))


def load_jsonl_dir(path: Path) -> list[dict]:
    rows: list[dict] = []
    for file in _jsonl_files(path):
        with file.open(encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
    return rows


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def rho(rows: list[dict], x: str, y: str) -> dict:
    used = [row for row in rows if row.get(x) is not None and row.get(y) is not None]
    value, p = spearmanr([row[x] for row in used], [row[y] for row in used])
    return {"rho": float(value), "p_naive": float(p), "n": len(used)}


def permutation_kendall(
    rows: list[dict], x: str, y: str, *, n_perm: int, seed: int
) -> dict:
    """Two-sided permutation test for a pooled Kendall tau-b statistic."""
    used = [row for row in rows if row.get(x) is not None and row.get(y) is not None]
    x_values = np.asarray([row[x] for row in used], dtype=float)
    y_values = np.asarray([row[y] for row in used], dtype=float)
    observed = float(kendalltau(x_values, y_values).statistic)
    rng = np.random.default_rng(seed)
    exceedances = 0
    for _ in range(n_perm):
        value = float(kendalltau(x_values, rng.permutation(y_values)).statistic)
        exceedances += abs(value) >= abs(observed)
    return {
        "tau_b": observed,
        "p_two_sided": (exceedances + 1) / (n_perm + 1),
        "n_perm": n_perm,
        "n": len(used),
        "seed": seed,
    }


def _pair_counts(rows: list[dict], x: str, y: str) -> tuple[int, int, int, int]:
    """Return concordant, discordant, x-tied, and y-tied pair counts."""
    concordant = discordant = tied_x = tied_y = 0
    for i, left in enumerate(rows):
        for right in rows[i + 1:]:
            dx = np.sign(float(left[x]) - float(right[x]))
            dy = np.sign(float(left[y]) - float(right[y]))
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tied_x += 1
            elif dy == 0:
                tied_y += 1
            elif dx == dy:
                concordant += 1
            else:
                discordant += 1
    return concordant, discordant, tied_x, tied_y


def _tau_from_counts(counts: tuple[int, int, int, int]) -> float | None:
    concordant, discordant, tied_x, tied_y = counts
    denominator = math.sqrt(
        (concordant + discordant + tied_x)
        * (concordant + discordant + tied_y)
    )
    if denominator == 0:
        return None
    return float((concordant - discordant) / denominator)


def stratified_kendall(rows: list[dict], x: str, y: str, strata) -> dict:
    """Pool only pair comparisons made within the supplied strata."""
    groups: dict[object, list[dict]] = defaultdict(list)
    for row in rows:
        if row.get(x) is not None and row.get(y) is not None:
            groups[strata(row)].append(row)
    counts = np.zeros(4, dtype=np.int64)
    group_taus: list[float] = []
    for group in groups.values():
        group_counts = _pair_counts(group, x, y)
        counts += np.asarray(group_counts, dtype=np.int64)
        value = _tau_from_counts(group_counts)
        if value is not None:
            group_taus.append(value)
    tau = _tau_from_counts(tuple(int(value) for value in counts))
    return {
        "tau_b": tau,
        "pair_counts": {
            "concordant": int(counts[0]), "discordant": int(counts[1]),
            "tied_x_only": int(counts[2]), "tied_y_only": int(counts[3]),
        },
        "n_strata": len(groups),
        "n_defined_strata": len(group_taus),
        "median_stratum_tau": None if not group_taus else float(np.median(group_taus)),
        "q25_stratum_tau": None if not group_taus else float(np.percentile(group_taus, 25)),
        "q75_stratum_tau": None if not group_taus else float(np.percentile(group_taus, 75)),
        "fraction_positive_strata": None if not group_taus else float(
            np.mean(np.asarray(group_taus) > 0)
        ),
    }


def block_bootstrap_stratified_kendall(
    rows: list[dict], x: str, y: str, strata, cluster, *, B: int, seed: int
) -> dict:
    """Bootstrap stratified pair counts by higher-level independent blocks."""
    stratum_groups: dict[object, list[dict]] = defaultdict(list)
    for row in rows:
        stratum_groups[strata(row)].append(row)
    by_cluster: dict[object, np.ndarray] = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    for group in stratum_groups.values():
        cluster_keys = {cluster(row) for row in group}
        if len(cluster_keys) != 1:
            raise ValueError("each stratum must be nested inside one bootstrap cluster")
        by_cluster[next(iter(cluster_keys))] += np.asarray(_pair_counts(group, x, y))
    keys = sorted(by_cluster, key=str)
    rng = np.random.default_rng(seed)
    draws: list[float] = []
    for _ in range(B):
        counts = np.zeros(4, dtype=np.int64)
        for index in rng.integers(0, len(keys), size=len(keys)):
            counts += by_cluster[keys[index]]
        value = _tau_from_counts(tuple(int(item) for item in counts))
        if value is not None:
            draws.append(value)
    point = stratified_kendall(rows, x, y, strata)
    return {
        **point,
        "ci_low": None if not draws else float(np.percentile(draws, 2.5)),
        "ci_high": None if not draws else float(np.percentile(draws, 97.5)),
        "B": len(draws),
        "n_clusters": len(keys),
    }


def stratified_permutation_kendall(
    rows: list[dict], x: str, y: str, strata, *, n_perm: int, seed: int
) -> dict:
    """Shuffle the outcome only within strata and recompute pooled tau-b."""
    used = [row for row in rows if row.get(x) is not None and row.get(y) is not None]
    x_values = np.asarray([row[x] for row in used], dtype=float)
    y_values = np.asarray([row[y] for row in used], dtype=float)
    groups: dict[object, list[int]] = defaultdict(list)
    for index, row in enumerate(used):
        groups[strata(row)].append(index)
    pair_i: list[int] = []
    pair_j: list[int] = []
    for indices in groups.values():
        for offset, left in enumerate(indices):
            for right in indices[offset + 1:]:
                pair_i.append(left)
                pair_j.append(right)
    left_indices = np.asarray(pair_i, dtype=int)
    right_indices = np.asarray(pair_j, dtype=int)
    sign_x = np.sign(x_values[left_indices] - x_values[right_indices])

    def statistic(values: np.ndarray) -> float:
        sign_y = np.sign(values[left_indices] - values[right_indices])
        concordant = np.sum((sign_x != 0) & (sign_y != 0) & (sign_x == sign_y))
        discordant = np.sum((sign_x != 0) & (sign_y != 0) & (sign_x != sign_y))
        tied_x = np.sum((sign_x == 0) & (sign_y != 0))
        tied_y = np.sum((sign_x != 0) & (sign_y == 0))
        value = _tau_from_counts(
            (int(concordant), int(discordant), int(tied_x), int(tied_y))
        )
        if value is None:
            raise ValueError("stratified Kendall statistic is undefined")
        return value

    observed = statistic(y_values)
    rng = np.random.default_rng(seed)
    exceedances = 0
    for _ in range(n_perm):
        permuted = y_values.copy()
        for indices in groups.values():
            permuted[indices] = rng.permutation(permuted[indices])
        exceedances += abs(statistic(permuted)) >= abs(observed)
    return {
        "tau_b": observed,
        "p_two_sided": (exceedances + 1) / (n_perm + 1),
        "n_perm": n_perm,
        "n_strata": len(groups),
        "seed": seed,
    }


def cluster_bootstrap_rho(
    rows: list[dict], x: str, y: str, cluster, *, B: int, seed: int
) -> dict:
    used = [row for row in rows if row.get(x) is not None and row.get(y) is not None]
    groups: dict[object, list[dict]] = defaultdict(list)
    for row in used:
        groups[cluster(row)].append(row)
    keys = sorted(groups, key=str)
    rng = np.random.default_rng(seed)
    draws: list[float] = []
    for _ in range(B):
        sample: list[dict] = []
        for index in rng.integers(0, len(keys), size=len(keys)):
            sample.extend(groups[keys[index]])
        value = spearmanr([row[x] for row in sample], [row[y] for row in sample]).statistic
        if np.isfinite(value):
            draws.append(float(value))
    return {
        **rho(used, x, y),
        "ci_low": float(np.percentile(draws, 2.5)),
        "ci_high": float(np.percentile(draws, 97.5)),
        "B": len(draws),
        "n_clusters": len(keys),
    }


def hierarchical_bootstrap_rho(rows: list[dict], *, B: int, seed: int) -> dict:
    """Resample model, then task within model, then layer within model-task."""
    tree: dict[str, dict[str, dict[int, list[dict]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for row in rows:
        tree[row["model"]][row["task"]][row["layer"]].append(row)
    models = sorted(tree)
    rng = np.random.default_rng(seed)
    draws: list[float] = []
    for _ in range(B):
        sample: list[dict] = []
        for model_index in rng.integers(0, len(models), size=len(models)):
            model = models[model_index]
            tasks = sorted(tree[model])
            for task_index in rng.integers(0, len(tasks), size=len(tasks)):
                task = tasks[task_index]
                layers = sorted(tree[model][task])
                for layer_index in rng.integers(0, len(layers), size=len(layers)):
                    sample.extend(tree[model][task][layers[layer_index]])
        value = spearmanr(
            [row["A"] for row in sample], [row["R_cand"] for row in sample]
        ).statistic
        if np.isfinite(value):
            draws.append(float(value))
    point = rho(rows, "A", "R_cand")
    return {
        **point,
        "ci_low": float(np.percentile(draws, 2.5)),
        "ci_high": float(np.percentile(draws, 97.5)),
        "B": len(draws),
        "n_models": len(models),
        "scheme": "model -> task within model -> layer within model-task",
    }


def aggregate_medians(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    scalar_keys = (
        "A", "R_cand", "R_excl", "R_v1_max", "R_v1_mean", "accuracy",
        "lambda_max", "num_params",
    )
    tvd_keys = ("C_null", "C_cf", "S", "R_null", "R_cf")
    for row in rows:
        key = (row["model"], row["task"], int(row["layer"]), row["arch"])
        for name in scalar_keys:
            if row.get(name) is not None:
                groups[key][name].append(float(row[name]))
        candidate_tvd = row.get("tvd", {}).get("cand", {})
        for name in tvd_keys:
            if candidate_tvd.get(name) is not None:
                groups[key][f"tvd_{name}"].append(float(candidate_tvd[name]))
    output: list[dict] = []
    for (model, task, layer, arch), values in groups.items():
        row = {"model": model, "task": task, "layer": layer, "arch": arch}
        row.update({name: float(statistics.median(items)) for name, items in values.items()})
        row["A_random_null_ratio"] = row["A"] / math.sqrt(
            2.0 / (math.pi * row["num_params"])
        )
        output.append(row)
    return sorted(output, key=lambda row: (row["model"], row["task"], row["layer"], row["arch"]))


def hit_cells(medians: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in medians:
        groups[(row["model"], row["task"], row["layer"])].append(row)
    output = []
    for (model, task, layer), cells in sorted(groups.items()):
        best_a = max(cells, key=lambda row: row["A"])["arch"]
        best_r = max(cells, key=lambda row: row["R_cand"])["arch"]
        output.append(
            {"model": model, "task": task, "layer": layer, "hit": int(best_a == best_r)}
        )
    return output


def block_bootstrap_mean(rows: list[dict], value: str, cluster, *, B: int, seed: int) -> dict:
    groups: dict[object, list[float]] = defaultdict(list)
    for row in rows:
        groups[cluster(row)].append(float(row[value]))
    keys = sorted(groups, key=str)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(B):
        sample: list[float] = []
        for index in rng.integers(0, len(keys), size=len(keys)):
            sample.extend(groups[keys[index]])
        draws.append(float(np.mean(sample)))
    return {
        "estimate": float(np.mean([row[value] for row in rows])),
        "ci_low": float(np.percentile(draws, 2.5)),
        "ci_high": float(np.percentile(draws, 97.5)),
        "B": B,
        "n_clusters": len(keys),
    }


def within_cell_ranks(medians: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in medians:
        groups[(row["model"], row["task"], row["layer"])].append(row)
    output: list[dict] = []
    for _, cells in sorted(groups.items()):
        a_rank = rankdata([row["A"] for row in cells])
        r_rank = rankdata([row["R_cand"] for row in cells])
        for row, a_value, r_value in zip(cells, a_rank, r_rank):
            output.append(
                {
                    "model": row["model"], "task": row["task"], "layer": row["layer"],
                    "arch": row["arch"], "A_rank": float(a_value), "R_rank": float(r_value),
                }
            )
    return output


def phase1_analysis(rows: list[dict]) -> dict:
    outer = defaultdict(set)
    for row in rows:
        outer[(row["model"], row["layer"], row["task"])].add(row["R"])

    def summarize(subset: list[dict]) -> dict:
        values = [float(row["R"]) for row in subset]
        groups: dict[tuple, list[dict]] = defaultdict(list)
        for row in subset:
            groups[(row["model"], row["layer"], row["task"], row["arch"])].append(row)
        aggregate_rows = []
        for key, cell in groups.items():
            methods = {
                method: statistics.median(row["per_method"][method]["R"] for row in cell)
                for method in ("INLP", "RLACE", "AlterRep", "FGSM", "PGD")
            }
            scores = list(methods.values())
            aggregate_rows.append(
                {
                    "A": statistics.median(row["A"] for row in cell),
                    "max_all": max(scores),
                    "mean_all": statistics.mean(scores),
                    "max_projection": max(methods["INLP"], methods["RLACE"]),
                    "mean_projection": statistics.mean((methods["INLP"], methods["RLACE"])),
                    "INLP": methods["INLP"],
                }
            )
        aggregations = {}
        for name in ("max_all", "mean_all", "max_projection", "mean_projection", "INLP"):
            score = [row[name] for row in aggregate_rows]
            aggregations[name] = {
                "min": float(min(score)), "max": float(max(score)),
                "unique_rounded_12dp": len(set(round(value, 12) for value in score)),
                "fraction_equal_1": float(np.mean(np.asarray(score) == 1.0)),
                **rho(aggregate_rows, "A", name),
            }
        return {
            "n_rows": len(subset),
            "n_architecture_cells": len(groups),
            "R_min": min(values), "R_median": statistics.median(values), "R_max": max(values),
            "R_q05": float(np.percentile(values, 5)),
            "fraction_R_equal_1": float(np.mean(np.asarray(values) == 1.0)),
            "winner_counts": dict(Counter(row["R_method"] for row in subset)),
            "aggregations": aggregations,
        }

    bug_filtered = [
        row for row in rows
        if row["task"] != "gender" and row["model"] != "google/gemma-2-2b"
        and row["arch"] != "mka"
    ]
    method_summary = {}
    for method in ("INLP", "RLACE", "AlterRep", "FGSM", "PGD"):
        c_values = [row["per_method"][method]["C"] for row in rows]
        s_values = [row["per_method"][method]["S"] for row in rows]
        method_summary[method] = {
            "C_mean": float(np.mean(c_values)), "C_median": float(np.median(c_values)),
            "S_mean": float(np.mean(s_values)), "S_median": float(np.median(s_values)),
        }
    return {
        "full": summarize(rows),
        "bug_filtered_definition": "drop gender, all Gemma records, and duplicate MKA architecture",
        "bug_filtered": summarize(bug_filtered),
        "distinct_R_per_model_layer_task": dict(Counter(len(values) for values in outer.values())),
        "method_summary_full": method_summary,
    }


def inclusion_matrix(code_dir: Path, medians: list[dict]) -> tuple[list[dict], dict]:
    included = {(row["model"], row["task"], row["layer"]) for row in medians}
    matrix: list[dict] = []
    model_task_runs = []
    for path in sorted((code_dir / "results" / "benchmark_v2").glob("*.manifest.json")):
        run = json.loads(path.read_text(encoding="utf-8"))["runs"][-1]
        model = run["config"]["model"]["name"]
        task = run["task"]
        checks = {item["feature"]: item for item in run["gate"]["checks"]}
        model_task_runs.append((model, task, run, checks))
        for position, layer in enumerate(run["layers"], start=1):
            present = (model, task, layer) in included
            if present:
                reason = "included"
            elif not run["gate"]["passed"]:
                reason = "model_task_learnability_gate"
            else:
                reason = "layer_evaluator_quality_unlogged_subreason"
            matrix.append(
                {
                    "model": model, "task": task, "layer": layer, "layer_position": position,
                    "included": present, "reason": reason,
                    "global_gate_passed": run["gate"]["passed"],
                    "gate_zc_accuracy": checks["zc"]["accuracy"],
                    "gate_ze_accuracy": checks["ze"]["accuracy"],
                    "gate_zc_shuffle_passed": checks["zc"]["passed_shuffle"],
                    "gate_ze_shuffle_passed": checks["ze"]["passed_shuffle"],
                    "n_examples": run["n_examples"], "git_commit": run["git_commit"],
                }
            )
    sensitivity = {}
    for floor in (0.55, 0.60):
        passing = []
        for model, task, _, checks in model_task_runs:
            ok = all(
                item["accuracy"] >= floor and item["passed_shuffle"]
                for item in checks.values()
            )
            if ok:
                passing.append(f"{model}|{task}")
        sensitivity[f"symmetric_floor_{floor:.2f}"] = {
            "n_model_tasks": len(passing), "model_tasks": passing,
            "scope": "middle-layer global gate only; excluded-layer evaluator scores were not saved",
        }
    return matrix, {
        "reason_counts": dict(Counter(row["reason"] for row in matrix)),
        "layer_position_by_status": {
            "included": dict(Counter(row["layer_position"] for row in matrix if row["included"])),
            "evaluator_excluded": dict(Counter(
                row["layer_position"] for row in matrix
                if row["reason"] == "layer_evaluator_quality_unlogged_subreason"
            )),
        },
        "global_gate_sensitivity": sensitivity,
    }


def synthetic_analysis(code_dir: Path, *, B: int) -> dict:
    output = {}
    all_rows = load_jsonl_dir(code_dir / "results" / "ws5")
    for family in ("linear", "nonlinear"):
        rows = [row for row in all_rows if row.get("family") == family]
        main = [row for row in rows if row.get("control") == "none"]
        by_arch = {}
        for arch in ("all", "linear", "mlp", "mka"):
            subset = main if arch == "all" else [row for row in main if row["arch"] == arch]
            by_arch[arch] = {
                "n": len(subset),
                **{
                    f"tau_{name}_vs_recovery": float(kendalltau(
                        [row[name] for row in subset], [row["rho_rec"] for row in subset]
                    ).statistic)
                    for name in ("R_cand", "R_v1_max", "accuracy_eval", "A")
                },
            }
        battery = json.loads(
            (code_dir / "results" / "ws5" / f"battery_{family}.json").read_text()
        )
        head = json.loads(
            (code_dir / "results" / "ws5" / f"headtohead_{family}.json").read_text()
        )
        condition_strata = lambda row: (row["replicate"], row["alpha_train"])
        architecture_strata = lambda row: (
            row["replicate"], row["alpha_train"], row["arch"]
        )
        conditioned = {}
        for name in ("R_cand", "accuracy_eval", "R_v1_max", "A"):
            conditioned[name] = {
                "within_replicate_alpha": block_bootstrap_stratified_kendall(
                    main, name, "rho_rec", condition_strata,
                    lambda row: row["replicate"], B=B,
                    seed=20260730 + (0 if family == "linear" else 100)
                    + ("R_cand", "accuracy_eval", "R_v1_max", "A").index(name),
                ),
                "within_replicate_alpha_arch": stratified_kendall(
                    main, name, "rho_rec", architecture_strata
                ),
            }
        output[family] = {
            "n_rows": len(rows), "n_main": len(main), "battery": battery,
            "headtohead_archived": head, "by_architecture": by_arch,
            "posthoc_missing_SP1_permutation": permutation_kendall(
                main, "R_cand", "rho_rec", n_perm=B,
                seed=20260727 + (0 if family == "linear" else 1),
            ),
            "conditioned_candidate_ranking": conditioned,
            "posthoc_condition_stratified_permutation": stratified_permutation_kendall(
                main, "R_cand", "rho_rec", condition_strata, n_perm=B,
                seed=20260729 + (0 if family == "linear" else 1),
            ),
        }
    output["registered_status"] = {
        "SP1_effect_size_threshold": all(
            output[family]["headtohead_archived"]["P1_tau_rep_ge_min"]
            for family in ("linear", "nonlinear")
        ),
        "SP1_permutation_was_executed_by_registered_script": False,
        "SP1_posthoc_reconstructed_permutation_p_below_0.01": all(
            output[family]["posthoc_missing_SP1_permutation"]["p_two_sided"] < 0.01
            for family in ("linear", "nonlinear")
        ),
        "SP2_delta_ci": all(
            output[family]["headtohead_archived"]["P2_delta_ci_lower_gt_0"]
            for family in ("linear", "nonlinear")
        ),
        "SP3_all_battery_checks": output["nonlinear"]["battery"]["all_pass"],
        "overall_validated": False,
        "reason": "held-out nonlinear battery failed its saturation check",
    }
    return output


def ws4_analysis(code_dir: Path, *, B: int) -> dict:
    data = json.loads((code_dir / "results" / "ws4" / "attacker_evaluator.json").read_text())
    cells = list(data["cells"].values())
    methods = {}
    for method in ("AlterRep", "FGSM", "PGD"):
        matched = np.asarray([cell["methods"][method]["matched_C_mean"] for cell in cells])
        split = np.asarray([cell["methods"][method]["split_C_mean"] for cell in cells])
        cell_pair_gaps = [
            np.asarray(cell["methods"][method]["matched_C_pairs"], dtype=float)
            - np.asarray(cell["methods"][method]["split_C_pairs"], dtype=float)
            for cell in cells
        ]
        cell_gaps = np.asarray([float(np.mean(values)) for values in cell_pair_gaps])
        rng = np.random.default_rng(
            20260728 + ("AlterRep", "FGSM", "PGD").index(method)
        )
        cell_draws: list[float] = []
        two_stage_draws: list[float] = []
        for _ in range(B):
            sampled_cells = rng.integers(0, len(cells), size=len(cells))
            cell_draws.append(float(np.mean(cell_gaps[sampled_cells])))
            sampled_pair_means = []
            for index in sampled_cells:
                pair_gaps = cell_pair_gaps[index]
                sampled_pair_means.append(float(np.mean(
                    pair_gaps[rng.integers(0, len(pair_gaps), size=len(pair_gaps))]
                )))
            two_stage_draws.append(float(np.mean(sampled_pair_means)))
        observed = abs(float(np.mean(cell_gaps)))
        exact_extreme = 0
        for mask in range(1 << len(cell_gaps)):
            signs = np.asarray([
                1.0 if mask & (1 << index) else -1.0
                for index in range(len(cell_gaps))
            ])
            exact_extreme += abs(float(np.mean(cell_gaps * signs))) >= observed - 1e-15
        methods[method] = {
            "matched_mean_over_cells": float(matched.mean()),
            "split_mean_over_cells": float(split.mean()),
            "mean_gap": float((matched - split).mean()),
            "median_gap": float(np.median(matched - split)),
            "n_nonzero_gap": int(np.sum(np.abs(matched - split) > 1e-12)),
            "cell_block_bootstrap_95ci": [
                float(np.percentile(cell_draws, 2.5)),
                float(np.percentile(cell_draws, 97.5)),
            ],
            "cell_then_pair_bootstrap_95ci": [
                float(np.percentile(two_stage_draws, 2.5)),
                float(np.percentile(two_stage_draws, 97.5)),
            ],
            "exact_two_sided_cell_sign_flip_p": exact_extreme / (1 << len(cell_gaps)),
            "B": B,
        }
    controls = {
        method: float(np.mean([cell["controls"][method]["C_mean"] for cell in cells]))
        for method in ("INLP", "RLACE")
    }
    return {"n_cells": len(cells), "methods": methods, "control_means": controls}


def archived_v2_outcome(code_dir: Path, code_zip: Path | None) -> dict | None:
    direct = code_dir / "results" / "benchmark_v2" / "PREREG_V2_OUTCOME.json"
    if direct.exists():
        return json.loads(direct.read_text(encoding="utf-8"))
    if code_zip is None or not code_zip.exists():
        return None
    with zipfile.ZipFile(code_zip) as archive:
        return json.loads(archive.read("results/benchmark_v2/PREREG_V2_OUTCOME.json"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1", type=Path, default=DEFAULT_PHASE1)
    parser.add_argument("--code", type=Path, default=DEFAULT_CODE)
    parser.add_argument("--code-zip", type=Path, default=DEFAULT_CODE_ZIP)
    parser.add_argument("--out", type=Path, default=ROOT / "audit")
    parser.add_argument("--bootstrap", type=int, default=10_000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    phase1_rows = load_jsonl_dir(args.phase1)
    phase2_dir = args.code / "results" / "benchmark_v2"
    phase2_rows = load_jsonl_dir(phase2_dir)
    medians = aggregate_medians(phase2_rows)
    ranks = within_cell_ranks(medians)
    hits = hit_cells(medians)

    models = sorted({row["model"] for row in medians})
    tasks = sorted({row["task"] for row in medians})
    per_model = {model: rho([row for row in medians if row["model"] == model], "A", "R_cand") for model in models}
    per_task = {task: rho([row for row in medians if row["task"] == task], "A", "R_cand") for task in tasks}
    per_arch = {
        arch: rho([row for row in medians if row["arch"] == arch], "A", "R_cand")
        for arch in ("linear", "mlp", "mka")
    }
    leave_model = {
        model: rho([row for row in medians if row["model"] != model], "A", "R_cand")
        for model in models
    }
    leave_task = {
        task: rho([row for row in medians if row["task"] != task], "A", "R_cand")
        for task in tasks
    }

    matrix, exclusion = inclusion_matrix(args.code, medians)
    with (args.out / "phase2_inclusion_matrix.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(matrix[0]))
        writer.writeheader()
        writer.writerows(matrix)

    key_counts = Counter(
        (row["model"], row["task"], row["layer"], row["arch"], row["seed"])
        for row in phase2_rows
    )
    v2_archive = archived_v2_outcome(args.code, args.code_zip)
    audit = {
        "analysis_version": 2,
        "bootstrap_B": args.bootstrap,
        "phase1": phase1_analysis(phase1_rows),
        "phase2": {
            "integrity": {
                "n_rows": len(phase2_rows), "n_architecture_medians": len(medians),
                "n_outer_cells": len(hits),
                "duplicate_candidate_keys": sum(count - 1 for count in key_counts.values() if count > 1),
                "schema_versions": dict(Counter(row.get("schema_version", 1) for row in phase2_rows)),
                "git_commits": dict(Counter(row.get("git_commit") for row in phase2_rows)),
                "jsonl_sha256": {path.name: sha256(path) for path in _jsonl_files(phase2_dir)},
            },
            "registered_point": rho(medians, "A", "R_cand"),
            "archived_registered_outcome": v2_archive,
            "model_task_block_bootstrap": cluster_bootstrap_rho(
                medians, "A", "R_cand", lambda row: (row["model"], row["task"]),
                B=args.bootstrap, seed=20260721,
            ),
            "model_block_bootstrap": cluster_bootstrap_rho(
                medians, "A", "R_cand", lambda row: row["model"],
                B=args.bootstrap, seed=20260722,
            ),
            "hierarchical_bootstrap": hierarchical_bootstrap_rho(
                medians, B=args.bootstrap, seed=20260723
            ),
            "within_cell_rank": {
                "point": rho(ranks, "A_rank", "R_rank"),
                "model_task_block_bootstrap": cluster_bootstrap_rho(
                    ranks, "A_rank", "R_rank", lambda row: (row["model"], row["task"]),
                    B=args.bootstrap, seed=20260724,
                ),
            },
            "architecture_hit": {
                "hits": int(sum(row["hit"] for row in hits)), "total": len(hits),
                "model_task_block_bootstrap": block_bootstrap_mean(
                    hits, "hit", lambda row: (row["model"], row["task"]),
                    B=args.bootstrap, seed=20260725,
                ),
            },
            "no_gender": {
                "point": rho([row for row in medians if row["task"] != "gender"], "A", "R_cand"),
                "model_task_block_bootstrap": cluster_bootstrap_rho(
                    [row for row in medians if row["task"] != "gender"],
                    "A", "R_cand", lambda row: (row["model"], row["task"]),
                    B=args.bootstrap, seed=20260726,
                ),
            },
            "per_model": per_model, "per_task": per_task, "per_architecture": per_arch,
            "leave_one_model_out": leave_model, "leave_one_task_out": leave_task,
            "supported_baselines": {
                "A_vs_candidate_accuracy": rho(medians, "A", "accuracy"),
                "candidate_accuracy_vs_R_cand": rho(medians, "accuracy", "R_cand"),
                "A_vs_lambda_max": rho(medians, "A", "lambda_max"),
                "lambda_max_vs_R_cand": rho(medians, "lambda_max", "R_cand"),
                "dimension_null_normalized_A_vs_R_cand": rho(
                    medians, "A_random_null_ratio", "R_cand"
                ),
                "A_vs_R_excl": rho(medians, "A", "R_excl"),
                "A_vs_R_v1_max": rho(medians, "A", "R_v1_max"),
                "A_vs_R_v1_mean": rho(medians, "A", "R_v1_mean"),
            },
            "exploratory_tvd": {
                "A_vs_R_null": rho(medians, "A", "tvd_R_null"),
                "A_vs_R_counterfactual": rho(medians, "A", "tvd_R_cf"),
                "accuracy_R_cand_vs_TVD_R_null": rho(medians, "R_cand", "tvd_R_null"),
                "accuracy_R_cand_vs_TVD_R_counterfactual": rho(medians, "R_cand", "tvd_R_cf"),
                "note": "TVD uses only evaluator 1 and the delivered implementation labels its equation mapping as needing source verification.",
            },
            "R_cand_distribution": {
                "row_min": min(row["R_cand"] for row in phase2_rows),
                "row_median": statistics.median(row["R_cand"] for row in phase2_rows),
                "row_max": max(row["R_cand"] for row in phase2_rows),
                "architecture_median_min": min(row["R_cand"] for row in medians),
                "architecture_median_median": statistics.median(row["R_cand"] for row in medians),
                "architecture_median_max": max(row["R_cand"] for row in medians),
            },
            "exclusions": exclusion,
        },
        "synthetic": synthetic_analysis(args.code, B=args.bootstrap),
        "attacker_evaluator": ws4_analysis(args.code, B=args.bootstrap),
        "unsupported_without_new_runs": [
            "post-edit retrained linear and nonlinear decoders",
            "orientation-corrected accuracy, AUC, and log loss from per-example predictions",
            "oracle, LEACE, higher-rank, and direction-stability baselines on real representations",
            "pre-target extraction and group-held-out splits",
            "basis-invariant Hessian subspace alignment and k sensitivity",
            "complete 0.55/0.60 layer-evaluator threshold sensitivity",
            "the registered correlated target-shortcut synthetic condition",
        ],
    }
    (args.out / "archive_analysis.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"wrote {args.out / 'archive_analysis.json'}")
    print(f"wrote {args.out / 'phase2_inclusion_matrix.csv'}")


if __name__ == "__main__":
    main()
