"""
grid_search.py

Runs the hyperparameter grid search and the final multi-seed runs for
the entity extraction experiments, and summarizes both.

Design (fair comparison between loss variants):
    1. search:     Every grid configuration is trained for each class-
                   weighting mode with GRID_SEEDS. Only dev is evaluated;
                   test is never seen during the search.
    2. summarize:  Configurations are ranked by MEAN dev strict F1 over
                   seeds, separately for each weighting mode, and the
                   best configuration per mode is saved.
    3. final:      Each mode's best configuration is retrained with
                   FINAL_SEEDS (fresh seeds, not used in the search) and
                   evaluated on dev and test.
    4. report:     Test results of the final runs are averaged per mode
                   (mean and standard deviation over seeds).

Every run is a separate call to train_ner.py, so GPU memory is released
between runs. Finished runs are skipped, so an interrupted search can be
restarted with the same command and continues where it stopped.

Rerunning 'search' after adding configurations to EXTRA_CONFIGS trains
only the new ones.

Usage (from the repo root):
    python -m extraction.grid_search search
    python -m extraction.grid_search summarize
    python -m extraction.grid_search final
    python -m extraction.grid_search report
"""

import argparse
import csv
import itertools
import json
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Hyperparameter grid, searched separately for every weighting mode
GRID = {
    "learning_rate": [5e-5, 1e-4, 2e-4, 3e-4],
    "epochs": [10, 20, 30],
    "batch_size": [16, 32],
}

# Extension added after the first search: the weighted modes picked the
# highest learning rate (3e-4) and longest training (30 epochs) in GRID,
# with best epochs near the end, so their optimum may lie beyond it.
# These configurations are run for EVERY mode to keep the comparison fair.
# Each entry is (learning_rate, epochs, batch_size).
EXTRA_CONFIGS = [
    (4e-4, 30, 16), (5e-4, 30, 16),
    (4e-4, 40, 16), (5e-4, 40, 16),
    (2e-4, 40, 16), (3e-4, 40, 16),
]

# Loss variants compared in the research question
WEIGHT_MODES = ("none", "sqrt", "inverse")

# Seeds for the search, and separate fresh seeds for the final runs
GRID_SEEDS = (1, 2, 3)
FINAL_SEEDS = (11, 12, 13, 14, 15)

# Where all runs and summaries are written
ROOT = Path("experiments/ner")
GRID_DIR = ROOT / "grid"
FINAL_DIR = ROOT / "final"

# Entity types highlighted in the final report (the rare classes)
RARE_TYPES = ("Metric", "Material")


# ---------------------------------------------------------------------------
# Running experiments
# ---------------------------------------------------------------------------

def config_name(mode, lr, epochs, batch_size):
    """
    Build a readable, unique name for one configuration.

    Args:
        mode (str): Class-weighting mode.
        lr (float): Learning rate.
        epochs (int): Number of training epochs.
        batch_size (int): Training batch size.

    Returns:
        str: e.g. 'sqrt_lr0.0001_ep20_bs16'.
    """
    return f"{mode}_lr{lr:g}_ep{epochs}_bs{batch_size}"


def run_training(run_dir, mode, lr, epochs, batch_size, seed, search):
    """
    Train one model by calling train_ner.py, unless it already finished.

    Args:
        run_dir (Path): Folder for this run (parent folder + run name).
        mode (str): Class-weighting mode.
        lr (float): Learning rate.
        epochs (int): Number of training epochs.
        batch_size (int): Training batch size.
        seed (int): Random seed.
        search (bool): True for grid-search runs (dev only, no model saved).

    Returns:
        str: 'done', 'skipped' or 'failed'.
    """
    # A run_summary.json means the run finished; skip it on restart
    if (run_dir / "run_summary.json").exists():
        return "skipped"

    cmd = [
        sys.executable, "-m", "extraction.train_ner",
        "--output-dir", str(run_dir.parent),
        "--run-name", run_dir.name,
        "--class-weights", mode,
        "--learning-rate", str(lr),
        "--epochs", str(epochs),
        "--batch-size", str(batch_size),
        "--seed", str(seed),
    ]
    if search:
        cmd += ["--skip-test", "--no-save-model"]

    # Send each run's output to its own log file to keep the console readable
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "train.log", "w", encoding="utf-8") as log:
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    return "done" if result.returncode == 0 else "failed"


def run_many(jobs, search):
    """
    Run a list of training jobs, printing progress and an ETA.

    Args:
        jobs (list[tuple]): (run_dir, mode, lr, epochs, batch_size, seed).
        search (bool): Passed on to run_training().
    """
    start, finished = time.time(), 0
    for i, job in enumerate(jobs, 1):
        status = run_training(*job, search=search)
        if status == "done":
            finished += 1

        # ETA based on the average time of runs actually trained this session
        elapsed = time.time() - start
        eta = (elapsed / finished) * (len(jobs) - i) / 60 if finished else 0
        print(f"[{i}/{len(jobs)}] {job[0].name:<40} {status:<8} ETA {eta:5.1f} min", flush=True)

        if status == "failed":
            print(f"    See {job[0] / 'train.log'} for the error")


def cmd_search(_args):
    """
    Run every grid configuration, for every weighting mode and grid seed.
    """
    jobs = []
    for mode in WEIGHT_MODES:
        # Full grid plus the extension; finished runs are skipped
        configs = list(itertools.product(*GRID.values())) + EXTRA_CONFIGS
        for lr, epochs, bs in configs:
            for seed in GRID_SEEDS:
                name = f"{config_name(mode, lr, epochs, bs)}_s{seed}"
                jobs.append((GRID_DIR / name, mode, lr, epochs, bs, seed))
    print(f"Grid search: {len(jobs)} runs (dev only)\n", flush=True)
    run_many(jobs, search=True)


def cmd_final(_args):
    """
    Retrain each mode's best configuration with the final seeds.
    """
    best_path = ROOT / "best_configs.json"
    if not best_path.exists():
        sys.exit("No best_configs.json found. Run 'summarize' after the search first.")
    best = json.loads(best_path.read_text(encoding="utf-8"))

    jobs = []
    for mode, cfg in best.items():
        for seed in FINAL_SEEDS:
            name = f"{config_name(mode, cfg['learning_rate'], cfg['epochs'], cfg['batch_size'])}_s{seed}"
            jobs.append((FINAL_DIR / name, mode, cfg["learning_rate"],
                         cfg["epochs"], cfg["batch_size"], seed))
    print(f"Final runs: {len(jobs)} runs (dev and test)\n", flush=True)
    run_many(jobs, search=False)


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def mean_std(values):
    """
    Return the mean and sample standard deviation of a list of numbers.

    Args:
        values (list[float]): At least one value.

    Returns:
        tuple: (mean, std); std is 0.0 when there is only one value.
    """
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def weighting_mode(cfg, run_name):
    """
    Get a run's class-weighting mode ('none', 'sqrt' or 'inverse').

    Newer configs store it under 'class_weight_mode'. In older configs the
    'class_weights' key was overwritten by the weight values, so the mode
    is recovered from the run name, which always starts with it
    (e.g. 'sqrt_lr0.0001_ep20_bs16_s1').

    Args:
        cfg (dict): Contents of the run's config.json.
        run_name (str): Name of the run's folder.

    Returns:
        str: The weighting mode.
    """
    if "class_weight_mode" in cfg:
        return cfg["class_weight_mode"]
    mode = run_name.split("_lr")[0]
    if mode not in WEIGHT_MODES:
        raise ValueError(f"Cannot tell the weighting mode of run '{run_name}'")
    return mode


def read_runs(folder):
    """
    Collect the settings and results of every finished run in a folder.

    Args:
        folder (Path): GRID_DIR or FINAL_DIR.

    Returns:
        list[dict]: One record per finished run, with its settings,
        run summary and (if present) test results.
    """
    records = []
    for summary_path in sorted(folder.glob("*/run_summary.json")):
        run_dir = summary_path.parent
        cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        record = {
            "run": run_dir.name,
            "mode": weighting_mode(cfg, run_dir.name),
            "learning_rate": float(cfg["learning_rate"]),
            "epochs": int(float(cfg["epochs"])),
            "batch_size": int(cfg["batch_size"]),
            "seed": int(cfg["seed"]),
            **json.loads(summary_path.read_text(encoding="utf-8")),
        }
        test_path = run_dir / "test_results.json"
        if test_path.exists():
            record["test"] = json.loads(test_path.read_text(encoding="utf-8"))
        records.append(record)
    return records


def cmd_summarize(_args):
    """
    Rank grid configurations by mean dev strict F1 and save the best per mode.
    """
    runs = read_runs(GRID_DIR)
    if not runs:
        sys.exit(f"No finished runs in {GRID_DIR}.")

    # Group the seeds of each configuration together
    groups = defaultdict(list)
    for r in runs:
        groups[(r["mode"], r["learning_rate"], r["epochs"], r["batch_size"])].append(r)

    rows = []
    for (mode, lr, epochs, bs), members in groups.items():
        f1_mean, f1_std = mean_std([m["best_dev_strict_f1"] for m in members])
        rows.append({
            "mode": mode, "learning_rate": lr, "epochs": epochs, "batch_size": bs,
            "seeds": len(members),
            "dev_strict_f1_mean": round(f1_mean, 4), "dev_strict_f1_std": round(f1_std, 4),
            # Mean selected epoch; close to 'epochs' means still undertrained
            "best_epoch_mean": round(statistics.mean(m["best_epoch"] for m in members), 1),
        })
    rows.sort(key=lambda r: (r["mode"], -r["dev_strict_f1_mean"]))

    # Full table for the report
    with open(ROOT / "grid_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Best configuration per mode (only configurations with all seeds count)
    best = {}
    for mode in WEIGHT_MODES:
        complete = [r for r in rows if r["mode"] == mode and r["seeds"] == len(GRID_SEEDS)]
        if not complete:
            continue
        print(f"\n=== {mode}: top 5 of {len(complete)} configurations (dev strict F1, mean ± std) ===")
        for r in complete[:5]:
            print(f"  lr {r['learning_rate']:<7g} ep {r['epochs']:<3} bs {r['batch_size']:<3} "
                  f"{r['dev_strict_f1_mean']:.4f} ± {r['dev_strict_f1_std']:.4f}   "
                  f"best epoch ~{r['best_epoch_mean']}")
        top = complete[0]
        best[mode] = {k: top[k] for k in ("learning_rate", "epochs", "batch_size",
                                          "dev_strict_f1_mean", "dev_strict_f1_std")}

    (ROOT / "best_configs.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    print(f"\nFull table: {ROOT / 'grid_summary.csv'}\nBest configs: {ROOT / 'best_configs.json'}")


def cmd_report(_args):
    """
    Average the final runs' test results per weighting mode.
    """
    runs = [r for r in read_runs(FINAL_DIR) if "test" in r]
    if not runs:
        sys.exit(f"No finished final runs in {FINAL_DIR}.")

    by_mode = defaultdict(list)
    for r in runs:
        by_mode[r["mode"]].append(r)

    # Metrics pulled from each run's test results
    extractors = {
        "strict_f1": lambda t: t["schemes"]["strict"]["f1"],
        "strict_precision": lambda t: t["schemes"]["strict"]["precision"],
        "strict_recall": lambda t: t["schemes"]["strict"]["recall"],
        "partial_f1": lambda t: t["schemes"]["partial"]["f1"],
        "macro_f1": lambda t: t["macro_f1"],
        "spurious": lambda t: t["scenarios"]["overall"]["spurious"],
        "missing": lambda t: t["scenarios"]["overall"]["missing"],
    }
    for t in RARE_TYPES:
        for metric in ("precision", "recall", "f1"):
            extractors[f"{t}_{metric}"] = lambda res, t=t, m=metric: res["per_type"][t][m]

    rows = []
    for mode in WEIGHT_MODES:
        members = by_mode.get(mode)
        if not members:
            continue
        row = {"mode": mode, "seeds": len(members)}
        for name, get in extractors.items():
            m, s = mean_std([get(r["test"]) for r in members])
            row[f"{name}_mean"], row[f"{name}_std"] = round(m, 4), round(s, 4)
        rows.append(row)

    with open(ROOT / "final_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Readable table of the headline numbers
    headline = ["strict_f1", "macro_f1", "strict_precision", "strict_recall",
                "Metric_recall", "Metric_f1", "Material_f1", "spurious"]
    print(f"Test results, mean ± std over {len(FINAL_SEEDS)} seeds\n")
    print(f"{'metric':<18}" + "".join(f"{r['mode']:>20}" for r in rows))
    for h in headline:
        cells = "".join(f"{r[h + '_mean']:>11.3f} ± {r[h + '_std']:<6.3f}" for r in rows)
        print(f"{h:<18}{cells}")
    print(f"\nFull table: {ROOT / 'final_summary.csv'}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    """
    Entry point: dispatch to the chosen step of the experiment workflow.
    """
    parser = argparse.ArgumentParser(description="NER grid search and final runs.")
    parser.add_argument("step", choices=("search", "summarize", "final", "report"))
    args = parser.parse_args()
    {"search": cmd_search, "summarize": cmd_summarize,
     "final": cmd_final, "report": cmd_report}[args.step](args)


if __name__ == "__main__":
    main()