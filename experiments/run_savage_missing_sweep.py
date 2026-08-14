"""Run guided_ucb, BO, and TPOT over the SAVAGE missing-value injected datasets.

For every injected CSV under data/<dataset>/ named
    <dataset>_missing_savage_<model>[_budget_<ratio>].csv
this driver:
  1. builds a temporary dataset-config JSON (base info.json pipeline + injected
     CSV path + the model that SAVAGE targeted for that file),
  2. runs guided_ucb and BO via experiments/runner.py,
  3. runs TPOT via baselines/Tpot/TpotBaseline.py,
  4. reads dirty_accuracy / clean_accuracy from the file's .metadata.json,
  5. writes an incremental results JSON plus a consolidated summary (CSV + MD).

Run under env1 python (needs POT/ot, tpot, torch):
    ENV1/bin/python HPO_feb/experiments/run_savage_missing_sweep.py
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HPO_FEB = Path(__file__).resolve().parents[1]          # .../HPO/HPO_feb
REPO_ROOT = HPO_FEB.parent                             # .../HPO
RUNNER = HPO_FEB / "experiments" / "runner.py"
TPOT = REPO_ROOT / "baselines" / "Tpot" / "TpotBaseline.py"

OUT_DIR = HPO_FEB / "results" / "savage_sweep"
CONFIG_DIR = OUT_DIR / "configs"
RESULTS_JSON = OUT_DIR / "results.json"

# model tag in filename -> config "model" value understood by both runner + tpot
MODEL_MAP = {"lr": "logreg", "rf": "rf", "nn": "nn"}

FNAME_RE = re.compile(r"_missing_savage_(lr|rf|nn)(?:_budget_(\dp\d+))?$")


def ratio_from_tag(tag: str | None) -> str:
    if not tag:
        return "0.2"          # base file (no _budget suffix) == ratio 0.2
    return tag.replace("p", ".")


def discover_jobs(datasets):
    jobs = []
    for ds in datasets:
        ddir = REPO_ROOT / "data" / ds
        for csv in sorted(glob.glob(str(ddir / f"{ds}_missing_savage_*.csv"))):
            stem = Path(csv).stem
            m = FNAME_RE.search(stem)
            if not m:
                continue
            model_tag, ratio_tag = m.group(1), m.group(2)
            meta = Path(csv).with_suffix("").with_suffix(".metadata.json")
            meta = ddir / (stem + ".metadata.json")
            jobs.append({
                "dataset": ds,
                "model_tag": model_tag,
                "ratio": ratio_from_tag(ratio_tag),
                "ratio_tag": ratio_tag or "0p2",
                "csv": csv,
                "stem": stem,
                "metadata": str(meta) if meta.exists() else None,
                "name": f"savagesweep_{ds}_{model_tag}_{ratio_tag or '0p2'}",
            })
    return jobs


def base_info(dataset):
    with (REPO_ROOT / "data" / dataset / "info.json").open() as f:
        return json.load(f)


def write_config(job):
    cfg = copy.deepcopy(base_info(job["dataset"]))
    cfg["name"] = job["name"]
    cfg["dataset"] = os.path.abspath(job["csv"])
    cfg["model"] = MODEL_MAP[job["model_tag"]]
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    p = CONFIG_DIR / f"{job['name']}.json"
    with p.open("w") as f:
        json.dump(cfg, f, indent=2)
    return p


def run_cmd(cmd, log_path):
    # cwd = HPO_feb so runner.py writes its report .txt into HPO_feb/results
    # (matches the parser path and sits next to the existing summaries).
    with log_path.open("w") as log:
        proc = subprocess.run(cmd, cwd=str(HPO_FEB), stdout=log,
                              stderr=subprocess.STDOUT)
    return proc.returncode


# --------------------------- parsers ---------------------------------------

def parse_guided(report):
    if not report.exists():
        return {}
    txt = report.read_text()
    out = {}
    m = re.search(r"Best test accuracy:\s*([0-9.]+)", txt)
    if m:
        out["test_acc"] = float(m.group(1))
    m = re.search(r"Best validation accuracy:\s*([0-9.]+)", txt)
    if m:
        out["val_acc"] = float(m.group(1))
    return out


def parse_bo(report):
    if not report.exists():
        return {}
    txt = report.read_text()
    out = {}
    m = re.search(r"Average test accuracy:\s*([0-9.]+)", txt)
    if m:
        out["avg_test_acc"] = float(m.group(1))
    # best across runs: column best_test_acc in "Best Result Per Run" block
    best = None
    in_block = False
    for line in txt.splitlines():
        if line.startswith("Best Result Per Run"):
            in_block = True
            header = None
            continue
        if in_block:
            if line.startswith("run,seed"):
                header = line.split(",")
                idx = header.index("best_test_acc")
                continue
            if not line.strip() or line.startswith("Evaluated"):
                break
            parts = line.split(",")
            try:
                v = float(parts[idx])
                best = v if best is None else max(best, v)
            except (ValueError, IndexError):
                break
    if best is not None:
        out["best_test_acc"] = best
    return out


def parse_tpot(jpath):
    if not jpath.exists():
        return {}
    j = json.loads(jpath.read_text())
    res = j.get("results", [])
    if not res:
        return {}
    r = res[0]
    return {
        "best_test_acc": r.get("best_test_score"),
        "avg_test_acc": r.get("avg_test_score"),
    }


# --------------------------- runners ---------------------------------------

def do_guided(job, cfg_path, env, mat_budget):
    name = job["name"]
    report = HPO_FEB / "results" / f"{name}_guideducb_summary_m{mat_budget}.txt"
    log = OUT_DIR / "logs" / f"{name}_guided.log"
    cmd = [sys.executable, str(RUNNER), "--dataset", str(cfg_path),
           "--method", "guided_ucb", "--materialization-budget", str(mat_budget)]
    rc = run_cmd(cmd, log)
    return {"rc": rc, "report": str(report), **parse_guided(report)}


def do_bo(job, cfg_path, env, bo_runs):
    name = job["name"]
    report = HPO_FEB / "results" / f"{name}_bo_summary.txt"
    log = OUT_DIR / "logs" / f"{name}_bo.log"
    cmd = [sys.executable, str(RUNNER), "--dataset", str(cfg_path),
           "--method", "bo", "--bo-runs", str(bo_runs)]
    rc = run_cmd(cmd, log)
    return {"rc": rc, "report": str(report), **parse_bo(report)}


def do_tpot(job, cfg_path, env, tpot_runs):
    name = job["name"]
    jpath = OUT_DIR / "tpot" / f"{name}_tpot.json"
    jpath.parent.mkdir(parents=True, exist_ok=True)
    log = OUT_DIR / "logs" / f"{name}_tpot.log"
    cmd = [sys.executable, str(TPOT), "--dataset", str(cfg_path),
           "--runs", str(tpot_runs), "--output", str(jpath)]
    rc = run_cmd(cmd, log)
    return {"rc": rc, "json": str(jpath), **parse_tpot(jpath)}


def load_results():
    if RESULTS_JSON.exists():
        return json.loads(RESULTS_JSON.read_text())
    return {}


def save_results(store):
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(store, indent=2))


def read_metadata(job):
    if not job["metadata"]:
        return {}
    j = json.loads(Path(job["metadata"]).read_text())
    return {"dirty_accuracy": j.get("dirty_accuracy"),
            "clean_accuracy": j.get("clean_accuracy")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--datasets", nargs="+", default=["madelon", "arrhytmia", "google"]
    )
    ap.add_argument("--methods", nargs="+", default=["guided_ucb", "bo", "tpot"])
    ap.add_argument("--mat-budget", type=int, default=140)
    ap.add_argument("--bo-runs", type=int, default=10)
    ap.add_argument("--tpot-runs", type=int, default=10)
    ap.add_argument("--only", default=None,
                    help="Substring filter on job name (for smoke tests).")
    ap.add_argument("--force", action="store_true",
                    help="Rerun methods even if already recorded.")
    args = ap.parse_args()

    (OUT_DIR / "logs").mkdir(parents=True, exist_ok=True)
    jobs = discover_jobs(args.datasets)
    if args.only:
        jobs = [j for j in jobs if args.only in j["name"]]
    print(f"Discovered {len(jobs)} injected datasets; methods={args.methods}")

    store = load_results()
    env = os.environ.copy()

    for i, job in enumerate(jobs, 1):
        name = job["name"]
        cfg_path = write_config(job)
        rec = store.get(name, {})
        rec.update({k: job[k] for k in ("dataset", "model_tag", "ratio", "csv")})
        rec.update(read_metadata(job))

        for method in args.methods:
            if method in rec and not args.force and rec[method].get("rc") == 0:
                print(f"[{i}/{len(jobs)}] {name} :: {method} -> cached")
                continue
            t0 = time.time()
            print(f"[{i}/{len(jobs)}] {name} :: {method} ...", flush=True)
            if method == "guided_ucb":
                r = do_guided(job, cfg_path, env, args.mat_budget)
            elif method == "bo":
                r = do_bo(job, cfg_path, env, args.bo_runs)
            elif method == "tpot":
                r = do_tpot(job, cfg_path, env, args.tpot_runs)
            else:
                raise ValueError(method)
            r["seconds"] = round(time.time() - t0, 1)
            rec[method] = r
            acc = r.get("best_test_acc", r.get("test_acc"))
            print(f"    rc={r['rc']} best_test_acc={acc} ({r['seconds']}s)", flush=True)
            store[name] = rec
            save_results(store)

    write_summary(store)
    print(f"\nDone. Results: {RESULTS_JSON}")


def _acc(rec, method):
    r = rec.get(method, {})
    return r.get("best_test_acc", r.get("test_acc"))


def write_summary(store):
    rows = sorted(store.values(),
                  key=lambda r: (r.get("dataset", ""), r.get("model_tag", ""),
                                 float(r.get("ratio", 0))))
    # CSV
    csv_path = OUT_DIR / "summary.csv"
    cols = ["dataset", "model_tag", "ratio", "clean_accuracy", "dirty_accuracy",
            "guided_ucb", "bo", "tpot"]
    lines = [",".join(cols)]
    for r in rows:
        lines.append(",".join(str(x) for x in [
            r.get("dataset"), r.get("model_tag"), r.get("ratio"),
            _fmt(r.get("clean_accuracy")), _fmt(r.get("dirty_accuracy")),
            _fmt(_acc(r, "guided_ucb")), _fmt(_acc(r, "bo")), _fmt(_acc(r, "tpot")),
        ]))
    csv_path.write_text("\n".join(lines) + "\n")

    # Markdown
    md = ["# SAVAGE missing-value sweep — accuracy summary", "",
          "`dirty` = accuracy on the injected data (from metadata.json). "
          "Method columns are best test accuracy.", "",
          "| dataset | model | ratio | clean | dirty | guided_ucb | BO | TPOT |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
            r.get("dataset"), r.get("model_tag"), r.get("ratio"),
            _fmt(r.get("clean_accuracy")), _fmt(r.get("dirty_accuracy")),
            _fmt(_acc(r, "guided_ucb")), _fmt(_acc(r, "bo")), _fmt(_acc(r, "tpot"))))
    (OUT_DIR / "summary.md").write_text("\n".join(md) + "\n")
    print(f"Wrote {csv_path} and {OUT_DIR/'summary.md'}")


def _fmt(x):
    return f"{x:.4f}" if isinstance(x, (int, float)) else ""


if __name__ == "__main__":
    main()
