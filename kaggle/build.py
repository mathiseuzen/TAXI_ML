"""Build what goes to Kaggle: the data zip (once) and the four notebooks, each carrying the current taxi/ code inside it.

Usage: python kaggle/build.py      -> dist/taxi_fleet_data.zip, kaggle/0*_*.ipynb
On Kaggle: the dataset only needs processed/ (demand.parquet, od.parquet, zones.npz, fleet.csv); a dataset uploaded
for an earlier run works as is. Each notebook writes its embedded code to /kaggle/working/taxi and runs it there.
  01_dqn_seed0, 02_dqn_seed1  GPU, in parallel: train one DQN each           (~45 min)
  03_es                       CPU, in parallel: evolution strategies search  (see taxi/es.py)
  05_es_flow                  CPU, in parallel: ES learns the parameters of the B3 planner (taxi/es.py --policy flow)
  04_final                    CPU, after 01-03 and 05, with their outputs as inputs: validation, test, sensitivity (~1 h)
"""
import base64
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TABLES = ["demand.parquet", "od.parquet", "zones.npz", "fleet.csv"]

SETUP = '''import base64, glob, io, os, shutil, subprocess, sys, zipfile
from pathlib import Path

CODE = "{code}"
# one BLAS thread per process: the worker processes already use the 4 cores, extra threads made them 10x slower
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
WORK = Path('/kaggle/working')
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall(WORK)  # taxi/ (and models/ for the final notebook)
hits = glob.glob('/kaggle/input/**/processed/demand.parquet', recursive=True)
assert hits, 'Add Input: the dataset holding processed/demand.parquet (taxi_fleet_data.zip)'
os.environ['TAXI_DATA'] = str(Path(hits[0]).parent)
os.environ['TAXI_OUT'] = str(WORK / 'outputs')
OUT = WORK / 'outputs'
OUT.mkdir(exist_ok=True)
os.chdir(WORK)
sys.path.insert(0, str(WORK))


def run(*args):
    """python -u -m <args>, its output shown live; stops the notebook if it fails."""
    p = subprocess.Popen([sys.executable, '-u', '-m', *map(str, args)], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end='')
    assert p.wait() == 0, f'failed: {{args}}'


def find(name):
    return sorted(glob.glob(f'/kaggle/input/**/{{name}}', recursive=True))


import torch
print('data', os.environ['TAXI_DATA'], '| GPU', torch.cuda.is_available(), '| cores', os.cpu_count())'''

ZIP = '''shutil.make_archive(str(WORK / 'taxi_outputs'), 'zip', OUT)
print(sorted(os.listdir(OUT)))'''


def dqn(seed):
    return [
        f"# NYC taxi fleet, run 3: DQN seed {seed}\n\n"
        "**Accelerator: GPU** (T4 or P100). *Add Input*: the data dataset (`processed/`). Runs in parallel with the other "
        "DQN notebook and `03_es`; `04_final` then takes the three outputs as inputs.\n\n"
        "Shared Double DQN, run-3 features (clients lost nearby, B2 pressure), no move penalty. 150 simulated days of "
        "2022-2023 (the run-1 validation curve is flat after ~60 days); the checkpoint with the lowest empty share on 8 "
        "days of 2024 is kept. About 15 s per day + validation: ~45 min.",
        "SETUP",
        f"run('taxi.train', '--days', 150, '--val-days', 8, '--eval-every', 10, '--seed', {seed}, '--workers', 4)\n"
        f"shutil.copy(OUT / 'dqn_best.npz', OUT / 'dqn_seed{seed}.npz')\n"
        f"shutil.copy(OUT / 'train_log.csv', OUT / 'train_log_seed{seed}.csv')",
        "ZIP",
    ]


ES = [
    "# NYC taxi fleet, run 3: evolution strategies on the fleet objective\n\n"
    "**Accelerator: none (CPU, 4 cores)**. *Add Input*: the data dataset. Runs in parallel with the two DQN notebooks.\n\n"
    "Direct policy search: a small scoring policy, its parameters moved by evolution strategies to lower the empty share "
    "of the whole fleet on training days (2022-2023), the best on 8 days of 2024 kept. Method: `taxi/es.py`.",
    "SETUP",
    "run('taxi.es', {es_args})",
    "ZIP",
]

ES_FLOW = [
    "# NYC taxi fleet, run 3: evolution strategies learn the parameters of the B3 planner\n\n"
    "**Accelerator: none (CPU, 4 cores)**. *Add Input*: the data dataset. Runs in parallel with 01, 02 and 03.\n\n"
    "B3 (`taxi/flow.py`) was tuned by hand on 4 days of 2024. Here its parameters (horizon, drive cost, move cost, weight "
    "of lost clients, shrinkage of the online demand correction) are learned by evolution strategies on the empty share "
    "of the whole fleet on training days (2022-2023), starting from the hand-tuned values; the best on 8 days of 2024 "
    "is kept.",
    "SETUP",
    "run('taxi.es', {es_flow_args})",
    "ZIP",
]

FINAL = [
    "# NYC taxi fleet, run 3: final comparison\n\n"
    "**Accelerator: none (CPU)**. *Add Input*: the data dataset **and the outputs of the notebooks 01, 02, 03 and 05** "
    "(*Add Input > Notebook output*). Missing models are skipped.\n\n"
    "1. Validation (2024, 16 days): every rule and every model; the final policy (B3 or a learned model) is chosen here.\n"
    "2. Test (2025-2026, 28 days), once: every policy, same days and same clients; paired day-by-day comparison with B2.\n"
    "3. Sensitivity of the ranking to the simulator assumptions (12 test days).\n\nAbout 1 h on 4 cores.",
    "SETUP",
    "models = {'v1': WORK / 'models' / 'dqn_v1.npz'}  # run-1 model, played in the current simulator\n"
    "s0, s1, es = find('dqn_seed0.npz'), find('dqn_seed1.npz'), find('es_best.npz')\n"
    "if s0: models['DQN s0'] = s0[0]\n"
    "if s1: models['DQN s1'] = s1[0]\n"
    "if s0 and s1: models['DQN ens'] = f'{s0[0]}+{s1[0]}'\n"
    "if es: models['ES'] = es[0]\n"
    "esf = find('es_flow_best.npz')\n"
    "if esf: models['B3 ES'] = esf[0]\n"
    "for f in find('train_log_seed*.csv') + find('es_log.csv') + find('es_flow_log.csv'):\n"
    "    shutil.copy(f, OUT / Path(f).name)\n"
    "print(models)\n"
    "margs = [f'{k}={v}' for k, v in models.items()]\n"
    "run('taxi.evaluate', '--split', 'val', '--days', 16, '--workers', 4, '--models', *margs)",
    "import pandas as pd\n"
    "v = pd.read_csv(OUT / 'eval_val_summary.csv')\n"
    "v = v[v.fleet == 'all'].set_index('policy').empty_share\n"
    "cands = [k for k in v.index if k not in ('B0 stay', 'B1 hotspot', 'B2 balance')]  # B3 and the learned models\n"
    "BEST = v[cands].idxmin()\n"
    "print(v.sort_values().round(4).to_string(), '\\nchosen on validation:', BEST)\n"
    "(OUT / 'chosen.txt').write_text(BEST)\n"
    "run('taxi.evaluate', '--split', 'test', '--days', 28, '--workers', 4, '--models', *margs)",
    "best = [f'{BEST}={models[BEST]}'] if BEST in models else []  # B3 is already among the rules\n"
    "run('taxi.sensitivity', '--split', 'test', '--days', 12, '--workers', 4, '--rules', 'B0 stay', 'B2 balance', 'B3 flow',\n"
    "    '--models', *best)",
    "ZIP",
]


def code_zip(with_models):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted((ROOT / "taxi").glob("*.py")):
            z.write(p, f"taxi/{p.name}")
        if with_models:
            z.write(ROOT / "models" / "dqn_v1.npz", "models/dqn_v1.npz")
    return base64.b64encode(buf.getvalue()).decode()


def notebook(cells, code):
    out = []
    for c in cells:
        if c == "SETUP":
            c = SETUP.format(code=code)
        elif c == "ZIP":
            c = ZIP
        md = c.startswith("#")
        cell = {"cell_type": "markdown" if md else "code", "metadata": {}, "source": c.splitlines(keepends=True)}
        if not md:
            cell.update(execution_count=None, outputs=[])
        out.append(cell)
    return {"cells": out, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main(es_args="'--workers', 4, '--generations', 50", es_flow_args="'--policy', 'flow', '--workers', 4"):
    data = ROOT / "data" / "processed"
    missing = [t for t in TABLES if not (data / t).exists()]
    if missing:
        raise SystemExit(f"missing {missing} in {data}: run python -m taxi.prepare first")
    out = ROOT / "dist" / "taxi_fleet_data.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for t in TABLES:
            z.write(data / t, f"processed/{t}")
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB)")

    code, code_m = code_zip(False), code_zip(True)
    es = [c.replace("{es_args}", es_args) for c in ES]
    es_flow = [c.replace("{es_flow_args}", es_flow_args) for c in ES_FLOW]
    for name, cells, cz in (("01_dqn_seed0", dqn(0), code), ("02_dqn_seed1", dqn(1), code), ("03_es", es, code), ("05_es_flow", es_flow, code),
                            ("04_final", FINAL, code_m)):
        p = ROOT / "kaggle" / f"{name}.ipynb"
        p.write_text(json.dumps(notebook(cells, cz), indent=1), encoding="utf-8")
        print(p, f"({p.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
