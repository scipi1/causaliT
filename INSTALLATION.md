# Installing causaliT

## Dependency policy

`pyproject.toml` is the source of truth for direct dependencies and optional
features. `requirements.txt` delegates to an editable install, not a second list.
Python 3.11+ is required by this dependency baseline. Euler's launchers use
Python 3.11.6; the current local environment uses Python 3.13.

Core versions preserve the previous pins, with matplotlib added from the local
environment. Newly pinned optional tools also use local versions. These choices
are not a claim of validated compatibility on every platform.

The original requirements are preserved in `requirements/legacy-environment.txt`
for reference only. Do not install that snapshot: it contains an obsolete `proT`
self-dependency and platform-specific CUDA builds.

## 1. Create a fresh environment

Run commands from the repository root. Do not copy a Windows virtual environment
to Linux or modify an environment used by an active training job.

Windows PowerShell (with Python 3.13 installed):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Linux (select an installed Python 3.11+ interpreter):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

On Euler, first follow the module setup in `scripts/euler_instructions.txt`.
Use a separate environment to test this baseline. Existing launchers retain
 their original environment paths and Slurm settings.

## 2. Select the PyTorch build

Install PyTorch first to make CPU/CUDA selection explicit. The project requires
2.9.0 without a CUDA suffix; a matching build such as 2.9.0+cu126 satisfies it.

CPU-only:

```bash
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
```

CUDA 12.6 (matching the previous local requirements):

```bash
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu126
```

Choose only one. CUDA requires a compatible NVIDIA GPU and host driver. Check
`nvidia-smi` inside the GPU allocation. A cluster CUDA module alone does not
prove compatibility; other GPU architectures may need a different build.

`torchvision` is not a direct project dependency. If already installed, keep it
compatible with torch (the previous pair was torch 2.9.0 and torchvision 0.24.0).
A broken optional torchvision installation can also break torchmetrics imports.

## 3. Install the project and selected features

Core training and evaluation:

```bash
python -m pip install -e .
```

Equivalent: `python -m pip install -r requirements.txt`.
Editable installation now installs declared dependencies. Source edits take
effect immediately; changes to dependencies require reinstalling.

Optional extras can be combined:

```bash
python -m pip install -e ".[data,sweeps,notebooks,dev]"
```

| Extra | Purpose |
| --- | --- |
| `data` | Synthetic SCM generation, symbolic functions, graph rendering |
| `sweeps` | Optuna optimization workflows |
| `notebooks` | Notebook kernel and seaborn; use an existing notebook frontend |
| `cloud` | S3 evaluation helpers using boto3 |
| `benchmarks` | Standard-index baseline packages and optional graph metrics |
| `dev` | Pytest |

Graph rendering also requires the Graphviz system executable (`dot`) on PATH;
the Python package does not install it. Keep datasets, configs, and results in
the source checkout or explicitly configured paths. This cleanup does not change
runtime paths or legacy `PROT_*` variables. Not all CLI paths honor those
variables, so do not assume a global override.

### Benchmarks need additional setup

```bash
python -m pip install -e ".[data,benchmarks]"
python -m causaliT.benchmarks.cli list
```

This extra does not install all external methods. LiNGAM, semopy, CausalDisco,
dodiscover, and DAGuerreotype require special installation/build steps; follow
`docs/documentation/BENCHMARKS.md`. Some documented `--no-deps` workarounds bypass
incompatible upstream metadata and need manual validation. Use a separate
environment for those experiments. Benchmark extras include unpinned packages;
they are not a reproducibility lock.

## 4. Verify before training

```bash
python -m pip check
python -c "import causaliT, torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda); print('GPU available:', torch.cuda.is_available())"
python -m causaliT.cli --help
```

On Euler, check GPU availability inside a GPU allocation. On CPU machines,
`GPU available: False` is expected. With the `dev` extra installed:

```bash
python -m pytest tests/test_packaging.py -q
```

Use existing experiment configurations and launchers for training. On a Runpod
Pod, run Python directly unless you deliberately configure a scheduler. No
Docker configuration is included in this cleanup.

## Reproducible environments

Direct pins do not lock transitive dependencies or ensure identical resolution
on Windows, Euler, and Runpod. After validating a fresh environment on each
target, record Python version, GPU/driver information, and `python -m pip freeze`
with the run provenance. Review local paths before sharing snapshots. Do not
replace the canonical dependency definition with a workstation freeze.
Fresh Linux/GPU validation is required before treating this baseline as a
supported deployment lock.
