'''
Run the model-family study (bash_scripts/run_family.sh) on Modal. One container for each family:
the two reasoning models run in parallel on separate GPUs, then the model without reasoning.
Results go to the Modal Volume "family-results" (the results/ directory of the project).

uv run modal run --detach bash_scripts/modal_family.py::run --tag phi4
uv run modal volume get family-results / results_modal/
'''

import os
import shutil
import subprocess
import time

import modal

FAMILIES = {
    "qwen32": {"a": "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B", "b": "Qwen/QwQ-32B",
               "direct": "Qwen/Qwen2.5-32B-Instruct", "gpus_each": 2},
    "phi4": {"a": "microsoft/Phi-4-reasoning", "b": "microsoft/Phi-4-reasoning-plus",
             "direct": "microsoft/phi-4", "gpus_each": 2,
             # The traces are long (150 to 200 sentences): resample 30 equally spaced positions of each trace.
             "resample_args": "--max_positions 30"},
}
WORK = "/root/work"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl", "procps")
    .pip_install("uv")
    .add_local_file("pyproject.toml", f"{WORK}/pyproject.toml", copy=True)
    .add_local_file("uv.lock", f"{WORK}/uv.lock", copy=True)
    .run_commands(f"cd {WORK} && uv sync --frozen")
    .add_local_dir("utils", f"{WORK}/utils", copy=True, ignore=["__pycache__", "*.html", "*.json", "*.ipynb"])
    .add_local_dir("bash_scripts", f"{WORK}/bash_scripts", copy=True)
    .add_local_dir("dataset", f"{WORK}/dataset", copy=True)
)
app = modal.App("family-study", image=image)
results = modal.Volume.from_name("family-results", create_if_missing=True)
hf_cache = modal.Volume.from_name("family-hf-cache", create_if_missing=True)
VOLUMES = {f"{WORK}/results": results, "/root/hf": hf_cache}


def pipeline(tag, args, gpus, port, log_name):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, gpus)), JUDGE_GPU=str(gpus[0]),
               VLLM_PORT=str(port), UV_NO_SYNC="1", HF_HOME="/root/hf", PYTHONUNBUFFERED="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
               RESAMPLE_ARGS=FAMILIES[tag].get("resample_args", ""))
    os.makedirs(f"{WORK}/results/_logs", exist_ok=True)
    log = open(f"{WORK}/results/_logs/{log_name}.log", "a")
    return subprocess.Popen(["bash", "bash_scripts/run_family.sh", *args], cwd=WORK, env=env,
                            stdout=log, stderr=subprocess.STDOUT)


def wait(procs, tag):
    """Wait for the pipelines. Save the selection files and commit the volume every 5 minutes."""
    while any(p.poll() is None for p in procs.values()):
        time.sleep(300)
        os.makedirs(f"{WORK}/results/_anchor_sets", exist_ok=True)
        for name in os.listdir(f"{WORK}/dataset/anchor_sets"):
            if name.startswith(f"family_{tag}"):
                shutil.copy(f"{WORK}/dataset/anchor_sets/{name}", f"{WORK}/results/_anchor_sets/{name}")
        for name in procs:
            tail = subprocess.run(f"tr '\\r' '\\n' < {WORK}/results/_logs/{name}.log | grep -E '^=== |Round|Chunk|Saved|DONE|failed|Error' | tail -2",
                                  shell=True, capture_output=True, text=True).stdout
            print(f"[{name}] {tail.strip()[:300]}", flush=True)
        results.commit()
    return {name: p.returncode for name, p in procs.items()}


def run_family(tag):
    f = FAMILIES[tag]
    n = f["gpus_each"]
    for attempt in (1, 2):   # the scripts continue from the files on disk
        procs = {
            f"{tag}_a": pipeline(tag, [f["a"], "reasoning", tag, "a", f["b"]], list(range(0, n)), 21000, f"{tag}_a"),
            f"{tag}_b": pipeline(tag, [f["b"], "reasoning", tag, "b", f["a"]], list(range(n, 2 * n)), 22000, f"{tag}_b"),
        }
        codes = wait(procs, tag)
        print(f"Attempt {attempt}: exit codes {codes}", flush=True)
        if not any(codes.values()):
            break
    codes = wait({f"{tag}_direct": pipeline(tag, [f["direct"], "direct"], list(range(0, n)), 23000, f"{tag}_direct")}, tag)
    print(f"Direct model: exit codes {codes}", flush=True)
    results.commit()


@app.function(gpu="H100:4", cpu=24, memory=196608, timeout=20 * 3600, volumes=VOLUMES)
def run_phi4():
    run_family("phi4")


@app.function(gpu="H100:4", cpu=24, memory=196608, timeout=20 * 3600, volumes=VOLUMES)
def run_qwen32():
    run_family("qwen32")
