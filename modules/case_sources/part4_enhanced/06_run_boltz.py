import argparse
import os
import re
import shutil
import subprocess
import time

from pathlib import Path

import pandas as pd

from common import ROOT, read, save, sha256


def run(jobs_path, seed, samples, gpu, stage):

    jobs = read(jobs_path)

    jobs = jobs[
        jobs.status.eq("READY")
    ]

    executable = os.environ.get(
        "BOLTZ_BIN"
    ) or shutil.which("boltz")

    if executable is None:

        raise RuntimeError(
            "Boltz is not installed"
        )

    help_text = subprocess.check_output(
        [
            executable,
            "predict",
            "--help"
        ],
        text=True
    )

    required = [
        "--diffusion_samples",
        "--write_full_pae",
        "--seed",
        "--model",
        "--output_format"
    ]

    for flag in required:

        if flag not in help_text:

            raise RuntimeError(
                f"Unsupported CLI flag: {flag}"
            )

    root = (
        ROOT /
        "results/structures/boltz_runs"
        / stage
        / f"seed_{seed}"
    )

    root.mkdir(
        parents=True, exist_ok=True
    )

    env = os.environ.copy()

    env["CUDA_VISIBLE_DEVICES"] = str(gpu)

    rows = []

    for r in jobs.itertuples():

        job = str(r.job_id)

        assert re.fullmatch(
            r"[A-Za-z0-9_-]+", job
        )

        yaml_path = Path(
            r.yaml_path
        )

        assert sha256(yaml_path) == (
            r.yaml_sha256
        )

        out = root / job

        out.mkdir(
            parents=True, exist_ok=True
        )

        command = [
            executable,
            "predict",
            str(yaml_path),
            "--out_dir", str(out),
            "--cache",
            str(ROOT / "cache/boltz"),
            "--model", "boltz2",
            "--accelerator", "gpu",
            "--devices", "1",
            "--seed", str(seed),
            "--diffusion_samples",
            str(samples),
            "--max_parallel_samples", "1",
            "--output_format", "mmcif",
            "--write_full_pae",
            "--use_msa_server"
        ]

        start = time.monotonic()

        try:

            with open(
                out / "run.log", "w"
            ) as log:

                proc = subprocess.run(
                    command,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=14400,
                    check=False
                )

            status = (
                "EXIT_OK"
                if proc.returncode == 0
                else "FAILED"
            )

            rc = proc.returncode

        except subprocess.TimeoutExpired:

            status = "TIMEOUT"

            rc = -1

        confidence = list(
            out.rglob(
                "confidence_*_model_*.json"
            )
        )

        structures = list(
            out.rglob("*_model_*.cif")
        )

        if (
            status == "EXIT_OK"
            and len(confidence) == samples
            and len(structures) == samples
        ):

            status = "COMPLETE"

        elif status == "EXIT_OK":

            status = "INCOMPLETE_OUTPUT"

        rows.append({
            "job_id": job,
            "seed": seed,
            "stage": stage,
            "samples_expected": samples,
            "confidence_files":
                len(confidence),
            "structure_files":
                len(structures),
            "return_code": rc,
            "status": status,
            "elapsed_seconds":
                time.monotonic() - start,
            "run_directory": str(out),
            "command": " ".join(command)
        })

        save(
            pd.DataFrame(rows),
            root / "RUN_STATUS.tsv"
        )

        print(
            job, status,
            len(confidence),
            len(structures),
            flush=True
        )


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument("--jobs", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--samples", type=int, required=True)
    p.add_argument("--gpu", required=True)
    p.add_argument("--stage", required=True)

    a = p.parse_args()

    run(
        a.jobs, a.seed,
        a.samples, a.gpu,
        a.stage
    )
