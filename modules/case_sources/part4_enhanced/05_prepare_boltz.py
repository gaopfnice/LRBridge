import argparse
import re
import yaml

from common import ROOT, read, save, sha256

AA = set("ACDEFGHIKLMNPQRSTVWY")


def run(chains_path):

    chains = read(chains_path)

    out = ROOT / "inputs/structures/boltz_yaml"

    out.mkdir(
        parents=True, exist_ok=True
    )

    jobs = []

    for job, q in chains.groupby("job_id"):

        assert re.fullmatch(
            r"[A-Za-z0-9_-]+",
            str(job)
        )

        if not q.identity_approved.eq(1).all():

            jobs.append({
                "job_id": job,
                "status":
                    "BLOCKED_MOLECULAR_IDENTITY"
            })

            continue

        assert q.chain_id.is_unique

        assert {
            "ligand", "receptor"
        } <= set(q.role)

        sequences = []

        for r in q.itertuples():

            seq = str(
                r.sequence
            ).strip().upper()

            assert seq

            assert set(seq) <= AA

            assert re.fullmatch(
                r"[A-Za-z0-9]+",
                str(r.chain_id)
            )

            assert r.construct_evidence

            sequences.append({
                "protein": {
                    "id": str(r.chain_id),
                    "sequence": seq
                }
            })

        # Do not request small-molecule
        # affinity prediction for proteins.

        data = {
            "version": 1,
            "sequences": sequences
        }

        path = out / f"{job}.yaml"

        path.write_text(
            yaml.safe_dump(
                data,
                sort_keys=False
            )
        )

        jobs.append({
            "job_id": job,
            "physical_pair_id":
                q.physical_pair_id.iloc[0],
            "job_group":
                q.job_group.iloc[0],
            "yaml_path": str(path),
            "yaml_sha256": sha256(path),
            "n_chains": len(q),
            "n_residues": int(
                q.sequence.str.len().sum()
            ),
            "status": "READY"
        })

    save(
        __import__("pandas").DataFrame(jobs),
        ROOT /
        "results/structures/boltz_jobs.tsv"
    )


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument(
        "--chains",
        required=True
    )

    a = p.parse_args()

    run(a.chains)
