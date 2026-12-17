from pathlib import Path
import argparse
import hashlib
import json
import time

import requests
import pandas as pd
import numpy as np

from prepare_part4 import read, save

URL = (
    "https://www.ebi.ac.uk/europepmc/"
    "webservices/rest/search"
)

HEADERS = {
    "User-Agent": "CRLM-LR-CRC-research/1.0"
}


def literature_query(
    ligand, receptor, aliases_l, aliases_r
):
    def entity(names):
        names = sorted(set(
            str(x).strip()
            for x in names
            if str(x).strip()
        ))

        if any('"' in x for x in names):
            raise ValueError("Invalid alias")

        return "(" + " OR ".join(
            f'TITLE_ABS:"{x}"'
            for x in names
        ) + ")"

    return (
        entity([ligand] + aliases_l)
        + " AND "
        + entity([receptor] + aliases_r)
    )


def search_europepmc(query, cache, max_pages=20):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)

    key = hashlib.sha256(
        query.encode()
    ).hexdigest()

    path = cache / f"{key}.json"

    if path.exists():
        return json.loads(path.read_text())

    cursor = "*"
    results = []

    hit_count = None
    complete = False

    for _ in range(max_pages):

        params = {
            "query": query,
            "format": "json",
            "resultType": "core",
            "pageSize": 100,
            "cursorMark": cursor
        }

        response = None

        for retry in range(3):
            try:
                response = requests.get(
                    URL,
                    params=params,
                    headers=HEADERS,
                    timeout=45
                )
                response.raise_for_status()
                break

            except requests.RequestException:
                response = None
                time.sleep(2 ** retry)

        if response is None:
            return {
                "status": "SEARCH_FAILED",
                "query": query,
                "results": results
            }

        obj = response.json()

        hit_count = obj.get("hitCount")

        page = obj.get(
            "resultList", {}
        ).get("result", [])

        results.extend(page)

        nxt = obj.get("nextCursorMark")

        if (
            not page
            or not nxt
            or nxt == cursor
            or (
                hit_count is not None
                and len(results) >= hit_count
            )
        ):
            complete = True
            break

        cursor = nxt
        time.sleep(0.4)

    output = {
        "status":
            "SEARCH_COMPLETE"
            if complete else "SEARCH_TRUNCATED",
        "query": query,
        "hit_count": hit_count,
        "results": results
    }

    path.write_text(
        json.dumps(output, ensure_ascii=False)
    )

    return output


def retrieve(queue_path, alias_path, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    q = read(queue_path)

    aliases = read(alias_path)

    assert {
        "gene", "alias", "source"
    } <= set(aliases)

    amap = aliases.groupby(
        "gene"
    ).alias.apply(list).to_dict()

    rows = []
    statuses = []

    from concurrent.futures import ThreadPoolExecutor, as_completed

    def one(r):
        query = literature_query(r.ligand, r.receptor,
                                 amap.get(r.ligand, []), amap.get(r.receptor, []))
        result = search_europepmc(query, out / "cache")
        status = {"review_id": r.review_id, "query": query,
                  "status": result["status"], "hit_count": result.get("hit_count")}
        hits = [{"review_id": r.review_id, "pmid": hit.get("pmid"),
                 "pmcid": hit.get("pmcid"), "doi": hit.get("doi"),
                 "title": hit.get("title"), "year": hit.get("pubYear"),
                 "abstract": hit.get("abstractText"), "source": hit.get("source"),
                 "record_id": hit.get("id")} for hit in result["results"]]
        return status, hits

    # Identical queries, pagination and response validation; independent HTTP
    # work runs concurrently without reducing review coverage or page budgets.
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(one, r) for r in q.itertuples()]
        for i, future in enumerate(as_completed(futures), 1):
            status, hits = future.result()
            statuses.append(status); rows.extend(hits)
            print("LITERATURE", i, len(q), status["review_id"],
                  status["status"], status["hit_count"], flush=True)
    statuses.sort(key=lambda r: r["review_id"])
    rows.sort(key=lambda r: (r["review_id"], str(r["record_id"])))

    save(
        pd.DataFrame(statuses),
        out / "literature_search_status.tsv"
    )

    save(
        pd.DataFrame(rows, columns=[
            "review_id", "pmid", "pmcid",
            "doi", "title", "year", "abstract",
            "source", "record_id"
        ]),
        out / "literature_hits.tsv"
    )


def summarize_review(
    queue_path, reviewed_path, out
):
    queue = read(queue_path)
    reviewed = read(reviewed_path)

    required = {
        "review_id",
        "evidence_type",
        "review_status",
        "independence_status",
        "identity_status",
        "primary_publication_id",
        "experiment_id",
        "source_url",
        "evidence_description"
    }

    assert required <= set(reviewed)

    allowed = {
        "DIRECT_BINDING",
        "RECEPTOR_DEPENDENT_FUNCTION",
        "PHYSICAL_ASSOCIATION",
        "MOLECULAR_COMPATIBILITY",
        "NO_SUFFICIENT_EVIDENCE",
        "MOLECULAR_CONFLICT",
        "PENDING"
    }

    assert set(
        reviewed.evidence_type
    ) <= allowed

    assert set(
        reviewed.review_id
    ) <= set(queue.review_id)

    rows = []

    for r in queue.itertuples():

        q = reviewed[
            reviewed.review_id.eq(r.review_id)
        ]

        completed = (
            len(q) > 0
            and q.review_status.eq(
                "REVIEWED"
            ).all()
            and not q.evidence_type.eq(
                "PENDING"
            ).any()
        )

        independent = q[
            q.independence_status.eq(
                "INDEPENDENT"
            )
            & q.identity_status.eq(
                "EXACT_OR_AUDITED_COMPLEX"
            )
            & q.review_status.eq("REVIEWED")
        ]

        direct = independent.evidence_type.eq(
            "DIRECT_BINDING"
        ).any()

        functional = independent.evidence_type.eq(
            "RECEPTOR_DEPENDENT_FUNCTION"
        ).any()

        conflict = q.evidence_type.eq(
            "MOLECULAR_CONFLICT"
        ).any()

        physical = independent.evidence_type.eq(
            "PHYSICAL_ASSOCIATION"
        ).any()

        compatible = q.evidence_type.eq(
            "MOLECULAR_COMPATIBILITY"
        ).any()

        if not completed:
            grade = "Pending"
        elif conflict:
            grade = "F"
        elif direct:
            grade = "A"
        elif functional:
            grade = "B"
        elif physical:
            grade = "C"
        elif compatible:
            grade = "D"
        else:
            grade = "E"

        independent_publications = (
            independent[
                independent.evidence_type.isin([
                    "DIRECT_BINDING",
                    "RECEPTOR_DEPENDENT_FUNCTION",
                    "PHYSICAL_ASSOCIATION"
                ])
            ].primary_publication_id.dropna().nunique()
        )

        rows.append({
            "review_id": r.review_id,
            "physical_pair_id":
                r.physical_pair_id,
            "ligand": r.ligand,
            "receptor": r.receptor,
            "review_complete": completed,
            "grade": grade,
            "direct_binding": bool(direct),
            "functional_support": bool(functional),
            "molecular_conflict": bool(conflict),
            "n_independent_publications":
                independent_publications
        })

    save(pd.DataFrame(rows), out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()

    p.add_argument(
        "--mode",
        choices=["retrieve", "summarize"],
        required=True
    )

    p.add_argument("--queue", required=True)
    p.add_argument("--aliases")
    p.add_argument("--reviewed")
    p.add_argument("--out", required=True)

    a = p.parse_args()

    if a.mode == "retrieve":
        retrieve(
            a.queue, a.aliases, a.out
        )
    else:
        summarize_review(
            a.queue, a.reviewed, a.out
        )
