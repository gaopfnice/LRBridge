"""Exact source identities only. Never infer a complex from an unknown alias."""
def accession_entity(value,human_accession_to_gene):
    value=str(value).strip()
    ids=value.removeprefix('COMPLEX:').split(',') if value.startswith('COMPLEX:') else [value]
    if not ids or any(v not in human_accession_to_gene for v in ids):return None
    genes={human_accession_to_gene[v] for v in ids}
    if not all(genes):return None
    return '&'.join(sorted(genes))

def official_complex_entity(value,official_complexes,human_genes):
    canonical=official_complexes[value] if value in official_complexes else value
    return canonical if canonical and all(v in human_genes for v in canonical.split('&')) else None
