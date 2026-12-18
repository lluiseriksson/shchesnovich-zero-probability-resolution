#!/usr/bin/env python3
"""Parse real LaTeX tables and inline constants in paper/main.tex and verify
1-to-1 parity against verify/manifest.json and lean/ShchesnovichZeroProb.lean,
plus enforce branding and style invariants.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX_PATH = ROOT / "paper" / "main.tex"
MANIFEST_PATH = ROOT / "verify" / "manifest.json"
LEAN_PATH = ROOT / "lean" / "ShchesnovichZeroProb.lean"
AUDIT_PATH = ROOT / "lean" / "AuditAxioms.lean"


def norm_frac(cell: str) -> str:
    s = cell.strip().strip("$").strip()
    m = re.fullmatch(r"\\frac\{([^}]+)\}\{([^}]+)\}", s)
    if m:
        return f"{m.group(1).strip()}/{m.group(2).strip()}"
    return s


def parse_tabular_rows(tex: str, label: str) -> list[list[str]]:
    idx = tex.find(r"\label{" + label + "}")
    assert idx != -1, f"Missing label {label}"
    start = tex.find(r"\midrule", idx)
    end = tex.find(r"\bottomrule", start)
    assert start != -1 and end != -1, f"Malformed table {label}"
    body = tex[start + len(r"\midrule"):end]
    rows: list[list[str]] = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        assert line.endswith(r"\\"), f"Unexpected row ending in {label}: {line}"
        line = line[:-2].strip()
        cells = [c.strip() for c in line.split("&")]
        rows.append(cells)
    return rows


def main() -> None:
    tex = TEX_PATH.read_text(encoding="utf-8")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    lean_src = LEAN_PATH.read_text(encoding="utf-8")
    audit_src = AUDIT_PATH.read_text(encoding="utf-8")

    # 1. Branding & style gates
    assert r"\author{Lluis Eriksson}" in tex, "Canonical author Lluis Eriksson missing"
    assert "pdfauthor={Lluis Eriksson}" in tex, "Canonical pdfauthor Lluis Eriksson missing"
    assert "Llu\u00eds" not in tex and r"Llu\'is" not in tex and r"Llu\'{\i}s" not in tex, (
        "Accented author name forbidden"
    )
    assert "\u2014" not in tex and "\u2013" not in tex, "Em/en dash forbidden in paper/main.tex"

    in_verb = False
    for lineno, line in enumerate(tex.splitlines(), 1):
        if r"\begin{verbatim}" in line:
            in_verb = True
            continue
        if r"\end{verbatim}" in line:
            in_verb = False
            continue
        if in_verb or line.lstrip().startswith("%"):
            continue
        assert "--" not in line, f"Double hyphen '--' forbidden on line {lineno}: {line}"

    low = tex.lower()
    for bad in ("axiom-free", "no axioms", "remains open"):
        assert bad not in low, f"Forbidden phrase '{bad}' found in paper/main.tex"

    # 2. Parse Table 1 real cells and compare against manifest.json
    t1_rows = parse_tabular_rows(tex, "tab:certificates")
    assert len(t1_rows) == 9, f"Expected 9 rows in Table 1, got {len(t1_rows)}"

    f1 = manifest["T3A_family1_N4"]
    f2 = manifest["T3B_family2_all_N"]
    f3 = manifest["T3C_family3_collective"]

    expected_t1 = [
        ("Family~I ($N=4, r=2$)", f1["P_zero"], f1["P_dist"], [f1["kappa"], f1["perturbation"]["1"]]),
        ("Family~I Anti-HOM", f1["P_antihom_1eq4"], f1["P_dist"], []),
        ("Family~I Harmonic", "0", f1["harmonic_P_dist"], ["1/2"]),
        ("Family~II ($N=5, r=3$)", f2["N5_r3_P_zero"], f2["UN_table"]["5"]["P_dist"], [f2["N5_r3_perturbation"]["1"]]),
        ("Family~II ($N=6$)", "0", f2["UN_table"]["6"]["P_dist"], [f2["hessenberg_345"]["3"]["per_W"]]),
        ("Family~II ($N=7$)", "0", f2["UN_table"]["7"]["P_dist"], [f2["hessenberg_345"]["4"]["per_W"]]),
        ("Family~III ($N=6, r=2$)", f3["N6_circulant_P_zero"], f3["N6_circulant_P_dist"], ["57/44", "$62$ subsets"]),
        ("Family~III ($N=8, r=2$)", "0", f3["all_m_hessenberg_5_12_13"]["4"]["P_dist"], [f3["all_m_hessenberg_5_12_13"]["4"]["y_last"]]),
        ("Family~III ($N=10, r=2$)", "0", f3["all_m_hessenberg_5_12_13"]["5"]["P_dist"], ["16/16"]),
    ]

    for row, (exp_fam, exp_p, exp_pdist, exp_tokens) in zip(t1_rows, expected_t1):
        assert len(row) == 5, f"Row column mismatch: {row}"
        assert row[0] == exp_fam, f"Family mismatch: {row[0]} vs {exp_fam}"
        assert norm_frac(row[2]) == exp_p, f"P mismatch in {exp_fam}: {row[2]} vs {exp_p}"
        assert norm_frac(row[3]) == exp_pdist, f"P_dist mismatch in {exp_fam}: {row[3]} vs {exp_pdist}"
        for tok in exp_tokens:
            assert tok in row[4], f"Token {tok} missing in {exp_fam} notes cell: {row[4]}"

    # 3. Verify inline constants in main.tex against manifest
    for term in f3["N6_circulant_terms"]:
        num, den = term.lstrip("-").split("/")
        needle = r"\frac{" + num + "}{" + den + "}"
        assert needle in tex, f"Missing N=6 term {term} in main.tex"
    p_pert_num, p_pert_den = f3["N6_circulant_P_pert_delta1"].split("/")
    assert (r"\frac{" + p_pert_num + "}{" + p_pert_den + "}") in tex, "Missing N=6 perturbed probability in main.tex"
    assert f"[{f3['N6_min_ov2']}, {f3['N6_max_ov2']}]" in tex, "Missing N=6 overlap range in main.tex"
    assert r"\frac{288}{625}" in tex, "Missing corrected 288/625 five-photon average in main.tex"
    assert r"\frac{144}{625}" not in tex, "Stale 144/625 typo still present in main.tex"

    # 4. Parse Table 2 real cells and verify 1-to-1 Lean theorem coverage
    t2_rows = parse_tabular_rows(tex, "tab:lean")
    tex_thms = []
    for row in t2_rows:
        assert len(row) == 4, f"Table 2 column mismatch: {row}"
        m = re.fullmatch(r"\\texttt\{([^}]+)\}", row[0])
        assert m, f"Malformed Lean theorem cell: {row[0]}"
        tex_thms.append(m.group(1).replace(r"\_", "_"))

    lean_thms = re.findall(r"^theorem\s+([A-Za-z0-9_]+)", lean_src, flags=re.MULTILINE)
    audit_thms = re.findall(r"^#print axioms\s+(?:[A-Za-z0-9_]+\.)*([A-Za-z0-9_]+)", audit_src, flags=re.MULTILINE)

    assert len(tex_thms) == 12, f"Expected 12 theorems in Table 2, got {len(tex_thms)}"
    assert tex_thms == lean_thms, f"Table 2 vs Lean mismatch: tex={tex_thms} lean={lean_thms}"
    assert audit_thms == lean_thms, f"AuditAxioms vs Lean mismatch: audit={audit_thms} lean={lean_thms}"

    print(f"TEX_PARITY_ALL_PASS (Table 1: {len(t1_rows)} rows, Table 2: {len(t2_rows)} Lean theorems, branding & style clean)")


if __name__ == "__main__":
    main()
