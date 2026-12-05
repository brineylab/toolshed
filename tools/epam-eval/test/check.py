"""Check the evaluator against the FLAIRR fixtures' known answers.

run.sh runs the commands; this file reads their outputs. Legs:

  versions  asserted by run.sh: the wrapper exits nonzero on a pin
            mismatch, so reaching check.py means the rule-9 pins held.
  parents   the 40-PCP slice must yield 31 unique parents / 3779
            residues and a parents FASTA byte-identical to the fixture
            (which is that same command's output; its sha256 is recorded
            in fixture/flairr_slice.counts.json).
  regions   the per-PCP FWR/CDR bounds recomputed independently from the
            slice csv's own codon columns, using the arithmetic the
            engine documents (annotate_pcps.aa_regions_of_row): CDR
            bounds codon_start // 3 to codon_end // 3 + 1, FWRs filling
            the gaps, Python-style half-open intervals.
  ingest    the ablang2 slice matrix (toolshed ablang2@1.0.12 output for
            these 31 parents) scored through the engine's own
            branch-length optimization must reproduce the campaign's
            P4 stage-2 known answer (ablang2_slice_known.json, tolerance
            1e-4 relative: scipy is not a rule-9 pin, so its optimizer
            may drift the last float digits between builds).
  s5f       the full-corpus S5F leg must land within 1% relative of the
            paper's printed values (S1 Table C) -- the evaluator's own
            check, the same gate the campaign's P4 applies to S5F.

The paper's printed values are Ford et al. IgH S1 Table C, transcribed
in the campaign's records/paper_values.tsv.
"""
import json
import pathlib
import sys

import pandas as pd

REGIONS = ["FWR1", "CDR1", "FWR2", "CDR2", "FWR3", "CDR3", "FWR4"]

# S1 Table C, corpus "flairr" (Ford et al. IgH), model S5F, split all.
S5F_PAPER = {
    "overlap": 0.779,
    "r_precision": 0.106,
    "sub_accuracy": 0.261,
    "csp_perplexity": 8.33,
}
PAPER_TOL = 0.01  # relative, the campaign's P4 gate

# The slice fixtures' own recorded answers (flairr_slice.counts.json).
SLICE_N_PCP = 40
SLICE_N_PARENTS = 31
SLICE_RESIDUES = 3779
SLICE_PCP_SHA = "d7050eb2c74ebfc888ae894b49b80c157065feb696850d46d2b287a2eb7c134b"
SLICE_FASTA_SHA = "2017819aa4a0d268bce85266db7d182b0264ee9a3a79991f7862ec931390e1fb"

# The full FLAIRR corpus fixture through the engine's filter.
FLAIRR_N_PCP = 2407

KNOWN_TOL = 1e-4  # relative, see the ingest leg above


def close(got, want, tol, what):
    assert want is not None and got is not None, f"{what}: None (got {got!r}, want {want!r})"
    rel = abs(got - want) / abs(want)
    assert rel <= tol, f"{what}: got {got:.8g}, want {want:.8g} ({rel:.2e} relative > {tol})"


def main():
    from epam.utils import load_and_filter_pcp_df
    from netam.sequences import translate_sequence

    out = pathlib.Path(sys.argv[1])
    root = pathlib.Path(__file__).parent
    fixture = root / "fixture"

    # ---------------------------------------------------------- parents
    counts = json.loads((out / "slice_counts.json").read_text())
    assert counts["n_pcp_filtered"] == SLICE_N_PCP, counts["n_pcp_filtered"]
    assert counts["n_unique_parents"] == SLICE_N_PARENTS, counts["n_unique_parents"]
    assert counts["total_parent_residues"] == SLICE_RESIDUES, counts["total_parent_residues"]
    assert counts["nonstandard_residues"] == [], counts["nonstandard_residues"]
    assert counts["pcp_sha256"] == SLICE_PCP_SHA, counts["pcp_sha256"]
    fasta = (out / "slice_parents.fasta").read_bytes()
    assert fasta == (fixture / "flairr_slice_parents.fasta").read_bytes(), \
        "parents FASTA is not byte-identical to the fixture"
    import hashlib
    assert hashlib.sha256(fasta).hexdigest() == SLICE_FASTA_SHA
    print(f"parents: {SLICE_N_PCP} filtered PCPs -> {SLICE_N_PARENTS} unique parents, "
          f"{SLICE_RESIDUES} residues, FASTA byte-identical to the fixture")

    # --------------------------------------------------------- regions
    regions = pd.read_csv(out / "slice_regions.csv")
    assert list(regions.columns) == ["pcp_index", "parent_aa_length"] + [
        f"{region}_{end}" for region in REGIONS for end in ("start", "end")
    ], list(regions.columns)
    pcp = pd.read_csv(fixture / "flairr_slice.csv", index_col=0)
    assert len(regions) == SLICE_N_PCP == len(pcp), (len(regions), len(pcp))
    assert list(regions["pcp_index"]) == list(pcp.index)
    by_index = regions.set_index("pcp_index")
    for pcp_index, row in pcp.iterrows():
        expected = {
            "CDR1": (row["cdr1_codon_start"] // 3, row["cdr1_codon_end"] // 3 + 1),
            "CDR2": (row["cdr2_codon_start"] // 3, row["cdr2_codon_end"] // 3 + 1),
            "CDR3": (row["cdr3_codon_start"] // 3, row["cdr3_codon_end"] // 3 + 1),
        }
        expected["FWR1"] = (0, expected["CDR1"][0])
        expected["FWR2"] = (expected["CDR1"][1], expected["CDR2"][0])
        expected["FWR3"] = (expected["CDR2"][1], expected["CDR3"][0])
        expected["FWR4"] = (expected["CDR3"][1], len(translate_sequence(row["parent"])))
        got = by_index.loc[pcp_index]
        assert got["parent_aa_length"] == expected["FWR4"][1], (pcp_index, got["parent_aa_length"])
        for region in REGIONS:
            bounds = (got[f"{region}_start"], got[f"{region}_end"])
            assert bounds == expected[region], (pcp_index, region, bounds, expected[region])
    meta = json.loads((out / "slice_regions.csv.meta.json").read_text())
    assert meta["n_pcp"] == SLICE_N_PCP and meta["pcp_sha256"] == SLICE_PCP_SHA
    print(f"regions: {SLICE_N_PCP} PCPs, all 7 region bounds equal the csv's own "
          f"codon columns through the engine's arithmetic")

    # ---------------------------------------------------------- ingest
    known = json.loads((root / "ablang2_slice_known.json").read_text())
    metrics = json.loads((out / "ablang2_slice.metrics.json").read_text())
    performance = metrics["evaluate_dataset"]
    assert metrics["model"] == "AbLang2" == known["model"], metrics["model"]
    assert performance["pcp_count"] == known["pcp_count"] == SLICE_N_PCP, performance["pcp_count"]
    for key in ("r_precision", "sub_accuracy", "csp_perplexity", "cross_entropy"):
        close(float(performance[key]), float(known[key]), KNOWN_TOL, f"ablang2 slice {key}")
    close(metrics["overlap_raw_offsets"]["All"], known["overlap_raw_all"], KNOWN_TOL,
          "ablang2 slice overlap (raw offsets)")
    for region, want in known["overlap_imgt_grouped"].items():
        got = metrics["overlap_imgt_grouped"][region]
        if want is None:
            assert got is None, (region, got)
        else:
            close(got, want, KNOWN_TOL, f"ablang2 slice overlap imgt {region}")
    per_pcp = pd.read_csv(out / "ablang2_slice_per_pcp.csv")
    assert set(per_pcp["model"]) == {"AbLang2"} and per_pcp["pcp_index"].max() == SLICE_N_PCP - 1
    print(f"ingest: ablang2 slice metrics reproduce the P4 stage-2 known answer "
          f"(overlap imgt All={metrics['overlap_imgt_grouped']['All']:.6f}, "
          f"tol {KNOWN_TOL:g} relative)")

    # -------------------------------------------------------- selection
    # The files' values and the engine loaders are checked independently by
    # check_selection.py. Here the end-to-end aaprob outputs must be complete
    # and carry their explicit labels; these small-fixture numbers are not results.
    import h5py
    for filename, label in (
        ("s5f_ablang2_slice.hdf5", "S5F+AbLang2"),
        ("thrifty_ablang2_slice.hdf5", "Thrifty+AbLang2"),
    ):
        with h5py.File(out / filename, "r") as handle:
            assert handle.attrs["model_name"] == label, handle.attrs["model_name"]
            assert len(handle) == SLICE_N_PCP, (filename, len(handle))
    print("selection: S5FESM_mask and ThriftyESM_mask scored all 40 slice PCPs "
          "from the generated files; aaprob --label recorded S5F+AbLang2 and "
          "Thrifty+AbLang2")

    # ------------------------------------------------------------- s5f
    metrics = json.loads((out / "s5f_flairr.metrics.json").read_text())
    performance = metrics["evaluate_dataset"]
    assert metrics["model"] == "S5F", metrics["model"]
    assert performance["pcp_count"] == FLAIRR_N_PCP, performance["pcp_count"]
    assert metrics["data_set"].endswith("flairr.csv"), metrics["data_set"]
    overlap = metrics["overlap_imgt_grouped"]["All"]
    assert overlap is not None, "no IMGT-grouped overlap in the S5F metrics JSON"
    close(overlap, S5F_PAPER["overlap"], PAPER_TOL, "S5F flairr overlap (imgt-grouped)")
    for key in ("r_precision", "sub_accuracy", "csp_perplexity"):
        close(float(performance[key]), S5F_PAPER[key], PAPER_TOL, f"S5F flairr {key}")
    per_pcp = pd.read_csv(out / "s5f_flairr_per_pcp.csv")
    # The engine keys per-PCP terms by the PCP csv's own row index
    # (evaluate_dataset writes pcp_df.index, unreset), so on a full
    # corpus the index has gaps where the filter skipped rows (FLAIRR:
    # 2,407 of 2,798 rows, indices 2..2797). It is the same key as the
    # HDF5 matrix{pcp_index} groups and the regions side table, so the
    # right invariant is set equality with the filtered frame's index,
    # computed through the engine's own filter -- never 0..N-1.
    expected_indices = set(load_and_filter_pcp_df(fixture / "flairr.csv").index)
    assert set(per_pcp["model"]) == {"S5F"}, set(per_pcp["model"])
    assert set(per_pcp["pcp_index"]) == expected_indices, (
        f"per-PCP table holds {per_pcp['pcp_index'].nunique()} indices over "
        f"{per_pcp['region'].nunique()} regions; the filtered frame has "
        f"{len(expected_indices)} PCPs"
    )
    print(f"s5f: full FLAIRR ({FLAIRR_N_PCP} PCPs) overlap {overlap:.4f}, "
          f"r_precision {performance['r_precision']:.4f}, "
          f"sub_accuracy {performance['sub_accuracy']:.4f}, "
          f"csp_perplexity {performance['csp_perplexity']:.4f} -- all within "
          f"{PAPER_TOL:.0%} of the printed values; per-PCP terms cover the "
          f"filtered index set (csv row indices, gaps where rows were skipped)")
    print("ok")


if __name__ == "__main__":
    main()
