"""Reproducibility checks for the evidence and the report's numerical claims."""
import hashlib
import json

import numpy as np
import pandas as pd

from BAIGES.interpretability import HERE
from BAIGES.interpretability.population import BALANCED, balanced_available, load_population


def source_integrity():
    manifest = json.loads((HERE / "data/manifest.json").read_text())
    for relative, expected in manifest["files"].items():
        actual = hashlib.sha256((HERE / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Bundled evidence changed: {relative}")
    return len(manifest["files"])


def population_integrity(dimensions):
    if not balanced_available():
        return {}
    manifest = json.loads((BALANCED / "download_manifest.json").read_text())
    for name, info in manifest.items():
        assert hashlib.sha256((BALANCED / name).read_bytes()).hexdigest() == info["sha256"], name
    if (BALANCED/"run_receipt.json").exists():
        receipt = json.loads((BALANCED/"run_receipt.json").read_text())
        if "code_snapshot" in receipt:
            snapshot = receipt["code_snapshot"]
            assert hashlib.sha256((HERE/snapshot["path"]).read_bytes()).hexdigest() == snapshot["sha256"]
    dense_checks = 0
    executed_sources = json.loads((BALANCED/"source_hashes.json").read_text())
    for task in ["math", "sudoku", "maze"]:
        sample = json.loads((BALANCED/task/"sample.json").read_text())
        records = sample["records"]
        reference = json.loads((HERE/"data/geometry_full_width/metadata"/task/"records.json").read_text())
        assert [r["id"] for r in records] == [r["id"] for r in reference]
        assert len(records) == 1000 and sample["total_positions"] == 8000
        assert all(len(set(r["positions"])) == 8 for r in records)
        checks = json.loads((BALANCED/task/"checks.json").read_text())
        assert sample["protocol"]["collector_sha256"] == executed_sources[
            "source/BAIGES/interpretability/geometry/population_collect.py"]
        assert checks["analysis_sha256"] == executed_sources[
            "source/BAIGES/interpretability/geometry/population_analysis.py"]
        original = json.loads((HERE/"protocols"/f"geometry_{task}.json").read_text())
        assert sample["protocol"]["checkpoint_sha256"] == original["checkpoint_sha256"]
        assert sample["protocol"]["steps"] == original["steps"]
        assert checks["reference_decodes_verified"] == 1000
        assert checks["bootstrap_max_error"] < 1.e-10 and checks["numpy_spectrum_checks"] == 2
        dense_checks += checks["bootstrap_dense_checks"]
        with np.load(BALANCED/task/"spectra.npz", allow_pickle=False) as spectra:
            for row in dimensions[dimensions.task == task].itertuples():
                values = spectra[row.point+"_"+row.normalization]
                assert (values >= 0).all() and (np.diff(values) <= 1.e-10).all()
                total = values.sum()
                rank = 0 if total <= 1.e-20 else 1+int((values.cumsum() < .9*total).sum())
                assert row.d90 == rank and row.n_rows == 8000 and row.n_problems == 1000
                ratio = 0. if total <= 1.e-20 else total**2/np.square(values).sum()
                np.testing.assert_allclose(row.participation_ratio, ratio, rtol=1.e-10)
        sensitivity = pd.read_csv(BALANCED/task/"sample_size_sensitivity.csv")
        assert set(sensitivity.n_problems) == {128, 256, 512, 1000}
        full = sensitivity[sensitivity.n_problems == 1000].merge(
            dimensions[(dimensions.task == task) & (dimensions.normalization == "raw")], on="point")
        assert full.d90_x.eq(full.d90_y).all()
    return dict(population_inputs_per_task=1000, population_vectors_per_task=8000,
                population_positions_per_input=8, population_evidence_files=len(manifest),
                population_reference_decodes_verified=3000, population_bootstrap_dense_checks=dense_checks)


def main():
    from pypdf import PdfReader
    from BAIGES.interpretability.analysis import choose
    checks = {"verified_evidence_files": source_integrity()}
    tables = HERE / "results/tables"
    clocks = pd.read_csv(tables / "main_clock_effects.csv")
    expected = {"math": (7, 133), "sudoku": (420, 478), "maze": (439, 488)}
    for task, (held, restarted) in expected.items():
        row = choose(clocks, task=task)
        assert row.n == 500 and row.blocks == 250
        assert (row.b_correct, row.a_correct) == (held, restarted)
        assert row.low_pp > 0 and row.holm_p < .05
    robustness = pd.read_csv(tables / "robustness.csv")
    failures = choose(robustness, kind="unrelated", subset="fresh_succeeds_reuse_fails")
    assert (failures.n, failures.valid_but_wrong, failures.repeats_original_numeric_answer) == (337, 295, 4)
    length_matched = choose(robustness, kind="unrelated", subset="equal_prompt_length")
    assert length_matched.n == 430 and round(length_matched.effect_pp, 1) == -67.0
    rewording = choose(robustness, kind="paraphrase", subset="prompt_delta_at_most_4")
    assert rewording.n == 171 and round(rewording.effect_pp, 1) == -26.3
    endpoints = pd.read_csv(HERE / "data/revisions/math/endpoints.csv")
    rewording = endpoints[(endpoints.kind == "paraphrase") & (endpoints.clock == "restart") &
                         (endpoints.run_budget == 64) & (endpoints.reading == 64)]
    for arm, reached, lost, final in [("reuse", 282, 47, 235), ("fresh", 406, 8, 398)]:
        runs = rewording[rewording.arm == arm]
        assert len(runs) == 500
        assert (runs.ever_correct.sum(), runs.lost_correct.sum(), runs.correct.sum()) == (reached, lost, final)
    if balanced_available():
        for task, directions in [("sudoku", 8), ("maze", 1)]:
            with np.load(BALANCED / task / "spectra.npz", allow_pickle=False) as spectra:
                values = spectra["outgoing_carry_raw"]
                assert values[:directions].sum() / values.sum() > .9999
    audit = json.loads((HERE / "data/revisions/clock_values_verified.json").read_text())
    for task in expected:
        assert audit[task]["restart"]["end"] == audit[task]["hold"]["end"]
        assert audit[task]["restart"]["start"] == [1.0]
    structure = pd.read_csv(tables / "structural_summary.csv")
    reference = pd.read_csv(HERE / "data/geometry_full_width/structural_summary.csv")
    keys = ["task", "point", "source", "metric", "relation", "split"]
    paired = structure.merge(reference, on=keys, suffixes=("", "_old"))
    assert not structure.duplicated(keys).any()
    assert len(paired) == int(reference.n.gt(0).sum())
    for name in ["mean", "ci_low", "ci_high"]:
        np.testing.assert_allclose(paired[name], paired[name + "_old"], atol=1e-12)
    # Verify that spatial maps contain measured values, not relation masks.
    offsets = pd.read_csv(tables / "spatial_offset_summary.csv")
    original = pd.read_csv(HERE / "data/geometry_full_width/spatial_summary.csv")
    original = original[(original.point == "block_04") & (original.metric == "vector_fluctuation") & (original.split == "all")]
    paired = offsets.merge(original, on=["task", "dr", "dc"], suffixes=("", "_old"))
    np.testing.assert_allclose(paired["mean"], paired.mean_old, atol=1e-12)
    assert not ((offsets.dr == 0) & (offsets.dc == 0)).any()
    assert offsets.groupby("task")["mean"].nunique().min() > 100
    assert offsets["mean"].between(-.075, .30).all(), "Do not clip main heatmap values"
    pdf = PdfReader(HERE / "paper/interpretability.pdf")
    assert len(pdf.pages) == 2, "Expected one main page and one appendix of tables"
    text = [page.extract_text() for page in pdf.pages]
    assert all(word in text[0] for word in ["86.6", "53.0", "47.0", "79.6", "26.6", "93.4"])
    assert all(label in text[0] for label in ["Figure 1", "Figure 2"])
    assert "Appendix" not in text[0] and "??" not in text[0]
    assert all(label in text[1] for label in ["Appendix", "Table A1", "Table A2", "Table A3"])
    assert "Figure A" not in text[1], "Keep the appendix focused on tables"
    assert "Not identifiable" not in " ".join(text)
    assert "*" not in text[0], "Explain uncertainty without significance stars"
    accuracy = pd.read_csv(tables / "revision_accuracy_grid.csv")
    comparisons = pd.read_csv(tables / "revision_comparisons.csv")
    assert len(accuracy) == 208 and len(comparisons) == 52
    for task in ["math", "sudoku", "maze"]:
        original = pd.read_csv(HERE / "data/revisions" / task / "endpoints.csv")
        expected_accuracy = original.groupby(["kind", "clock", "arm", "reading"]).correct.agg(["sum", "count"])
        for row in accuracy[accuracy.task == task].itertuples():
            expected_row = expected_accuracy.loc[(row.kind, row.clock, row.arm, row.budget)]
            assert row.correct == expected_row["sum"] and row.n == expected_row["count"] == 500
            assert row.low <= row.accuracy <= row.high
        for row in comparisons[comparisons.task == task].itertuples():
            np.testing.assert_allclose(row.gain, row.restart_reuse - row.restart_fresh, atol=1e-12)
    explorer = (HERE / "results/figures/revision_explorer.html").read_text()
    payload = explorer.split('<script id="revision-data" type="application/json">', 1)[1].split('</script>', 1)[0]
    embedded = json.loads(payload)
    assert len(embedded["accuracy"]) == 208 and len(embedded["comparisons"]) == 52
    assert "__PLOTLY_JS__" not in explorer and "__REVISION_DATA__" not in explorer
    dimensions = pd.read_csv(tables / "population_dimensions.csv")
    checks.update(population_integrity(dimensions))
    if not balanced_available():
        for task, middle, expected_middle, expected_carry in [
            ("math", "block_06", 21, 72), ("sudoku", "block_04", 21, 8),
            ("maze", "block_04", 30, 1),
        ]:
            assert choose(dimensions, task=task, normalization="raw", point=middle).d90 == expected_middle
            assert choose(dimensions, task=task, normalization="raw", point="outgoing_carry").d90 == expected_carry
        assert (dimensions.n_rows == 512).all()
    _, dimension_bands = load_population()
    observed = dimensions[dimensions.normalization == "raw"].merge(
        dimension_bands, on=["task", "point"], suffixes=("", "_band"), validate="one_to_one")
    assert len(observed) == len(dimension_bands) == 34
    assert observed.d90.eq(observed.d90_band).all()
    assert observed.n_rows.eq(observed.n_rows_band).all()
    assert observed.n_problems.eq(observed.n_problems_band).all()
    assert (observed.low.le(observed.d90) & observed.high.ge(observed.d90)).all()
    assert dimension_bands.replicates.eq(5000).all()
    band_protocol = json.loads((HERE / "data/geometry/population_dimension_bands.json").read_text())
    assert band_protocol["dense_checks"] == 272
    assert "not population-rank confidence intervals" in band_protocol["interpretation"]
    support = pd.read_csv(tables / "supporting_geometry.csv")
    assert support.n.eq(128).all()
    assert ((support.clock_low < support.clock_ratio) & (support.clock_ratio < support.clock_high)).all()
    log = (HERE / "paper/build/interpretability.log").read_text()
    assert "Overfull" not in log and "undefined references" not in log
    full_checks = json.loads((HERE / "data/geometry_full_width/checks.json").read_text())
    assert all(full_checks[t]["count"] == 1000 and full_checks[t]["online_vs_dense_max_error"] < 5e-7
               for t in ["math", "sudoku", "maze"])
    replication = pd.read_csv(HERE / "data/geometry_full_width/evaluation_replication.csv")
    assert len(replication) == 3000 and replication.correct_new.eq(replication.correct_reference).all()
    changes = pd.read_csv(tables / "layer_changes.csv")
    assert choose(changes, task="sudoku").ci_high < 0
    assert choose(changes, task="math").ci_low > 0
    tests = pd.read_csv(tables / "centering_layer_tests.csv")
    last_math = choose(tests, task="math", point="block_12", metric="vector_fluctuation",
                       relation="same_identifier_exact_token_pair")
    assert last_math.family_size == 30 and last_math.holm_p < .05
    checks.update(main_pages=1, appendix_pages=1, report_words=len(text[0].split()),
                  structural_bootstrap_matches_archive=True, spatial_maps_match_observations=True,
                  spatial_coordinate_projection=None, spatial_inputs_per_task=1000,
                  original_evaluation_labels_reproduced=3000,
                  revision_accuracy_cells_verified=208, revision_comparisons_verified=52,
                  fixed_axis_dimension_ranges_verified=34, dimension_range_dense_checks=272,
                  dense_comparisons=sum(full_checks[t]["checks"] for t in ["math", "sudoku", "maze"]),
                  paired_clock_effects_significant_after_holm=True)
    (HERE / "results/validation.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
