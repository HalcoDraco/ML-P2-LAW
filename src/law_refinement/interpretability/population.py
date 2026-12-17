"""Read the verified balanced study when available, preserving the earlier archive."""
import pandas as pd

from law_refinement.interpretability import DATA_DIR, RESULTS_DIR

BALANCED = DATA_DIR / "population_dimensions"


def balanced_available():
    return (BALANCED / "download_manifest.json").is_file()


def load_population():
    tables = []
    for name in ["population_representation_dimensions.csv", "population_dimension_bands.csv"]:
        if balanced_available():
            tables.append(pd.concat([pd.read_csv(BALANCED / task / name)
                                     for task in ["math", "sudoku", "maze"]], ignore_index=True))
        else:
            tables.append(pd.read_csv(DATA_DIR / "geometry" / name))
    return tuple(tables)


def write_scaling_tables():
    if not balanced_available():
        return
    tables = RESULTS_DIR / "tables"
    sensitivity = pd.concat([pd.read_csv(BALANCED/task/"sample_size_sensitivity.csv")
                             for task in ["math", "sudoku", "maze"]], ignore_index=True)
    sensitivity.to_csv(tables/"population_sample_size_sensitivity.csv", index=False)
    old = pd.read_csv(DATA_DIR / "geometry/population_representation_dimensions.csv")
    current, _ = load_population()
    paired = old.merge(current, on=["task", "point", "normalization"], suffixes=("_legacy", "_balanced"))
    paired.to_csv(tables/"population_scale_comparison.csv", index=False)
