"""
Experiment 5: Memory Utilization Analysis
=========================================

This experiment evaluates the memory efficiency of the hierarchical Mamdani
fuzzy recommender as the number of learner profiles increases.

Datasets
--------
data/dataset_100.csv
data/dataset_500.csv
data/dataset_1000.csv

Metrics
-------
1. Current memory usage after inference
2. Peak memory usage during inference
3. Peak memory per learner profile
4. Memory growth factor
5. Empirical memory complexity
6. Successful recommendation count

Method
------
Each dataset is processed after a warm-up run. Python's tracemalloc module is
used to measure memory allocated by the Python process during fuzzy inference.
Five measured runs are performed for each dataset, and the median peak memory
is used as the primary result.

Generated tables
----------------
tables/memory_utilization_summary.csv
tables/memory_repeated_runs.csv
tables/memory_growth_analysis.csv
tables/memory_model_statistics.csv

Generated figures
-----------------
figures/memory_usage_by_dataset.png
figures/memory_per_profile.png
figures/memory_growth_curve.png
figures/memory_complexity_fit.png

Run from the project root:

    python evaluation/experiment5_memory_utilization.py
"""

from __future__ import annotations

import gc
import statistics
import sys
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import pandas as pd


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Fuzzy-system imports
# ---------------------------------------------------------------------------

from fuzzy_engine.membership_functions import fuzzify_profile
from fuzzy_engine.pathway_rules import evaluate_pathway_rules
from fuzzy_engine.aggregation import aggregate_pathways
from fuzzy_engine.defuzzification import height_defuzzification
from fuzzy_engine.track_rules import evaluate_track_rules
from fuzzy_engine.track_inference import aggregate_tracks, defuzzify_track


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class MemoryUtilizationEvaluator:
    """Measure memory utilization across increasing dataset sizes."""

    REQUIRED_COLUMNS: Sequence[str] = (
        "Profile_ID",
        "Realistic",
        "Investigative",
        "Artistic",
        "Social",
        "Enterprising",
        "Conventional",
        "STEM_Performance",
        "Social_Performance",
        "Arts_Performance",
    )

    def __init__(
        self,
        dataset_paths: Sequence[Path | str],
        repetitions: int = 5,
        warmup_runs: int = 1,
        tables_directory: Path | str = PROJECT_ROOT / "tables",
        figures_directory: Path | str = PROJECT_ROOT / "figures",
    ) -> None:
        if repetitions < 2:
            raise ValueError("At least two measured repetitions are required.")

        if warmup_runs < 0:
            raise ValueError("Warm-up runs cannot be negative.")

        self.dataset_paths = [Path(path) for path in dataset_paths]
        self.repetitions = repetitions
        self.warmup_runs = warmup_runs
        self.tables_directory = Path(tables_directory)
        self.figures_directory = Path(figures_directory)

        self.tables_directory.mkdir(parents=True, exist_ok=True)
        self.figures_directory.mkdir(parents=True, exist_ok=True)

        self.repeated_runs: List[Dict[str, Any]] = []
        self.summary_rows: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def load_dataset(self, path: Path) -> pd.DataFrame:
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

        dataframe = pd.read_csv(path)

        if dataframe.empty:
            raise ValueError(f"Dataset is empty: {path}")

        missing_columns = [
            column
            for column in self.REQUIRED_COLUMNS
            if column not in dataframe.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Dataset '{path.name}' is missing required columns: "
                f"{missing_columns}"
            )

        return dataframe

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    @staticmethod
    def infer_profile(profile: pd.Series) -> Tuple[bool, bool]:
        """
        Process one learner profile.

        Returns
        -------
        tuple
            pathway recommendation generated,
            complete pathway-and-track recommendation generated
        """
        fuzzy_profile = fuzzify_profile(profile)

        pathway_rules = evaluate_pathway_rules(fuzzy_profile)
        pathway_outputs = aggregate_pathways(pathway_rules)
        pathway_result = height_defuzzification(
            pathway_outputs,
            pathway_rules,
        )

        pathway = pathway_result.get("recommended_pathway")

        if not pathway:
            return False, False

        track_rules = evaluate_track_rules(fuzzy_profile, pathway)
        track_outputs = aggregate_tracks(track_rules, pathway)
        track_result = defuzzify_track(track_outputs, track_rules)

        track = track_result.get("recommended_track")

        return True, bool(track)

    def process_dataset(self, dataframe: pd.DataFrame) -> Dict[str, int]:
        pathway_count = 0
        complete_count = 0

        for _, profile in dataframe.iterrows():
            pathway_generated, complete_generated = self.infer_profile(profile)

            pathway_count += int(pathway_generated)
            complete_count += int(complete_generated)

        return {
            "Pathway_Recommendations": pathway_count,
            "Complete_Recommendations": complete_count,
        }

    # ------------------------------------------------------------------
    # Memory measurement
    # ------------------------------------------------------------------

    @staticmethod
    def bytes_to_megabytes(value: int | float) -> float:
        return float(value) / (1024 ** 2)

    def measure_once(
        self,
        dataframe: pd.DataFrame,
    ) -> Dict[str, Any]:
        """
        Measure memory allocated during one complete dataset inference run.
        """
        gc.collect()

        if tracemalloc.is_tracing():
            tracemalloc.stop()

        tracemalloc.start()

        try:
            outcome = self.process_dataset(dataframe)
            current_bytes, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        current_mb = self.bytes_to_megabytes(current_bytes)
        peak_mb = self.bytes_to_megabytes(peak_bytes)

        return {
            "Current_Memory_MB": current_mb,
            "Peak_Memory_MB": peak_mb,
            "Pathway_Recommendations":
                outcome["Pathway_Recommendations"],
            "Complete_Recommendations":
                outcome["Complete_Recommendations"],
        }

    def benchmark_dataset(self, dataset_path: Path) -> None:
        dataframe = self.load_dataset(dataset_path)
        dataset_name = dataset_path.name
        profile_count = len(dataframe)

        print(
            f"\nMeasuring {dataset_name} "
            f"({profile_count} profiles)"
        )

        # Warm-up runs are intentionally not measured.
        for _ in range(self.warmup_runs):
            self.process_dataset(dataframe)

        current_values: List[float] = []
        peak_values: List[float] = []
        complete_counts: List[int] = []

        for run_number in range(1, self.repetitions + 1):
            measurement = self.measure_once(dataframe)

            current_mb = measurement["Current_Memory_MB"]
            peak_mb = measurement["Peak_Memory_MB"]

            current_values.append(current_mb)
            peak_values.append(peak_mb)
            complete_counts.append(
                measurement["Complete_Recommendations"]
            )

            self.repeated_runs.append(
                {
                    "Dataset": dataset_name,
                    "Profiles": profile_count,
                    "Run": run_number,
                    "Current_Memory_MB": round(current_mb, 8),
                    "Peak_Memory_MB": round(peak_mb, 8),
                    "Peak_Memory_Per_Profile_KB": round(
                        (peak_mb * 1024) / profile_count,
                        8,
                    ),
                    "Pathway_Recommendations":
                        measurement["Pathway_Recommendations"],
                    "Complete_Recommendations":
                        measurement["Complete_Recommendations"],
                }
            )

            print(
                f"  Run {run_number}: "
                f"current={current_mb:.6f} MB, "
                f"peak={peak_mb:.6f} MB"
            )

        mean_peak = statistics.mean(peak_values)
        median_peak = statistics.median(peak_values)
        min_peak = min(peak_values)
        max_peak = max(peak_values)
        std_peak = (
            statistics.stdev(peak_values)
            if len(peak_values) > 1
            else 0.0
        )

        mean_current = statistics.mean(current_values)
        median_current = statistics.median(current_values)

        self.summary_rows.append(
            {
                "Dataset": dataset_name,
                "Profiles": profile_count,
                "Repetitions": self.repetitions,
                "Mean_Current_Memory_MB": round(mean_current, 8),
                "Median_Current_Memory_MB": round(median_current, 8),
                "Mean_Peak_Memory_MB": round(mean_peak, 8),
                "Median_Peak_Memory_MB": round(median_peak, 8),
                "Minimum_Peak_Memory_MB": round(min_peak, 8),
                "Maximum_Peak_Memory_MB": round(max_peak, 8),
                "Peak_Memory_Standard_Deviation_MB": round(std_peak, 8),
                "Median_Peak_Memory_Per_Profile_KB": round(
                    (median_peak * 1024) / profile_count,
                    8,
                ),
                "Complete_Recommendations":
                    int(statistics.median(complete_counts)),
            }
        )

    # ------------------------------------------------------------------
    # Growth and empirical model
    # ------------------------------------------------------------------

    def build_growth_analysis(
        self,
        summary: pd.DataFrame,
    ) -> pd.DataFrame:
        ordered = summary.sort_values("Profiles").reset_index(drop=True)

        rows: List[Dict[str, Any]] = []

        for index, row in ordered.iterrows():
            if index == 0:
                rows.append(
                    {
                        "Dataset": row["Dataset"],
                        "Profiles": int(row["Profiles"]),
                        "Profile_Growth_Factor": 1.0,
                        "Peak_Memory_Growth_Factor": 1.0,
                        "Memory_To_Profile_Growth_Ratio": 1.0,
                    }
                )
                continue

            previous = ordered.iloc[index - 1]

            profile_growth = (
                row["Profiles"] / previous["Profiles"]
            )

            memory_growth = (
                row["Median_Peak_Memory_MB"]
                / previous["Median_Peak_Memory_MB"]
            )

            rows.append(
                {
                    "Dataset": row["Dataset"],
                    "Profiles": int(row["Profiles"]),
                    "Profile_Growth_Factor": round(
                        profile_growth,
                        4,
                    ),
                    "Peak_Memory_Growth_Factor": round(
                        memory_growth,
                        4,
                    ),
                    "Memory_To_Profile_Growth_Ratio": round(
                        memory_growth / profile_growth,
                        4,
                    ),
                }
            )

        return pd.DataFrame(rows)

    @staticmethod
    def linear_fit(
        x_values: Sequence[float],
        y_values: Sequence[float],
    ) -> Tuple[float, float, float]:
        """
        Fit y = slope*x + intercept and calculate R².
        """
        x_mean = statistics.mean(x_values)
        y_mean = statistics.mean(y_values)

        denominator = sum(
            (x - x_mean) ** 2
            for x in x_values
        )

        if denominator == 0:
            return 0.0, y_mean, 0.0

        slope = sum(
            (x - x_mean) * (y - y_mean)
            for x, y in zip(x_values, y_values)
        ) / denominator

        intercept = y_mean - slope * x_mean

        predictions = [
            slope * x + intercept
            for x in x_values
        ]

        residual_sum = sum(
            (actual - predicted) ** 2
            for actual, predicted in zip(y_values, predictions)
        )

        total_sum = sum(
            (actual - y_mean) ** 2
            for actual in y_values
        )

        r_squared = (
            1 - residual_sum / total_sum
            if total_sum != 0
            else 1.0
        )

        return slope, intercept, r_squared

    def build_model_statistics(
        self,
        summary: pd.DataFrame,
    ) -> pd.DataFrame:
        ordered = summary.sort_values("Profiles")

        profile_counts = (
            ordered["Profiles"]
            .astype(float)
            .tolist()
        )

        memory_values = (
            ordered["Median_Peak_Memory_MB"]
            .astype(float)
            .tolist()
        )

        slope, intercept, r_squared = self.linear_fit(
            profile_counts,
            memory_values,
        )

        predicted_2000 = slope * 2000 + intercept
        predicted_5000 = slope * 5000 + intercept

        if r_squared >= 0.95:
            interpretation = "Approximately linear O(n)"
        elif r_squared >= 0.80:
            interpretation = "Moderately linear memory growth"
        else:
            interpretation = "Memory growth is not strongly linear"

        rows = [
            ("Empirical_Model", "M(n) = a*n + b"),
            (
                "Slope_a_MB_Per_Profile",
                round(slope, 12),
            ),
            (
                "Intercept_b_MB",
                round(intercept, 10),
            ),
            (
                "Coefficient_of_Determination_R_Squared",
                round(r_squared, 6),
            ),
            (
                "Predicted_Peak_Memory_2000_Profiles_MB",
                round(max(0.0, predicted_2000), 6),
            ),
            (
                "Predicted_Peak_Memory_5000_Profiles_MB",
                round(max(0.0, predicted_5000), 6),
            ),
            (
                "Empirical_Complexity_Interpretation",
                interpretation,
            ),
            (
                "Measurement_Method",
                "Python tracemalloc peak allocated memory",
            ),
        ]

        return pd.DataFrame(
            rows,
            columns=["Statistic", "Value"],
        )

    # ------------------------------------------------------------------
    # Save outputs
    # ------------------------------------------------------------------

    def save_tables(self) -> None:
        summary = (
            pd.DataFrame(self.summary_rows)
            .sort_values("Profiles")
        )

        repeated = (
            pd.DataFrame(self.repeated_runs)
            .sort_values(["Profiles", "Run"])
        )

        growth = self.build_growth_analysis(summary)
        model = self.build_model_statistics(summary)

        summary.to_csv(
            self.tables_directory
            / "memory_utilization_summary.csv",
            index=False,
        )

        repeated.to_csv(
            self.tables_directory
            / "memory_repeated_runs.csv",
            index=False,
        )

        growth.to_csv(
            self.tables_directory
            / "memory_growth_analysis.csv",
            index=False,
        )

        model.to_csv(
            self.tables_directory
            / "memory_model_statistics.csv",
            index=False,
        )

        self.summary = summary
        self.repeated = repeated
        self.growth = growth
        self.model = model

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------

    def generate_memory_usage_figure(self) -> None:
        plt.figure(figsize=(8, 5))

        plt.bar(
            self.summary["Dataset"],
            self.summary["Median_Peak_Memory_MB"],
        )

        plt.xlabel("Dataset")
        plt.ylabel("Median Peak Memory (MB)")
        plt.title("Peak Memory Utilization by Dataset")
        plt.xticks(rotation=20)
        plt.tight_layout()

        plt.savefig(
            self.figures_directory
            / "memory_usage_by_dataset.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

    def generate_memory_per_profile_figure(self) -> None:
        plt.figure(figsize=(8, 5))

        plt.plot(
            self.summary["Profiles"],
            self.summary[
                "Median_Peak_Memory_Per_Profile_KB"
            ],
            marker="o",
        )

        plt.xlabel("Number of Learner Profiles")
        plt.ylabel("Median Peak Memory per Profile (KB)")
        plt.title("Memory Consumption per Learner Profile")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            self.figures_directory
            / "memory_per_profile.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

    def generate_memory_growth_curve(self) -> None:
        plt.figure(figsize=(8, 5))

        plt.plot(
            self.summary["Profiles"],
            self.summary["Median_Peak_Memory_MB"],
            marker="o",
        )

        plt.xlabel("Number of Learner Profiles")
        plt.ylabel("Median Peak Memory (MB)")
        plt.title("Memory Growth versus Dataset Size")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            self.figures_directory
            / "memory_growth_curve.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

    def generate_memory_complexity_fit(self) -> None:
        x = (
            self.summary["Profiles"]
            .astype(float)
            .tolist()
        )

        y = (
            self.summary["Median_Peak_Memory_MB"]
            .astype(float)
            .tolist()
        )

        slope, intercept, r_squared = self.linear_fit(x, y)

        x_line = list(
            range(
                int(min(x)),
                int(max(x)) + 1,
                10,
            )
        )

        y_line = [
            slope * value + intercept
            for value in x_line
        ]

        plt.figure(figsize=(8, 5))

        plt.scatter(
            x,
            y,
            label="Observed peak memory",
        )

        plt.plot(
            x_line,
            y_line,
            label=f"Linear fit (R²={r_squared:.4f})",
        )

        plt.xlabel("Number of Learner Profiles")
        plt.ylabel("Median Peak Memory (MB)")
        plt.title("Empirical Memory Complexity")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            self.figures_directory
            / "memory_complexity_fit.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

    def generate_figures(self) -> None:
        self.generate_memory_usage_figure()
        self.generate_memory_per_profile_figure()
        self.generate_memory_growth_curve()
        self.generate_memory_complexity_fit()

    # ------------------------------------------------------------------
    # Console output
    # ------------------------------------------------------------------

    def print_summary(self) -> None:
        print("\n" + "=" * 88)
        print("EXPERIMENT 5: MEMORY UTILIZATION ANALYSIS")
        print("=" * 88)

        display_columns = [
            "Dataset",
            "Profiles",
            "Median_Current_Memory_MB",
            "Median_Peak_Memory_MB",
            "Median_Peak_Memory_Per_Profile_KB",
        ]

        print(
            self.summary[
                display_columns
            ].to_string(index=False)
        )

        model_values = dict(
            zip(
                self.model["Statistic"],
                self.model["Value"],
            )
        )

        print("\nEmpirical memory model")
        print(
            "  R²: "
            f"{model_values['Coefficient_of_Determination_R_Squared']}"
        )
        print(
            "  Interpretation: "
            f"{model_values['Empirical_Complexity_Interpretation']}"
        )
        print(
            "  Predicted peak memory for 2,000 profiles: "
            f"{model_values['Predicted_Peak_Memory_2000_Profiles_MB']} MB"
        )
        print(
            "  Predicted peak memory for 5,000 profiles: "
            f"{model_values['Predicted_Peak_Memory_5000_Profiles_MB']} MB"
        )

        print("\nGenerated outputs")
        print(f"  Tables:  {self.tables_directory}")
        print(f"  Figures: {self.figures_directory}")
        print("=" * 88)

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def run(self) -> None:
        for dataset_path in self.dataset_paths:
            self.benchmark_dataset(dataset_path)

        self.save_tables()
        self.generate_figures()
        self.print_summary()

        print("\nExperiment 5 completed successfully.")


def main() -> None:
    datasets = [
        PROJECT_ROOT / "data" / "dataset_100.csv",
        PROJECT_ROOT / "data" / "dataset_500.csv",
        PROJECT_ROOT / "data" / "dataset_1000.csv",
    ]

    evaluator = MemoryUtilizationEvaluator(
        dataset_paths=datasets,
        repetitions=5,
        warmup_runs=1,
        tables_directory=PROJECT_ROOT / "tables",
        figures_directory=PROJECT_ROOT / "figures",
    )

    evaluator.run()


if __name__ == "__main__":
    main()