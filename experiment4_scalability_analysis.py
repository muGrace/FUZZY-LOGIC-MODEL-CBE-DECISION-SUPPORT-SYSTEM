"""
Experiment 4: Scalability Analysis
==================================

This experiment evaluates how the execution time of the hierarchical Mamdani
fuzzy recommender changes as the number of learner profiles increases.

Datasets
--------
data/dataset_100.csv
data/dataset_500.csv
data/dataset_1000.csv

Metrics
-------
1. Total processing time
2. Average processing time per learner
3. Throughput (profiles per second)
4. Relative growth in runtime
5. Empirical linearity of runtime against dataset size
6. Successful recommendation count

Method
------
Each dataset is processed repeatedly after one warm-up run. The median runtime
is used as the primary scalability measure because it is less sensitive to
temporary operating-system and background-process fluctuations.

Generated tables
----------------
tables/scalability_summary.csv
tables/scalability_repeated_runs.csv
tables/scalability_growth_analysis.csv
tables/scalability_model_statistics.csv

Generated figures
-----------------
figures/scalability_processing_time.png
figures/scalability_time_per_profile.png
figures/scalability_throughput.png
figures/scalability_runtime_fit.png

Run from the project root:

    python evaluation/experiment4_scalability_analysis.py
"""

from __future__ import annotations

import gc
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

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

class ScalabilityEvaluator:
    """Benchmark the fuzzy recommender across increasing dataset sizes."""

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

        missing = [
            column
            for column in self.REQUIRED_COLUMNS
            if column not in dataframe.columns
        ]

        if missing:
            raise ValueError(
                f"Dataset '{path.name}' is missing required columns: {missing}"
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
            (pathway_generated, complete_recommendation_generated)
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
    # Benchmarking
    # ------------------------------------------------------------------

    def benchmark_dataset(
        self,
        dataset_path: Path,
    ) -> None:
        dataframe = self.load_dataset(dataset_path)
        dataset_name = dataset_path.name
        profile_count = len(dataframe)

        print(f"\nBenchmarking {dataset_name} ({profile_count} profiles)")

        for _ in range(self.warmup_runs):
            self.process_dataset(dataframe)

        runtimes: List[float] = []
        successful_counts: List[int] = []

        for run_number in range(1, self.repetitions + 1):
            gc.collect()

            start = time.perf_counter()
            outcome = self.process_dataset(dataframe)
            elapsed = time.perf_counter() - start

            runtimes.append(elapsed)
            successful_counts.append(
                outcome["Complete_Recommendations"]
            )

            self.repeated_runs.append(
                {
                    "Dataset": dataset_name,
                    "Profiles": profile_count,
                    "Run": run_number,
                    "Processing_Time_Seconds": round(elapsed, 8),
                    "Time_Per_Profile_Milliseconds": round(
                        (elapsed / profile_count) * 1000,
                        8,
                    ),
                    "Throughput_Profiles_Per_Second": round(
                        profile_count / elapsed,
                        4,
                    ),
                    "Pathway_Recommendations":
                        outcome["Pathway_Recommendations"],
                    "Complete_Recommendations":
                        outcome["Complete_Recommendations"],
                }
            )

            print(
                f"  Run {run_number}: {elapsed:.6f} s "
                f"({(elapsed/profile_count)*1000:.4f} ms/profile)"
            )

        mean_time = statistics.mean(runtimes)
        median_time = statistics.median(runtimes)
        min_time = min(runtimes)
        max_time = max(runtimes)
        std_time = (
            statistics.stdev(runtimes)
            if len(runtimes) > 1
            else 0.0
        )

        self.summary_rows.append(
            {
                "Dataset": dataset_name,
                "Profiles": profile_count,
                "Repetitions": self.repetitions,
                "Mean_Processing_Time_Seconds": round(mean_time, 8),
                "Median_Processing_Time_Seconds": round(median_time, 8),
                "Minimum_Processing_Time_Seconds": round(min_time, 8),
                "Maximum_Processing_Time_Seconds": round(max_time, 8),
                "Processing_Time_Standard_Deviation": round(std_time, 8),
                "Median_Time_Per_Profile_Milliseconds": round(
                    (median_time / profile_count) * 1000,
                    8,
                ),
                "Median_Throughput_Profiles_Per_Second": round(
                    profile_count / median_time,
                    4,
                ),
                "Complete_Recommendations":
                    int(statistics.median(successful_counts)),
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
                        "Runtime_Growth_Factor": 1.0,
                        "Scalability_Ratio_Runtime_To_Profile_Growth": 1.0,
                    }
                )
                continue

            previous = ordered.iloc[index - 1]

            profile_growth = row["Profiles"] / previous["Profiles"]
            runtime_growth = (
                row["Median_Processing_Time_Seconds"]
                / previous["Median_Processing_Time_Seconds"]
            )

            rows.append(
                {
                    "Dataset": row["Dataset"],
                    "Profiles": int(row["Profiles"]),
                    "Profile_Growth_Factor": round(profile_growth, 4),
                    "Runtime_Growth_Factor": round(runtime_growth, 4),
                    "Scalability_Ratio_Runtime_To_Profile_Growth": round(
                        runtime_growth / profile_growth,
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
        Compute y = slope*x + intercept and coefficient of determination R²
        without requiring NumPy.
        """
        n = len(x_values)
        x_mean = statistics.mean(x_values)
        y_mean = statistics.mean(y_values)

        denominator = sum((x - x_mean) ** 2 for x in x_values)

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

        ss_residual = sum(
            (actual - predicted) ** 2
            for actual, predicted in zip(y_values, predictions)
        )

        ss_total = sum(
            (actual - y_mean) ** 2
            for actual in y_values
        )

        r_squared = (
            1 - (ss_residual / ss_total)
            if ss_total != 0
            else 1.0
        )

        return slope, intercept, r_squared

    def build_model_statistics(
        self,
        summary: pd.DataFrame,
    ) -> pd.DataFrame:
        ordered = summary.sort_values("Profiles")
        x = ordered["Profiles"].astype(float).tolist()
        y = ordered[
            "Median_Processing_Time_Seconds"
        ].astype(float).tolist()

        slope, intercept, r_squared = self.linear_fit(x, y)

        predicted_2000 = slope * 2000 + intercept
        predicted_5000 = slope * 5000 + intercept

        rows = [
            ("Empirical_Model", "T(n) = a*n + b"),
            ("Slope_a_Seconds_Per_Profile", round(slope, 10)),
            ("Intercept_b_Seconds", round(intercept, 10)),
            ("Coefficient_of_Determination_R_Squared", round(r_squared, 6)),
            (
                "Predicted_Runtime_2000_Profiles_Seconds",
                round(max(0.0, predicted_2000), 6),
            ),
            (
                "Predicted_Runtime_5000_Profiles_Seconds",
                round(max(0.0, predicted_5000), 6),
            ),
            (
                "Empirical_Complexity_Interpretation",
                (
                    "Approximately linear O(n)"
                    if r_squared >= 0.95
                    else "Runtime growth is not strongly linear"
                ),
            ),
        ]

        return pd.DataFrame(rows, columns=["Statistic", "Value"])

    # ------------------------------------------------------------------
    # Save outputs
    # ------------------------------------------------------------------

    def save_tables(self) -> None:
        summary = pd.DataFrame(self.summary_rows).sort_values("Profiles")
        repeated = pd.DataFrame(self.repeated_runs).sort_values(
            ["Profiles", "Run"]
        )
        growth = self.build_growth_analysis(summary)
        model = self.build_model_statistics(summary)

        summary.to_csv(
            self.tables_directory / "scalability_summary.csv",
            index=False,
        )
        repeated.to_csv(
            self.tables_directory / "scalability_repeated_runs.csv",
            index=False,
        )
        growth.to_csv(
            self.tables_directory / "scalability_growth_analysis.csv",
            index=False,
        )
        model.to_csv(
            self.tables_directory / "scalability_model_statistics.csv",
            index=False,
        )

        self.summary = summary
        self.repeated = repeated
        self.growth = growth
        self.model = model

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------

    def generate_processing_time_figure(self) -> None:
        plt.figure(figsize=(8, 5))
        plt.plot(
            self.summary["Profiles"],
            self.summary["Median_Processing_Time_Seconds"],
            marker="o",
        )
        plt.xlabel("Number of Learner Profiles")
        plt.ylabel("Median Processing Time (seconds)")
        plt.title("Scalability: Processing Time versus Dataset Size")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(
            self.figures_directory / "scalability_processing_time.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

    def generate_time_per_profile_figure(self) -> None:
        plt.figure(figsize=(8, 5))
        plt.plot(
            self.summary["Profiles"],
            self.summary["Median_Time_Per_Profile_Milliseconds"],
            marker="o",
        )
        plt.xlabel("Number of Learner Profiles")
        plt.ylabel("Median Time per Profile (milliseconds)")
        plt.title("Average Inference Time per Learner Profile")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(
            self.figures_directory / "scalability_time_per_profile.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

    def generate_throughput_figure(self) -> None:
        plt.figure(figsize=(8, 5))
        plt.bar(
            self.summary["Dataset"],
            self.summary["Median_Throughput_Profiles_Per_Second"],
        )
        plt.xlabel("Dataset")
        plt.ylabel("Profiles Processed per Second")
        plt.title("Fuzzy Recommender Throughput")
        plt.xticks(rotation=20)
        plt.tight_layout()
        plt.savefig(
            self.figures_directory / "scalability_throughput.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

    def generate_runtime_fit_figure(self) -> None:
        x = self.summary["Profiles"].astype(float).tolist()
        y = self.summary[
            "Median_Processing_Time_Seconds"
        ].astype(float).tolist()

        slope, intercept, r_squared = self.linear_fit(x, y)

        x_line = list(range(int(min(x)), int(max(x)) + 1, 10))
        y_line = [slope * value + intercept for value in x_line]

        plt.figure(figsize=(8, 5))
        plt.scatter(x, y, label="Observed runtime")
        plt.plot(
            x_line,
            y_line,
            label=f"Linear fit (R²={r_squared:.4f})",
        )
        plt.xlabel("Number of Learner Profiles")
        plt.ylabel("Median Processing Time (seconds)")
        plt.title("Empirical Runtime Model")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(
            self.figures_directory / "scalability_runtime_fit.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

    def generate_figures(self) -> None:
        self.generate_processing_time_figure()
        self.generate_time_per_profile_figure()
        self.generate_throughput_figure()
        self.generate_runtime_fit_figure()

    # ------------------------------------------------------------------
    # Console report
    # ------------------------------------------------------------------

    def print_summary(self) -> None:
        print("\n" + "=" * 86)
        print("EXPERIMENT 4: SCALABILITY ANALYSIS")
        print("=" * 86)

        display_columns = [
            "Dataset",
            "Profiles",
            "Median_Processing_Time_Seconds",
            "Median_Time_Per_Profile_Milliseconds",
            "Median_Throughput_Profiles_Per_Second",
        ]

        print(self.summary[display_columns].to_string(index=False))

        model_values = dict(
            zip(self.model["Statistic"], self.model["Value"])
        )

        print("\nEmpirical runtime model")
        print(
            "  R²: "
            f"{model_values['Coefficient_of_Determination_R_Squared']}"
        )
        print(
            "  Interpretation: "
            f"{model_values['Empirical_Complexity_Interpretation']}"
        )
        print(
            "  Predicted runtime for 2,000 profiles: "
            f"{model_values['Predicted_Runtime_2000_Profiles_Seconds']} s"
        )
        print(
            "  Predicted runtime for 5,000 profiles: "
            f"{model_values['Predicted_Runtime_5000_Profiles_Seconds']} s"
        )

        print("\nGenerated outputs")
        print(f"  Tables:  {self.tables_directory}")
        print(f"  Figures: {self.figures_directory}")
        print("=" * 86)

    # ------------------------------------------------------------------
    # Run experiment
    # ------------------------------------------------------------------

    def run(self) -> None:
        for dataset_path in self.dataset_paths:
            self.benchmark_dataset(dataset_path)

        self.save_tables()
        self.generate_figures()
        self.print_summary()

        print("\nExperiment 4 completed successfully.")


def main() -> None:
    datasets = [
        PROJECT_ROOT / "data" / "dataset_100.csv",
        PROJECT_ROOT / "data" / "dataset_500.csv",
        PROJECT_ROOT / "data" / "dataset_1000.csv",
    ]

    evaluator = ScalabilityEvaluator(
        dataset_paths=datasets,
        repetitions=5,
        warmup_runs=1,
        tables_directory=PROJECT_ROOT / "tables",
        figures_directory=PROJECT_ROOT / "figures",
    )

    evaluator.run()


if __name__ == "__main__":
    main()