"""
Experiment 6: Confidence and Sensitivity Analysis
=================================================

This experiment evaluates:

1. Pathway confidence
2. Track confidence
3. Overall recommendation confidence
4. Confidence distribution
5. Recommendation stability under ±5% input perturbation
6. Confidence variation caused by small input changes

Datasets
--------
data/dataset_100.csv
data/dataset_500.csv
data/dataset_1000.csv

Generated tables
----------------
tables/confidence_summary.csv
tables/confidence_distribution.csv
tables/sensitivity_analysis.csv
tables/recommendation_stability.csv
tables/confidence_statistics.csv

Generated figures
-----------------
figures/confidence_histogram.png
figures/confidence_boxplot.png
figures/pathway_confidence_by_dataset.png
figures/track_confidence_by_dataset.png
figures/recommendation_stability.png

Run from the project root:

    python evaluation/experiment6_confidence_sensitivity.py
"""

from __future__ import annotations

import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib.pyplot as plt
import pandas as pd


SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from fuzzy_engine.membership_functions import fuzzify_profile
from fuzzy_engine.pathway_rules import evaluate_pathway_rules
from fuzzy_engine.aggregation import aggregate_pathways
from fuzzy_engine.defuzzification import height_defuzzification
from fuzzy_engine.track_rules import evaluate_track_rules
from fuzzy_engine.track_inference import aggregate_tracks, defuzzify_track


class ConfidenceSensitivityEvaluator:
    """Evaluate fuzzy recommendation confidence and robustness."""

    INPUT_COLUMNS: Sequence[str] = (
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

    REQUIRED_COLUMNS: Sequence[str] = (
        "Profile_ID",
        *INPUT_COLUMNS,
    )

    def __init__(
        self,
        dataset_paths: Sequence[Path | str],
        perturbation_percentage: float = 5.0,
        tables_directory: Path | str = PROJECT_ROOT / "tables",
        figures_directory: Path | str = PROJECT_ROOT / "figures",
    ) -> None:
        if perturbation_percentage <= 0:
            raise ValueError("Perturbation percentage must be positive.")

        self.dataset_paths = [Path(path) for path in dataset_paths]
        self.perturbation_percentage = perturbation_percentage
        self.tables_directory = Path(tables_directory)
        self.figures_directory = Path(figures_directory)

        self.tables_directory.mkdir(parents=True, exist_ok=True)
        self.figures_directory.mkdir(parents=True, exist_ok=True)

        self.original_rows: List[Dict[str, Any]] = []
        self.sensitivity_rows: List[Dict[str, Any]] = []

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
                f"Dataset '{path.name}' is missing columns: {missing}"
            )

        return dataframe

    # ------------------------------------------------------------------
    # Utility methods
    # ------------------------------------------------------------------

    @staticmethod
    def _normalise_confidence(value: Any) -> float:
        """
        Convert a confidence value to a percentage in the range 0–100.

        Values in the range 0–1 are interpreted as proportions.
        Values above 1 are interpreted as percentages.
        Missing or invalid values become 0.
        """
        try:
            confidence = float(value)
        except (TypeError, ValueError):
            return 0.0

        if math.isnan(confidence) or math.isinf(confidence):
            return 0.0

        if 0 <= confidence <= 1:
            confidence *= 100

        return max(0.0, min(100.0, confidence))

    @staticmethod
    def _extract_first(
        mapping: Dict[str, Any],
        keys: Sequence[str],
        default: Any = None,
    ) -> Any:
        for key in keys:
            if key in mapping and mapping[key] is not None:
                return mapping[key]
        return default

    @staticmethod
    def confidence_category(value: float) -> str:
        if value < 40:
            return "Low"
        if value < 70:
            return "Medium"
        return "High"

    @staticmethod
    def _input_bounds(series: pd.Series) -> tuple[float, float]:
        """
        Infer the valid range.

        Most project datasets use either:
        - 0–1 normalized values, or
        - 0–100 percentage values.
        """
        maximum = pd.to_numeric(series, errors="coerce").max()

        if pd.isna(maximum):
            return 0.0, 100.0

        if maximum <= 1.5:
            return 0.0, 1.0

        return 0.0, 100.0

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def infer_profile(self, profile: pd.Series) -> Dict[str, Any]:
        fuzzy_profile = fuzzify_profile(profile)

        pathway_rules = evaluate_pathway_rules(fuzzy_profile)
        pathway_outputs = aggregate_pathways(pathway_rules)
        pathway_result = height_defuzzification(
            pathway_outputs,
            pathway_rules,
        )

        pathway = self._extract_first(
            pathway_result,
            (
                "recommended_pathway",
                "pathway",
                "recommendation",
            ),
        )

        pathway_confidence = self._normalise_confidence(
            self._extract_first(
                pathway_result,
                (
                    "confidence",
                    "pathway_confidence",
                    "score",
                    "crisp_score",
                    "defuzzified_value",
                ),
                0.0,
            )
        )

        track = None
        track_confidence = 0.0

        if pathway:
            track_rules = evaluate_track_rules(
                fuzzy_profile,
                pathway,
            )

            track_outputs = aggregate_tracks(
                track_rules,
                pathway,
            )

            track_result = defuzzify_track(
                track_outputs,
                track_rules,
            )

            track = self._extract_first(
                track_result,
                (
                    "recommended_track",
                    "track",
                    "recommendation",
                ),
            )

            track_confidence = self._normalise_confidence(
                self._extract_first(
                    track_result,
                    (
                        "confidence",
                        "track_confidence",
                        "score",
                        "crisp_score",
                        "defuzzified_value",
                    ),
                    0.0,
                )
            )

        if pathway and track:
            overall_confidence = (
                pathway_confidence + track_confidence
            ) / 2
        elif pathway:
            overall_confidence = pathway_confidence
        else:
            overall_confidence = 0.0

        return {
            "Recommended_Pathway": pathway,
            "Recommended_Track": track,
            "Pathway_Confidence": round(pathway_confidence, 6),
            "Track_Confidence": round(track_confidence, 6),
            "Overall_Confidence": round(overall_confidence, 6),
        }

    # ------------------------------------------------------------------
    # Perturbation
    # ------------------------------------------------------------------

    def perturb_profile(
        self,
        profile: pd.Series,
        direction: str,
        bounds: Dict[str, tuple[float, float]],
    ) -> pd.Series:
        perturbed = profile.copy()
        factor = self.perturbation_percentage / 100.0

        if direction == "increase":
            multiplier = 1 + factor
        elif direction == "decrease":
            multiplier = 1 - factor
        else:
            raise ValueError(
                "Direction must be 'increase' or 'decrease'."
            )

        for column in self.INPUT_COLUMNS:
            lower, upper = bounds[column]

            try:
                value = float(profile[column])
            except (TypeError, ValueError):
                continue

            adjusted = value * multiplier
            perturbed[column] = min(
                upper,
                max(lower, adjusted),
            )

        return perturbed

    # ------------------------------------------------------------------
    # Dataset evaluation
    # ------------------------------------------------------------------

    def evaluate_dataset(self, dataset_path: Path) -> None:
        dataframe = self.load_dataset(dataset_path)
        dataset_name = dataset_path.name

        bounds = {
            column: self._input_bounds(dataframe[column])
            for column in self.INPUT_COLUMNS
        }

        print(
            f"\nEvaluating {dataset_name} "
            f"({len(dataframe)} profiles)"
        )

        for _, profile in dataframe.iterrows():
            original = self.infer_profile(profile)

            self.original_rows.append(
                {
                    "Dataset": dataset_name,
                    "Profile_ID": profile["Profile_ID"],
                    **original,
                    "Pathway_Confidence_Category":
                        self.confidence_category(
                            original["Pathway_Confidence"]
                        ),
                    "Track_Confidence_Category":
                        self.confidence_category(
                            original["Track_Confidence"]
                        ),
                    "Overall_Confidence_Category":
                        self.confidence_category(
                            original["Overall_Confidence"]
                        ),
                }
            )

            for direction in ("increase", "decrease"):
                perturbed_profile = self.perturb_profile(
                    profile,
                    direction,
                    bounds,
                )

                perturbed_result = self.infer_profile(
                    perturbed_profile
                )

                pathway_stable = (
                    original["Recommended_Pathway"]
                    == perturbed_result["Recommended_Pathway"]
                )

                track_stable = (
                    original["Recommended_Track"]
                    == perturbed_result["Recommended_Track"]
                )

                complete_stable = (
                    pathway_stable and track_stable
                )

                self.sensitivity_rows.append(
                    {
                        "Dataset": dataset_name,
                        "Profile_ID": profile["Profile_ID"],
                        "Perturbation_Direction": direction,
                        "Perturbation_Percentage":
                            self.perturbation_percentage,
                        "Original_Pathway":
                            original["Recommended_Pathway"],
                        "Perturbed_Pathway":
                            perturbed_result[
                                "Recommended_Pathway"
                            ],
                        "Pathway_Stable": pathway_stable,
                        "Original_Track":
                            original["Recommended_Track"],
                        "Perturbed_Track":
                            perturbed_result[
                                "Recommended_Track"
                            ],
                        "Track_Stable": track_stable,
                        "Complete_Recommendation_Stable":
                            complete_stable,
                        "Original_Pathway_Confidence":
                            original["Pathway_Confidence"],
                        "Perturbed_Pathway_Confidence":
                            perturbed_result[
                                "Pathway_Confidence"
                            ],
                        "Pathway_Confidence_Change":
                            round(
                                perturbed_result[
                                    "Pathway_Confidence"
                                ]
                                - original[
                                    "Pathway_Confidence"
                                ],
                                6,
                            ),
                        "Original_Track_Confidence":
                            original["Track_Confidence"],
                        "Perturbed_Track_Confidence":
                            perturbed_result[
                                "Track_Confidence"
                            ],
                        "Track_Confidence_Change":
                            round(
                                perturbed_result[
                                    "Track_Confidence"
                                ]
                                - original[
                                    "Track_Confidence"
                                ],
                                6,
                            ),
                        "Original_Overall_Confidence":
                            original["Overall_Confidence"],
                        "Perturbed_Overall_Confidence":
                            perturbed_result[
                                "Overall_Confidence"
                            ],
                        "Overall_Confidence_Change":
                            round(
                                perturbed_result[
                                    "Overall_Confidence"
                                ]
                                - original[
                                    "Overall_Confidence"
                                ],
                                6,
                            ),
                    }
                )

    # ------------------------------------------------------------------
    # Table generation
    # ------------------------------------------------------------------

    def build_confidence_summary(
        self,
        confidence_df: pd.DataFrame,
    ) -> pd.DataFrame:
        rows: List[Dict[str, Any]] = []

        for dataset, group in confidence_df.groupby(
            "Dataset",
            sort=False,
        ):
            rows.append(
                {
                    "Dataset": dataset,
                    "Profiles": len(group),
                    "Mean_Pathway_Confidence": round(
                        group["Pathway_Confidence"].mean(),
                        4,
                    ),
                    "Median_Pathway_Confidence": round(
                        group["Pathway_Confidence"].median(),
                        4,
                    ),
                    "Mean_Track_Confidence": round(
                        group["Track_Confidence"].mean(),
                        4,
                    ),
                    "Median_Track_Confidence": round(
                        group["Track_Confidence"].median(),
                        4,
                    ),
                    "Mean_Overall_Confidence": round(
                        group["Overall_Confidence"].mean(),
                        4,
                    ),
                    "Median_Overall_Confidence": round(
                        group["Overall_Confidence"].median(),
                        4,
                    ),
                    "Minimum_Overall_Confidence": round(
                        group["Overall_Confidence"].min(),
                        4,
                    ),
                    "Maximum_Overall_Confidence": round(
                        group["Overall_Confidence"].max(),
                        4,
                    ),
                    "Overall_Confidence_Standard_Deviation":
                        round(
                            group[
                                "Overall_Confidence"
                            ].std(ddof=1),
                            4,
                        ),
                }
            )

        return pd.DataFrame(rows)

    def build_confidence_distribution(
        self,
        confidence_df: pd.DataFrame,
    ) -> pd.DataFrame:
        distribution = (
            confidence_df.groupby(
                [
                    "Dataset",
                    "Overall_Confidence_Category",
                ],
                sort=False,
            )
            .size()
            .reset_index(name="Profiles")
        )

        totals = (
            confidence_df.groupby("Dataset")
            .size()
            .to_dict()
        )

        distribution["Percentage"] = distribution.apply(
            lambda row: round(
                (
                    row["Profiles"]
                    / totals[row["Dataset"]]
                ) * 100,
                2,
            ),
            axis=1,
        )

        category_order = {
            "Low": 1,
            "Medium": 2,
            "High": 3,
        }

        distribution["_order"] = distribution[
            "Overall_Confidence_Category"
        ].map(category_order)

        distribution = distribution.sort_values(
            ["Dataset", "_order"]
        ).drop(columns="_order")

        return distribution

    def build_stability_summary(
        self,
        sensitivity_df: pd.DataFrame,
    ) -> pd.DataFrame:
        rows: List[Dict[str, Any]] = []

        for (
            dataset,
            direction,
        ), group in sensitivity_df.groupby(
            [
                "Dataset",
                "Perturbation_Direction",
            ],
            sort=False,
        ):
            rows.append(
                {
                    "Dataset": dataset,
                    "Perturbation_Direction": direction,
                    "Perturbation_Percentage":
                        self.perturbation_percentage,
                    "Profiles_Evaluated": len(group),
                    "Stable_Pathway_Recommendations": int(
                        group["Pathway_Stable"].sum()
                    ),
                    "Pathway_Stability_Percentage": round(
                        group["Pathway_Stable"].mean() * 100,
                        2,
                    ),
                    "Stable_Track_Recommendations": int(
                        group["Track_Stable"].sum()
                    ),
                    "Track_Stability_Percentage": round(
                        group["Track_Stable"].mean() * 100,
                        2,
                    ),
                    "Stable_Complete_Recommendations": int(
                        group[
                            "Complete_Recommendation_Stable"
                        ].sum()
                    ),
                    "Complete_Recommendation_Stability_Percentage":
                        round(
                            group[
                                "Complete_Recommendation_Stable"
                            ].mean()
                            * 100,
                            2,
                        ),
                    "Mean_Absolute_Overall_Confidence_Change":
                        round(
                            group[
                                "Overall_Confidence_Change"
                            ].abs().mean(),
                            4,
                        ),
                }
            )

        return pd.DataFrame(rows)

    def build_confidence_statistics(
        self,
        confidence_df: pd.DataFrame,
        sensitivity_df: pd.DataFrame,
    ) -> pd.DataFrame:
        rows = [
            (
                "Total_Original_Profiles",
                len(confidence_df),
            ),
            (
                "Total_Perturbed_Profiles",
                len(sensitivity_df),
            ),
            (
                "Overall_Mean_Pathway_Confidence",
                round(
                    confidence_df[
                        "Pathway_Confidence"
                    ].mean(),
                    4,
                ),
            ),
            (
                "Overall_Mean_Track_Confidence",
                round(
                    confidence_df[
                        "Track_Confidence"
                    ].mean(),
                    4,
                ),
            ),
            (
                "Overall_Mean_Recommendation_Confidence",
                round(
                    confidence_df[
                        "Overall_Confidence"
                    ].mean(),
                    4,
                ),
            ),
            (
                "Overall_Pathway_Stability_Percentage",
                round(
                    sensitivity_df[
                        "Pathway_Stable"
                    ].mean() * 100,
                    2,
                ),
            ),
            (
                "Overall_Track_Stability_Percentage",
                round(
                    sensitivity_df[
                        "Track_Stable"
                    ].mean() * 100,
                    2,
                ),
            ),
            (
                "Overall_Complete_Recommendation_Stability_Percentage",
                round(
                    sensitivity_df[
                        "Complete_Recommendation_Stable"
                    ].mean() * 100,
                    2,
                ),
            ),
            (
                "Mean_Absolute_Overall_Confidence_Change",
                round(
                    sensitivity_df[
                        "Overall_Confidence_Change"
                    ].abs().mean(),
                    4,
                ),
            ),
            (
                "Perturbation_Percentage",
                self.perturbation_percentage,
            ),
        ]

        return pd.DataFrame(
            rows,
            columns=["Statistic", "Value"],
        )

    def save_tables(self) -> None:
        confidence_df = pd.DataFrame(self.original_rows)
        sensitivity_df = pd.DataFrame(
            self.sensitivity_rows
        )

        confidence_summary = self.build_confidence_summary(
            confidence_df
        )

        confidence_distribution = (
            self.build_confidence_distribution(
                confidence_df
            )
        )

        stability_summary = self.build_stability_summary(
            sensitivity_df
        )

        confidence_statistics = (
            self.build_confidence_statistics(
                confidence_df,
                sensitivity_df,
            )
        )

        confidence_summary.to_csv(
            self.tables_directory
            / "confidence_summary.csv",
            index=False,
        )

        confidence_distribution.to_csv(
            self.tables_directory
            / "confidence_distribution.csv",
            index=False,
        )

        sensitivity_df.to_csv(
            self.tables_directory
            / "sensitivity_analysis.csv",
            index=False,
        )

        stability_summary.to_csv(
            self.tables_directory
            / "recommendation_stability.csv",
            index=False,
        )

        confidence_statistics.to_csv(
            self.tables_directory
            / "confidence_statistics.csv",
            index=False,
        )

        self.confidence_df = confidence_df
        self.sensitivity_df = sensitivity_df
        self.confidence_summary = confidence_summary
        self.confidence_distribution = (
            confidence_distribution
        )
        self.stability_summary = stability_summary
        self.confidence_statistics = (
            confidence_statistics
        )

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------

    def generate_confidence_histogram(self) -> None:
        plt.figure(figsize=(9, 5))

        plt.hist(
            self.confidence_df["Overall_Confidence"],
            bins=10,
            edgecolor="black",
        )

        plt.xlabel("Overall Recommendation Confidence (%)")
        plt.ylabel("Number of Profiles")
        plt.title("Distribution of Recommendation Confidence")
        plt.tight_layout()

        plt.savefig(
            self.figures_directory
            / "confidence_histogram.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

    def generate_confidence_boxplot(self) -> None:
        grouped = [
            group["Overall_Confidence"].tolist()
            for _, group in self.confidence_df.groupby(
                "Dataset",
                sort=False,
            )
        ]

        labels = [
            dataset
            for dataset, _ in self.confidence_df.groupby(
                "Dataset",
                sort=False,
            )
        ]

        plt.figure(figsize=(9, 5))
        plt.boxplot(grouped, labels=labels)
        plt.xlabel("Dataset")
        plt.ylabel("Overall Confidence (%)")
        plt.title("Recommendation Confidence by Dataset")
        plt.xticks(rotation=20)
        plt.tight_layout()

        plt.savefig(
            self.figures_directory
            / "confidence_boxplot.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

    def generate_pathway_confidence_figure(self) -> None:
        plt.figure(figsize=(9, 5))

        plt.bar(
            self.confidence_summary["Dataset"],
            self.confidence_summary[
                "Mean_Pathway_Confidence"
            ],
        )

        plt.ylim(0, 100)
        plt.xlabel("Dataset")
        plt.ylabel("Mean Pathway Confidence (%)")
        plt.title("Pathway Confidence by Dataset")
        plt.xticks(rotation=20)
        plt.tight_layout()

        plt.savefig(
            self.figures_directory
            / "pathway_confidence_by_dataset.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

    def generate_track_confidence_figure(self) -> None:
        plt.figure(figsize=(9, 5))

        plt.bar(
            self.confidence_summary["Dataset"],
            self.confidence_summary[
                "Mean_Track_Confidence"
            ],
        )

        plt.ylim(0, 100)
        plt.xlabel("Dataset")
        plt.ylabel("Mean Track Confidence (%)")
        plt.title("Track Confidence by Dataset")
        plt.xticks(rotation=20)
        plt.tight_layout()

        plt.savefig(
            self.figures_directory
            / "track_confidence_by_dataset.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

    def generate_stability_figure(self) -> None:
        labels = (
            self.stability_summary["Dataset"]
            + " "
            + self.stability_summary[
                "Perturbation_Direction"
            ]
        )

        positions = list(range(len(labels)))
        width = 0.25

        plt.figure(figsize=(12, 6))

        plt.bar(
            [position - width for position in positions],
            self.stability_summary[
                "Pathway_Stability_Percentage"
            ],
            width=width,
            label="Pathway stability",
        )

        plt.bar(
            positions,
            self.stability_summary[
                "Track_Stability_Percentage"
            ],
            width=width,
            label="Track stability",
        )

        plt.bar(
            [position + width for position in positions],
            self.stability_summary[
                "Complete_Recommendation_Stability_Percentage"
            ],
            width=width,
            label="Complete recommendation stability",
        )

        plt.xticks(
            positions,
            labels,
            rotation=35,
            ha="right",
        )

        plt.ylim(0, 105)
        plt.xlabel("Dataset and Perturbation Direction")
        plt.ylabel("Stability (%)")
        plt.title(
            f"Recommendation Stability under "
            f"±{self.perturbation_percentage:.0f}% Input Perturbation"
        )
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            self.figures_directory
            / "recommendation_stability.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

    def generate_figures(self) -> None:
        self.generate_confidence_histogram()
        self.generate_confidence_boxplot()
        self.generate_pathway_confidence_figure()
        self.generate_track_confidence_figure()
        self.generate_stability_figure()

    # ------------------------------------------------------------------
    # Console output
    # ------------------------------------------------------------------

    def print_summary(self) -> None:
        print("\n" + "=" * 92)
        print("EXPERIMENT 6: CONFIDENCE AND SENSITIVITY ANALYSIS")
        print("=" * 92)

        display_columns = [
            "Dataset",
            "Profiles",
            "Mean_Pathway_Confidence",
            "Mean_Track_Confidence",
            "Mean_Overall_Confidence",
        ]

        print(
            self.confidence_summary[
                display_columns
            ].to_string(index=False)
        )

        print("\nRecommendation stability")

        stability_columns = [
            "Dataset",
            "Perturbation_Direction",
            "Pathway_Stability_Percentage",
            "Track_Stability_Percentage",
            "Complete_Recommendation_Stability_Percentage",
        ]

        print(
            self.stability_summary[
                stability_columns
            ].to_string(index=False)
        )

        overall = dict(
            zip(
                self.confidence_statistics["Statistic"],
                self.confidence_statistics["Value"],
            )
        )

        print("\nOverall results")
        print(
            "  Mean recommendation confidence: "
            f"{overall['Overall_Mean_Recommendation_Confidence']:.2f}%"
        )
        print(
            "  Pathway stability: "
            f"{overall['Overall_Pathway_Stability_Percentage']:.2f}%"
        )
        print(
            "  Track stability: "
            f"{overall['Overall_Track_Stability_Percentage']:.2f}%"
        )
        print(
            "  Complete recommendation stability: "
            f"{overall['Overall_Complete_Recommendation_Stability_Percentage']:.2f}%"
        )

        print("\nGenerated outputs")
        print(f"  Tables:  {self.tables_directory}")
        print(f"  Figures: {self.figures_directory}")
        print("=" * 92)

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def run(self) -> None:
        for dataset_path in self.dataset_paths:
            self.evaluate_dataset(dataset_path)

        self.save_tables()
        self.generate_figures()
        self.print_summary()

        print("\nExperiment 6 completed successfully.")


def main() -> None:
    datasets = [
        PROJECT_ROOT / "data" / "dataset_100.csv",
        PROJECT_ROOT / "data" / "dataset_500.csv",
        PROJECT_ROOT / "data" / "dataset_1000.csv",
    ]

    evaluator = ConfidenceSensitivityEvaluator(
        dataset_paths=datasets,
        perturbation_percentage=5.0,
        tables_directory=PROJECT_ROOT / "tables",
        figures_directory=PROJECT_ROOT / "figures",
    )

    evaluator.run()


if __name__ == "__main__":
    main()