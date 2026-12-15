"""
Experiment 1: Rule Coverage Evaluation
======================================

Evaluates rule-base utilization across the simulated learner datasets and
produces profile-level results, thesis-ready summary tables, and figures.

Run from the project root:
    python evaluation/experiment1_rule_coverage.py
"""

from __future__ import annotations

import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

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
from fuzzy_engine.rule_registry import PATHWAY_RULES, TRACK_RULES, ALL_RULES, TOTAL_RULES


def _rule_ids(registry: Any) -> List[str]:
    """Convert a rule registry into a list of rule IDs."""
    if isinstance(registry, Mapping):
        return [str(rule_id) for rule_id in registry.keys()]

    identifiers: List[str] = []
    for item in registry:
        if isinstance(item, str):
            identifiers.append(item)
        elif isinstance(item, Mapping) and "id" in item:
            identifiers.append(str(item["id"]))
        else:
            identifiers.append(str(item))
    return identifiers


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return default if value is None else float(value)
    except (TypeError, ValueError):
        return default


def _safe_profile_id(value: Any) -> Any:
    try:
        numeric = float(value)
        return int(numeric) if numeric.is_integer() else numeric
    except (TypeError, ValueError):
        return value


class RuleCoverageEvaluator:
    """Evaluate pathway and track rule activation across datasets."""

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
        results_directory: Path | str = PROJECT_ROOT / "results",
        tables_directory: Path | str = PROJECT_ROOT / "tables",
        figures_directory: Path | str = PROJECT_ROOT / "figures",
    ) -> None:
        self.dataset_paths = [Path(path) for path in dataset_paths]
        self.results_directory = Path(results_directory)
        self.tables_directory = Path(tables_directory)
        self.figures_directory = Path(figures_directory)

        self.pathway_rule_ids = _rule_ids(PATHWAY_RULES)
        self.track_rule_ids = _rule_ids(TRACK_RULES)
        self.all_rule_ids = _rule_ids(ALL_RULES)
        if not self.all_rule_ids:
            self.all_rule_ids = self.pathway_rule_ids + self.track_rule_ids

        self.total_rules = int(TOTAL_RULES)
        if self.total_rules <= 0:
            self.total_rules = len(self.all_rule_ids)

        self.dataset_summaries: List[Dict[str, Any]] = []
        self.all_profile_results: List[Dict[str, Any]] = []
        self.coverage_by_dataset: Dict[str, List[float]] = {}
        self.rule_counter: Counter[str] = Counter(
            {rule_id: 0 for rule_id in self.all_rule_ids}
        )
        self.rule_counter_by_dataset: Dict[str, Counter[str]] = defaultdict(
            lambda: Counter({rule_id: 0 for rule_id in self.all_rule_ids})
        )
        self.total_profiles_processed = 0
        self._create_output_directories()

    def _create_output_directories(self) -> None:
        for directory in (
            self.results_directory,
            self.tables_directory,
            self.figures_directory,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def load_dataset(self, dataset_path: Path) -> pd.DataFrame:
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")

        dataframe = pd.read_csv(dataset_path)
        if dataframe.empty:
            raise ValueError(f"Dataset is empty: {dataset_path}")

        missing = [
            column for column in self.REQUIRED_COLUMNS
            if column not in dataframe.columns
        ]
        if missing:
            raise ValueError(
                f"Dataset '{dataset_path.name}' is missing required columns: {missing}"
            )
        return dataframe

    def evaluate_profile(self, profile: pd.Series, dataset_name: str) -> Dict[str, Any]:
        fuzzy_profile = fuzzify_profile(profile)

        activated_pathway_rules = evaluate_pathway_rules(fuzzy_profile)
        aggregated_pathways = aggregate_pathways(activated_pathway_rules)
        pathway_result = height_defuzzification(
            aggregated_pathways,
            activated_pathway_rules,
        )
        recommended_pathway = pathway_result.get("recommended_pathway")

        activated_track_rules: List[Dict[str, Any]] = []
        track_result: Dict[str, Any] = {
            "recommended_track": None,
            "confidence": 0.0,
            "winning_rule": None,
            "reason": None,
            "activated_rules": 0,
            "aggregated_outputs": {},
        }

        if recommended_pathway:
            activated_track_rules = evaluate_track_rules(
                fuzzy_profile,
                recommended_pathway,
            )
            aggregated_track_outputs = aggregate_tracks(
                activated_track_rules,
                recommended_pathway,
            )
            track_result = defuzzify_track(
                aggregated_track_outputs,
                activated_track_rules,
            )

        pathway_rule_ids = [
            str(rule["id"])
            for rule in activated_pathway_rules
            if isinstance(rule, Mapping) and "id" in rule
        ]
        track_rule_ids = [
            str(rule["id"])
            for rule in activated_track_rules
            if isinstance(rule, Mapping) and "id" in rule
        ]

        for rule_id in pathway_rule_ids + track_rule_ids:
            self.rule_counter[rule_id] += 1
            self.rule_counter_by_dataset[dataset_name][rule_id] += 1

        pathway_count = len(pathway_rule_ids)
        track_count = len(track_rule_ids)
        total_activated = pathway_count + track_count
        coverage = (
            (total_activated / self.total_rules) * 100
            if self.total_rules else 0.0
        )

        recommended_track = track_result.get("recommended_track")
        pathway_reason = pathway_result.get("reason")
        track_reason = track_result.get("reason")

        return {
            "Dataset": dataset_name,
            "Profile_ID": _safe_profile_id(profile["Profile_ID"]),
            "Recommended_Pathway": recommended_pathway,
            "Recommended_Track": recommended_track,
            "Pathway_Confidence": round(
                _safe_float(pathway_result.get("confidence")), 4
            ),
            "Track_Confidence": round(
                _safe_float(track_result.get("confidence")), 4
            ),
            "Winning_Pathway_Rule": pathway_result.get("winning_rule"),
            "Winning_Track_Rule": track_result.get("winning_rule"),
            "Pathway_Explanation": pathway_reason,
            "Track_Explanation": track_reason,
            "Activated_Pathway_Rules": ",".join(pathway_rule_ids),
            "Activated_Track_Rules": ",".join(track_rule_ids),
            "Pathway_Rules_Activated": pathway_count,
            "Track_Rules_Activated": track_count,
            "Total_Activated_Rules": total_activated,
            "Total_Rules": self.total_rules,
            "Rule_Coverage_Percentage": round(coverage, 2),
            "Successful_Recommendation": bool(
                recommended_pathway and recommended_track
            ),
            "Has_Explanation": bool(pathway_reason and track_reason),
        }

    def evaluate_dataset(self, dataset_path: Path) -> pd.DataFrame:
        dataset_name = dataset_path.name
        print(f"\nProcessing {dataset_path}")

        dataframe = self.load_dataset(dataset_path)
        profile_results: List[Dict[str, Any]] = []
        start_time = time.perf_counter()

        for _, profile in dataframe.iterrows():
            profile_results.append(
                self.evaluate_profile(profile, dataset_name)
            )

        processing_time = time.perf_counter() - start_time
        results_dataframe = pd.DataFrame(profile_results)

        self.total_profiles_processed += len(dataframe)
        self.all_profile_results.extend(profile_results)
        self.coverage_by_dataset[dataset_name] = (
            results_dataframe["Rule_Coverage_Percentage"].tolist()
        )

        self._add_dataset_summary(
            dataset_name,
            len(dataframe),
            processing_time,
            results_dataframe,
        )

        output_path = (
            self.results_directory
            / f"{dataset_path.stem}_rule_coverage.csv"
        )
        results_dataframe.to_csv(output_path, index=False)

        print(
            f"  Profiles: {len(dataframe)} | "
            f"Time: {processing_time:.6f} s | "
            f"Saved: {output_path}"
        )
        return results_dataframe

    def _add_dataset_summary(
        self,
        dataset_name: str,
        profile_count: int,
        processing_time: float,
        results_dataframe: pd.DataFrame,
    ) -> None:
        coverage = results_dataframe["Rule_Coverage_Percentage"]
        activated = results_dataframe["Total_Activated_Rules"]
        successful = int(
            results_dataframe["Successful_Recommendation"].sum()
        )
        explained = int(results_dataframe["Has_Explanation"].sum())

        self.dataset_summaries.append({
            "Dataset": dataset_name,
            "Profiles": profile_count,
            "Average_Rule_Coverage_Percentage": round(coverage.mean(), 2),
            "Minimum_Rule_Coverage_Percentage": round(coverage.min(), 2),
            "Maximum_Rule_Coverage_Percentage": round(coverage.max(), 2),
            "Rule_Coverage_Standard_Deviation": round(
                coverage.std(ddof=1) if profile_count > 1 else 0.0, 2
            ),
            "Average_Activated_Rules": round(activated.mean(), 2),
            "Minimum_Activated_Rules": int(activated.min()),
            "Maximum_Activated_Rules": int(activated.max()),
            "Successful_Recommendations": successful,
            "Failed_Recommendations": profile_count - successful,
            "Recommendation_Reliability_Percentage": round(
                (successful / profile_count) * 100, 2
            ),
            "Recommendations_With_Explanations": explained,
            "Explainability_Coverage_Percentage": round(
                (explained / profile_count) * 100, 2
            ),
            "Processing_Time_Seconds": round(processing_time, 6),
            "Average_Time_Per_Profile_Milliseconds": round(
                (processing_time / profile_count) * 1000, 6
            ),
        })

    def build_rule_frequency_table(self) -> pd.DataFrame:
        rows: List[Dict[str, Any]] = []
        for rule_id in self.all_rule_ids:
            rows.append({
                "Rule": rule_id,
                "Rule_Type": (
                    "Pathway" if rule_id in self.pathway_rule_ids else "Track"
                ),
                "Activations": int(self.rule_counter[rule_id]),
            })

        return pd.DataFrame(rows).sort_values(
            by=["Activations", "Rule"],
            ascending=[False, True],
        ).reset_index(drop=True)

    def build_rule_utilization_table(self) -> pd.DataFrame:
        table = self.build_rule_frequency_table().copy()
        denominator = self.total_profiles_processed
        table["Utilization_Percentage"] = table["Activations"].apply(
            lambda count: round((count / denominator) * 100, 2)
            if denominator else 0.0
        )
        table["Activated_At_Least_Once"] = table["Activations"] > 0
        return table

    def build_rule_activation_by_dataset_table(self) -> pd.DataFrame:
        rows: List[Dict[str, Any]] = []
        profile_counts = {
            summary["Dataset"]: int(summary["Profiles"])
            for summary in self.dataset_summaries
        }

        for dataset_name, counter in self.rule_counter_by_dataset.items():
            profiles = profile_counts.get(dataset_name, 0)
            for rule_id in self.all_rule_ids:
                activations = int(counter[rule_id])
                rows.append({
                    "Dataset": dataset_name,
                    "Rule": rule_id,
                    "Rule_Type": (
                        "Pathway" if rule_id in self.pathway_rule_ids else "Track"
                    ),
                    "Activations": activations,
                    "Utilization_Percentage": round(
                        (activations / profiles) * 100, 2
                    ) if profiles else 0.0,
                })
        return pd.DataFrame(rows)

    def build_rule_statistics_table(self) -> pd.DataFrame:
        frequency = self.build_rule_frequency_table()
        profile_df = pd.DataFrame(self.all_profile_results)
        most_activated = frequency.iloc[0]
        least_activated = frequency.sort_values(
            by=["Activations", "Rule"],
            ascending=[True, True],
        ).iloc[0]

        rules_used = int((frequency["Activations"] > 0).sum())
        rules_unused = int((frequency["Activations"] == 0).sum())

        statistics = [
            ("Total_Rules", self.total_rules),
            ("Pathway_Rules", len(self.pathway_rule_ids)),
            ("Track_Rules", len(self.track_rule_ids)),
            ("Total_Profiles_Processed", self.total_profiles_processed),
            ("Total_Rule_Activations", int(frequency["Activations"].sum())),
            ("Rules_Activated_At_Least_Once", rules_used),
            ("Rules_Never_Activated", rules_unused),
            (
                "Overall_Rule_Base_Utilization_Percentage",
                round((rules_used / self.total_rules) * 100, 2)
                if self.total_rules else 0.0,
            ),
            ("Most_Activated_Rule", most_activated["Rule"]),
            (
                "Most_Activated_Rule_Activations",
                int(most_activated["Activations"]),
            ),
            ("Least_Activated_Rule", least_activated["Rule"]),
            (
                "Least_Activated_Rule_Activations",
                int(least_activated["Activations"]),
            ),
            (
                "Average_Profile_Rule_Coverage_Percentage",
                round(profile_df["Rule_Coverage_Percentage"].mean(), 2),
            ),
            (
                "Minimum_Profile_Rule_Coverage_Percentage",
                round(profile_df["Rule_Coverage_Percentage"].min(), 2),
            ),
            (
                "Maximum_Profile_Rule_Coverage_Percentage",
                round(profile_df["Rule_Coverage_Percentage"].max(), 2),
            ),
            (
                "Profile_Rule_Coverage_Standard_Deviation",
                round(profile_df["Rule_Coverage_Percentage"].std(ddof=1), 2),
            ),
            (
                "Average_Activated_Rules_Per_Profile",
                round(profile_df["Total_Activated_Rules"].mean(), 2),
            ),
        ]
        return pd.DataFrame(statistics, columns=["Statistic", "Value"])

    def save_tables(self) -> None:
        pd.DataFrame(self.dataset_summaries).to_csv(
            self.tables_directory / "rule_coverage_summary.csv", index=False
        )
        self.build_rule_frequency_table().to_csv(
            self.tables_directory / "rule_activation_frequency.csv", index=False
        )
        self.build_rule_utilization_table().to_csv(
            self.tables_directory / "rule_utilization.csv", index=False
        )
        self.build_rule_statistics_table().to_csv(
            self.tables_directory / "rule_statistics.csv", index=False
        )
        self.build_rule_activation_by_dataset_table().to_csv(
            self.tables_directory / "rule_activation_by_dataset.csv", index=False
        )

    def generate_rule_activation_frequency_figure(self) -> None:
        frequency = self.build_rule_frequency_table().sort_values("Rule")
        plt.figure(figsize=(12, 6))
        plt.bar(frequency["Rule"], frequency["Activations"])
        plt.xlabel("Rule")
        plt.ylabel("Number of Activations")
        plt.title("Fuzzy Rule Activation Frequency")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(
            self.figures_directory / "rule_activation_frequency.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

    def generate_rule_utilization_figure(self) -> None:
        utilization = self.build_rule_utilization_table().sort_values("Rule")
        plt.figure(figsize=(12, 6))
        plt.bar(utilization["Rule"], utilization["Utilization_Percentage"])
        plt.xlabel("Rule")
        plt.ylabel("Utilization (%)")
        plt.title("Fuzzy Rule Utilization Across Learner Profiles")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(
            self.figures_directory / "rule_utilization.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

    def generate_coverage_distribution_figure(self) -> None:
        profile_df = pd.DataFrame(self.all_profile_results)
        plt.figure(figsize=(10, 6))
        for dataset_name, group in profile_df.groupby("Dataset"):
            plt.hist(
                group["Rule_Coverage_Percentage"],
                bins=12,
                alpha=0.5,
                label=dataset_name,
            )
        plt.xlabel("Rule Coverage per Profile (%)")
        plt.ylabel("Frequency")
        plt.title("Distribution of Rule Coverage")
        plt.legend()
        plt.tight_layout()
        plt.savefig(
            self.figures_directory / "rule_coverage_distribution.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

    def generate_coverage_boxplot_figure(self) -> None:
        labels = list(self.coverage_by_dataset.keys())
        values = [self.coverage_by_dataset[label] for label in labels]
        plt.figure(figsize=(9, 6))
        plt.boxplot(values,labels=labels)
        plt.xlabel("Dataset")
        plt.ylabel("Rule Coverage per Profile (%)")
        plt.title("Rule Coverage by Dataset Size")
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(
            self.figures_directory / "rule_coverage_boxplot.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

    def generate_figures(self) -> None:
        self.generate_rule_activation_frequency_figure()
        self.generate_rule_utilization_figure()
        self.generate_coverage_distribution_figure()
        self.generate_coverage_boxplot_figure()

    def print_summary(self) -> None:
        summary = pd.DataFrame(self.dataset_summaries)
        frequency = self.build_rule_frequency_table()
        most_activated = frequency.iloc[0]
        least_activated = frequency.sort_values(
            by=["Activations", "Rule"],
            ascending=[True, True],
        ).iloc[0]

        print("\n" + "=" * 78)
        print("EXPERIMENT 1: RULE COVERAGE SUMMARY")
        print("=" * 78)
        print(summary[[
            "Dataset",
            "Profiles",
            "Average_Rule_Coverage_Percentage",
            "Minimum_Rule_Coverage_Percentage",
            "Maximum_Rule_Coverage_Percentage",
            "Processing_Time_Seconds",
        ]].to_string(index=False))

        used = int((frequency["Activations"] > 0).sum())
        print("\nRule-base observations")
        print(f"  Total rules: {self.total_rules}")
        print(f"  Total profiles processed: {self.total_profiles_processed}")
        print(
            f"  Most activated rule: {most_activated['Rule']} "
            f"({int(most_activated['Activations'])} activations)"
        )
        print(
            f"  Least activated rule: {least_activated['Rule']} "
            f"({int(least_activated['Activations'])} activations)"
        )
        print(
            f"  Rules activated at least once: {used}/{self.total_rules} "
            f"({(used / self.total_rules) * 100:.2f}%)"
        )
        print("\nGenerated outputs")
        print(f"  Results: {self.results_directory}")
        print(f"  Tables:  {self.tables_directory}")
        print(f"  Figures: {self.figures_directory}")
        print("=" * 78)

    def run(self) -> None:
        if not self.dataset_paths:
            raise ValueError("No dataset paths were supplied.")

        for dataset_path in self.dataset_paths:
            self.evaluate_dataset(dataset_path)

        if not self.all_profile_results:
            raise RuntimeError("No learner profiles were evaluated.")

        self.save_tables()
        self.generate_figures()
        self.print_summary()


def main() -> None:
    dataset_paths = [
        PROJECT_ROOT / "data" / "dataset_100.csv",
        PROJECT_ROOT / "data" / "dataset_500.csv",
        PROJECT_ROOT / "data" / "dataset_1000.csv",
    ]

    evaluator = RuleCoverageEvaluator(
        dataset_paths=dataset_paths,
        results_directory=PROJECT_ROOT / "results",
        tables_directory=PROJECT_ROOT / "tables",
        figures_directory=PROJECT_ROOT / "figures",
    )
    evaluator.run()
    print("\nExperiment 1 completed successfully.")


if __name__ == "__main__":
    main()