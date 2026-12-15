"""
Experiment 7 Version 2: Comparative Performance Evaluation
==========================================================

This version is aligned with the implemented fuzzy-engine modules:

Pathways
--------
- STEM
- Social Sciences
- Arts & Sports Science

Fuzzy engine outputs
--------------------
Tier 1:
    recommended_pathway
    confidence
    winning_rule
    reason
    activated_rules
    aggregated_outputs

Tier 2:
    recommended_track
    confidence
    winning_rule
    reason
    activated_rules
    aggregated_outputs

Models compared
---------------
1. APS-only baseline
2. RIASEC-only baseline
3. Crisp rule-based DSS
4. Hierarchical Mamdani Fuzzy DSS

Datasets
--------
data/dataset_100.csv
data/dataset_500.csv
data/dataset_1000.csv

Generated tables
----------------
tables/model_comparison_summary.csv
tables/model_performance_metrics.csv
tables/model_ranking.csv
tables/statistical_comparison.csv
tables/experiment7_overall_results.csv
tables/experiment7_profile_results.csv
tables/experiment7_stability_results.csv

Generated figures
-----------------
figures/model_accuracy_comparison.png
figures/model_processing_time.png
figures/model_memory_usage.png
figures/model_confidence.png
figures/overall_model_ranking.png

Run
---
python evaluation/experiment7_model_comparison_v2.py
"""

from __future__ import annotations

import gc
import math
import statistics
import sys
import time
import tracemalloc
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import pandas as pd


# =============================================================================
# PROJECT PATHS
# =============================================================================

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# =============================================================================
# FUZZY ENGINE IMPORTS
# =============================================================================

from fuzzy_engine.membership_functions import fuzzify_profile
from fuzzy_engine.pathway_rules import evaluate_pathway_rules
from fuzzy_engine.aggregation import aggregate_pathways
from fuzzy_engine.defuzzification import height_defuzzification
from fuzzy_engine.track_rules import evaluate_track_rules
from fuzzy_engine.track_inference import aggregate_tracks, defuzzify_track


# =============================================================================
# CONSTANTS
# =============================================================================

STEM = "STEM"
SOCIAL = "Social Sciences"
ARTS = "Arts & Sports Science"

PATHWAYS: Tuple[str, ...] = (
    STEM,
    SOCIAL,
    ARTS,
)

MODEL_APS = "APS-only Baseline"
MODEL_RIASEC = "RIASEC-only Baseline"
MODEL_CRISP = "Crisp Rule-Based DSS"
MODEL_FUZZY = "Hierarchical Mamdani Fuzzy DSS"

MODEL_NAMES: Tuple[str, ...] = (
    MODEL_APS,
    MODEL_RIASEC,
    MODEL_CRISP,
    MODEL_FUZZY,
)

INPUT_COLUMNS: Tuple[str, ...] = (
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

REQUIRED_COLUMNS: Tuple[str, ...] = (
    "Profile_ID",
    *INPUT_COLUMNS,
)

OPTIONAL_LABEL_COLUMNS: Tuple[str, ...] = (
    "Ground_Truth_Pathway",
    "Expected_Pathway",
    "True_Pathway",
    "Target_Pathway",
    "Pathway_Label",
    "Expected_Recommendation",
)

TOTAL_PATHWAY_RULES = 12
TOTAL_TRACK_RULES = 24
TOTAL_FUZZY_RULES = TOTAL_PATHWAY_RULES + TOTAL_TRACK_RULES


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class Recommendation:
    pathway: Optional[str]
    track: Optional[str]
    confidence: float
    explanation: Optional[str]
    activated_rules: int
    total_rules: int
    winning_rule: Optional[str]

    @property
    def generated(self) -> bool:
        return self.pathway is not None

    @property
    def complete(self) -> bool:
        return self.pathway is not None and self.track is not None

    @property
    def explainable(self) -> bool:
        return bool(self.explanation and self.explanation.strip())

    @property
    def rule_utilization_percentage(self) -> float:
        if self.total_rules <= 0:
            return 0.0
        return (self.activated_rules / self.total_rules) * 100.0


# =============================================================================
# EVALUATOR
# =============================================================================

class Experiment7Evaluator:
    """
    Evaluate four pathway recommendation models using identical datasets.
    """

    def __init__(
        self,
        dataset_paths: Sequence[Path | str],
        tables_directory: Path | str,
        figures_directory: Path | str,
        repetitions: int = 3,
        perturbation_percentage: float = 5.0,
    ) -> None:
        if repetitions < 1:
            raise ValueError("repetitions must be at least 1")

        if perturbation_percentage < 0:
            raise ValueError(
                "perturbation_percentage cannot be negative"
            )

        self.dataset_paths = [
            Path(path)
            for path in dataset_paths
        ]

        self.tables_directory = Path(tables_directory)
        self.figures_directory = Path(figures_directory)
        self.repetitions = repetitions
        self.perturbation_percentage = perturbation_percentage

        self.tables_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.figures_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.profile_rows: List[Dict[str, Any]] = []
        self.stability_rows: List[Dict[str, Any]] = []
        self.runtime_rows: List[Dict[str, Any]] = []

    # =========================================================================
    # GENERAL HELPERS
    # =========================================================================

    @staticmethod
    def safe_float(
        value: Any,
        default: float = 0.0,
    ) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return default

        if math.isnan(number) or math.isinf(number):
            return default

        return number

    @staticmethod
    def normalize_confidence(
        value: Any,
    ) -> float:
        """
        Convert confidence values to percentage scale.

        Fuzzy engine values are normally in [0, 1].
        Baseline values may already be in [0, 100].
        """
        number = Experiment7Evaluator.safe_float(
            value,
            0.0,
        )

        if 0.0 <= number <= 1.0:
            number *= 100.0

        return max(
            0.0,
            min(100.0, number),
        )

    @staticmethod
    def canonical_pathway(
        value: Any,
    ) -> Optional[str]:
        """
        Map pathway variants to the exact labels used by the fuzzy engine.
        """
        if value is None:
            return None

        text = str(value).strip()

        if not text:
            return None

        lowered = text.lower()

        if "stem" in lowered:
            return STEM

        if "social" in lowered:
            return SOCIAL

        if "art" in lowered or "sport" in lowered:
            return ARTS

        return text

    @staticmethod
    def dominant_key(
        mapping: Dict[str, float],
    ) -> str:
        if not mapping:
            raise ValueError(
                "Cannot determine dominant key from empty mapping."
            )

        return max(
            mapping,
            key=mapping.get,
        )

    @staticmethod
    def confidence_from_margin(
        values: Sequence[float],
    ) -> float:
        """
        Produce a normalized confidence value from score strength and margin.
        """
        cleaned = [
            max(0.0, float(value))
            for value in values
        ]

        if not cleaned:
            return 0.0

        ordered = sorted(
            cleaned,
            reverse=True,
        )

        top = ordered[0]
        second = (
            ordered[1]
            if len(ordered) > 1
            else 0.0
        )

        scale = 1.0 if top <= 1.5 else 100.0

        top_normalized = (
            top / scale
        ) * 100.0

        margin_normalized = (
            ((top - second) / scale) * 100.0
        )

        confidence = (
            0.65 * top_normalized
            + 0.35 * margin_normalized
        )

        return max(
            0.0,
            min(100.0, confidence),
        )

    @staticmethod
    def dataset_label(
        dataset_path: Path,
    ) -> str:
        return dataset_path.stem

    @staticmethod
    def input_bounds(
        series: pd.Series,
    ) -> Tuple[float, float]:
        numeric = pd.to_numeric(
            series,
            errors="coerce",
        )

        maximum = numeric.max()

        if pd.isna(maximum):
            return 0.0, 100.0

        if maximum <= 1.5:
            return 0.0, 1.0

        return 0.0, 100.0

    @staticmethod
    def percentage(
        boolean_series: pd.Series,
    ) -> float:
        if len(boolean_series) == 0:
            return 0.0

        return float(
            boolean_series.astype(bool).mean()
            * 100.0
        )

    # =========================================================================
    # DATASET LOADING
    # =========================================================================

    def load_dataset(
        self,
        dataset_path: Path,
    ) -> pd.DataFrame:
        if not dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {dataset_path}"
            )

        dataframe = pd.read_csv(dataset_path)

        if dataframe.empty:
            raise ValueError(
                f"Dataset is empty: {dataset_path}"
            )

        missing = [
            column
            for column in REQUIRED_COLUMNS
            if column not in dataframe.columns
        ]

        if missing:
            raise ValueError(
                f"{dataset_path.name} is missing columns: {missing}"
            )

        return dataframe

    def find_label_column(
        self,
        dataframe: pd.DataFrame,
    ) -> Optional[str]:
        for column in OPTIONAL_LABEL_COLUMNS:
            if column in dataframe.columns:
                return column

        return None

    # =========================================================================
    # PROFILE SCORES
    # =========================================================================

    def academic_scores(
        self,
        profile: pd.Series,
    ) -> Dict[str, float]:
        return {
            STEM: self.safe_float(
                profile["STEM_Performance"]
            ),
            SOCIAL: self.safe_float(
                profile["Social_Performance"]
            ),
            ARTS: self.safe_float(
                profile["Arts_Performance"]
            ),
        }

    def riasec_scores(
        self,
        profile: pd.Series,
    ) -> Dict[str, float]:
        return {
            "Realistic": self.safe_float(
                profile["Realistic"]
            ),
            "Investigative": self.safe_float(
                profile["Investigative"]
            ),
            "Artistic": self.safe_float(
                profile["Artistic"]
            ),
            "Social": self.safe_float(
                profile["Social"]
            ),
            "Enterprising": self.safe_float(
                profile["Enterprising"]
            ),
            "Conventional": self.safe_float(
                profile["Conventional"]
            ),
        }

    def pathway_interest_scores(
        self,
        profile: pd.Series,
    ) -> Dict[str, float]:
        riasec = self.riasec_scores(profile)

        return {
            STEM: statistics.mean(
                [
                    riasec["Realistic"],
                    riasec["Investigative"],
                ]
            ),
            SOCIAL: statistics.mean(
                [
                    riasec["Social"],
                    riasec["Enterprising"],
                    riasec["Conventional"],
                ]
            ),
            ARTS: statistics.mean(
                [
                    riasec["Artistic"],
                    riasec["Realistic"],
                    riasec["Social"],
                ]
            ),
        }

    # =========================================================================
    # MODEL 1: APS-ONLY
    # =========================================================================

    def run_aps_model(
        self,
        profile: pd.Series,
    ) -> Recommendation:
        scores = self.academic_scores(profile)
        pathway = self.dominant_key(scores)

        tracks = {
            STEM: "General STEM",
            SOCIAL: "General Social Sciences",
            ARTS: "General Arts and Sports Science",
        }

        confidence = self.confidence_from_margin(
            list(scores.values())
        )

        explanation = (
            f"{pathway} was selected because it had the highest "
            f"academic performance score ({scores[pathway]:.3f})."
        )

        return Recommendation(
            pathway=pathway,
            track=tracks[pathway],
            confidence=confidence,
            explanation=explanation,
            activated_rules=1,
            total_rules=3,
            winning_rule=f"APS-{pathway}",
        )

    # =========================================================================
    # MODEL 2: RIASEC-ONLY
    # =========================================================================

    def run_riasec_model(
        self,
        profile: pd.Series,
    ) -> Recommendation:
        scores = self.riasec_scores(profile)
        dominant = self.dominant_key(scores)

        pathway_map = {
            "Realistic": STEM,
            "Investigative": STEM,
            "Artistic": ARTS,
            "Social": SOCIAL,
            "Enterprising": SOCIAL,
            "Conventional": SOCIAL,
        }

        pathway = pathway_map[dominant]

        tracks = {
            STEM: "General STEM",
            SOCIAL: "General Social Sciences",
            ARTS: "General Arts and Sports Science",
        }

        confidence = self.confidence_from_margin(
            list(scores.values())
        )

        explanation = (
            f"{pathway} was selected because {dominant} was "
            f"the dominant RIASEC interest ({scores[dominant]:.3f})."
        )

        return Recommendation(
            pathway=pathway,
            track=tracks[pathway],
            confidence=confidence,
            explanation=explanation,
            activated_rules=1,
            total_rules=6,
            winning_rule=f"RIASEC-{dominant}",
        )

    # =========================================================================
    # MODEL 3: CRISP RULE-BASED DSS
    # =========================================================================

    def run_crisp_model(
        self,
        profile: pd.Series,
    ) -> Recommendation:
        academic = self.academic_scores(profile)
        interest = self.pathway_interest_scores(profile)

        combined = {
            pathway: (
                0.60 * academic[pathway]
                + 0.40 * interest[pathway]
            )
            for pathway in PATHWAYS
        }

        rules: List[Dict[str, Any]] = [
            {
                "id": "C1",
                "pathway": STEM,
                "condition": (
                    academic[STEM] >= 70
                    and interest[STEM] >= 60
                ),
                "reason": (
                    "High STEM performance and strong Realistic/"
                    "Investigative interests"
                ),
            },
            {
                "id": "C2",
                "pathway": STEM,
                "condition": (
                    academic[STEM] >= 60
                    and interest[STEM] >= 70
                ),
                "reason": (
                    "Moderate-to-high STEM performance and very "
                    "strong STEM-related interests"
                ),
            },
            {
                "id": "C3",
                "pathway": SOCIAL,
                "condition": (
                    academic[SOCIAL] >= 70
                    and interest[SOCIAL] >= 60
                ),
                "reason": (
                    "High Social Sciences performance and strong "
                    "Social/Enterprising/Conventional interests"
                ),
            },
            {
                "id": "C4",
                "pathway": SOCIAL,
                "condition": (
                    academic[SOCIAL] >= 60
                    and interest[SOCIAL] >= 70
                ),
                "reason": (
                    "Moderate-to-high Social Sciences performance "
                    "and very strong social-science interests"
                ),
            },
            {
                "id": "C5",
                "pathway": ARTS,
                "condition": (
                    academic[ARTS] >= 70
                    and interest[ARTS] >= 60
                ),
                "reason": (
                    "High Arts performance and strong Artistic/"
                    "Realistic/Social interests"
                ),
            },
            {
                "id": "C6",
                "pathway": ARTS,
                "condition": (
                    academic[ARTS] >= 60
                    and interest[ARTS] >= 70
                ),
                "reason": (
                    "Moderate-to-high Arts performance and very "
                    "strong arts-and-sports interests"
                ),
            },
            {
                "id": "C7",
                "pathway": STEM,
                "condition": (
                    combined[STEM]
                    == max(combined.values())
                ),
                "reason": (
                    "STEM had the highest weighted crisp score"
                ),
            },
            {
                "id": "C8",
                "pathway": SOCIAL,
                "condition": (
                    combined[SOCIAL]
                    == max(combined.values())
                ),
                "reason": (
                    "Social Sciences had the highest weighted "
                    "crisp score"
                ),
            },
            {
                "id": "C9",
                "pathway": ARTS,
                "condition": (
                    combined[ARTS]
                    == max(combined.values())
                ),
                "reason": (
                    "Arts & Sports Science had the highest "
                    "weighted crisp score"
                ),
            },
        ]

        activated = [
            rule
            for rule in rules
            if rule["condition"]
        ]

        votes = Counter(
            rule["pathway"]
            for rule in activated
        )

        if votes:
            pathway = votes.most_common(1)[0][0]
        else:
            pathway = self.dominant_key(combined)

        winning_rule = next(
            (
                rule
                for rule in activated
                if rule["pathway"] == pathway
            ),
            None,
        )

        tracks = {
            STEM: "General STEM",
            SOCIAL: "General Social Sciences",
            ARTS: "General Arts and Sports Science",
        }

        confidence = self.confidence_from_margin(
            list(combined.values())
        )

        reason = (
            winning_rule["reason"]
            if winning_rule
            else (
                f"{pathway} had the highest combined crisp score."
            )
        )

        explanation = (
            f"{pathway} was selected using hard thresholds. "
            f"{reason}. Combined score: "
            f"{combined[pathway]:.3f}."
        )

        return Recommendation(
            pathway=pathway,
            track=tracks[pathway],
            confidence=confidence,
            explanation=explanation,
            activated_rules=len(activated),
            total_rules=len(rules),
            winning_rule=(
                winning_rule["id"]
                if winning_rule
                else None
            ),
        )

    # =========================================================================
    # MODEL 4: HIERARCHICAL MAMDANI FUZZY DSS
    # =========================================================================

    def run_fuzzy_model(
        self,
        profile: pd.Series,
    ) -> Recommendation:
        fuzzy_profile = fuzzify_profile(profile)

        pathway_rules = evaluate_pathway_rules(
            fuzzy_profile
        )

        if not pathway_rules:
            return Recommendation(
                pathway=None,
                track=None,
                confidence=0.0,
                explanation="No pathway rule was activated.",
                activated_rules=0,
                total_rules=TOTAL_FUZZY_RULES,
                winning_rule=None,
            )

        aggregated_pathways = aggregate_pathways(
            pathway_rules
        )

        pathway_result = height_defuzzification(
            aggregated_pathways,
            pathway_rules,
        )

        pathway = self.canonical_pathway(
            pathway_result.get(
                "recommended_pathway"
            )
        )

        pathway_confidence = self.normalize_confidence(
            pathway_result.get(
                "confidence",
                0.0,
            )
        )

        pathway_reason = pathway_result.get(
            "reason"
        )

        pathway_winning_rule = pathway_result.get(
            "winning_rule"
        )

        track_rules: List[Dict[str, Any]] = []
        track_result: Dict[str, Any] = {
            "recommended_track": None,
            "confidence": 0.0,
            "winning_rule": None,
            "reason": (
                "No track recommendation was generated."
            ),
            "activated_rules": 0,
        }

        if pathway is not None:
            track_rules = evaluate_track_rules(
                fuzzy_profile,
                pathway,
            )

            aggregated_tracks = aggregate_tracks(
                track_rules,
                pathway,
            )

            track_result = defuzzify_track(
                aggregated_tracks,
                track_rules,
            )

        track = track_result.get(
            "recommended_track"
        )

        track_confidence = self.normalize_confidence(
            track_result.get(
                "confidence",
                0.0,
            )
        )

        track_reason = track_result.get(
            "reason"
        )

        track_winning_rule = track_result.get(
            "winning_rule"
        )

        if pathway and track:
            overall_confidence = statistics.mean(
                [
                    pathway_confidence,
                    track_confidence,
                ]
            )
        elif pathway:
            overall_confidence = pathway_confidence
        else:
            overall_confidence = 0.0

        explanation_parts = []

        if pathway_reason:
            explanation_parts.append(
                f"Pathway: {pathway_reason}."
            )

        if track_reason:
            explanation_parts.append(
                f"Track: {track_reason}."
            )

        explanation = (
            " ".join(explanation_parts)
            if explanation_parts
            else None
        )

        winning_rule_parts = [
            str(value)
            for value in (
                pathway_winning_rule,
                track_winning_rule,
            )
            if value not in (
                None,
                "",
                "None",
            )
        ]

        winning_rule = (
            "; ".join(winning_rule_parts)
            if winning_rule_parts
            else None
        )

        activated_rules = (
            len(pathway_rules)
            + len(track_rules)
        )

        return Recommendation(
            pathway=pathway,
            track=track,
            confidence=overall_confidence,
            explanation=explanation,
            activated_rules=activated_rules,
            total_rules=TOTAL_FUZZY_RULES,
            winning_rule=winning_rule,
        )

    # =========================================================================
    # MODEL DISPATCH
    # =========================================================================

    def get_model_function(
        self,
        model_name: str,
    ) -> Callable[[pd.Series], Recommendation]:
        functions = {
            MODEL_APS: self.run_aps_model,
            MODEL_RIASEC: self.run_riasec_model,
            MODEL_CRISP: self.run_crisp_model,
            MODEL_FUZZY: self.run_fuzzy_model,
        }

        if model_name not in functions:
            raise ValueError(
                f"Unknown model: {model_name}"
            )

        return functions[model_name]

    # =========================================================================
    # REFERENCE LABEL
    # =========================================================================

    def consensus_reference(
        self,
        recommendations: Sequence[Optional[str]],
    ) -> Optional[str]:
        valid = [
            self.canonical_pathway(value)
            for value in recommendations
            if value is not None
        ]

        valid = [
            value
            for value in valid
            if value is not None
        ]

        if not valid:
            return None

        counts = Counter(valid)
        highest_count = max(counts.values())

        tied = [
            pathway
            for pathway, count in counts.items()
            if count == highest_count
        ]

        if len(tied) == 1:
            return tied[0]

        # Deterministic tie-breaking:
        # fuzzy model, crisp model, APS, then RIASEC
        for pathway in recommendations[::-1]:
            canonical = self.canonical_pathway(pathway)

            if canonical in tied:
                return canonical

        return tied[0]

    # =========================================================================
    # PERTURBATION
    # =========================================================================

    def perturb_profile(
        self,
        profile: pd.Series,
        direction: str,
        bounds: Dict[str, Tuple[float, float]],
    ) -> pd.Series:
        if direction not in (
            "increase",
            "decrease",
        ):
            raise ValueError(
                f"Unsupported perturbation direction: {direction}"
            )

        changed = profile.copy()

        fraction = (
            self.perturbation_percentage
            / 100.0
        )

        multiplier = (
            1.0 + fraction
            if direction == "increase"
            else 1.0 - fraction
        )

        for column in INPUT_COLUMNS:
            lower, upper = bounds[column]
            original = self.safe_float(
                profile[column]
            )

            value = original * multiplier
            value = max(lower, min(upper, value))

            changed[column] = value

        return changed

    # =========================================================================
    # RUNTIME AND MEMORY
    # =========================================================================

    def measure_model_resources(
        self,
        model_name: str,
        dataframe: pd.DataFrame,
    ) -> Dict[str, float]:
        model_function = self.get_model_function(
            model_name
        )

        # Warm-up
        for _, profile in dataframe.head(
            min(10, len(dataframe))
        ).iterrows():
            model_function(profile)

        runtimes: List[float] = []
        peak_memory_values: List[float] = []

        for repetition in range(
            1,
            self.repetitions + 1,
        ):
            gc.collect()
            tracemalloc.start()

            start = time.perf_counter()

            for _, profile in dataframe.iterrows():
                model_function(profile)

            elapsed = (
                time.perf_counter()
                - start
            )

            _, peak_bytes = (
                tracemalloc.get_traced_memory()
            )

            tracemalloc.stop()

            peak_mb = (
                peak_bytes
                / (1024.0 ** 2)
            )

            runtimes.append(elapsed)
            peak_memory_values.append(peak_mb)

            self.runtime_rows.append(
                {
                    "Model": model_name,
                    "Repetition": repetition,
                    "Processing_Time_Seconds": elapsed,
                    "Peak_Memory_MB": peak_mb,
                }
            )

        median_runtime = statistics.median(
            runtimes
        )

        median_memory = statistics.median(
            peak_memory_values
        )

        return {
            "Processing_Time_Seconds": median_runtime,
            "Response_Time_Milliseconds_Per_Profile": (
                median_runtime
                / len(dataframe)
                * 1000.0
            ),
            "Peak_Memory_MB": median_memory,
        }

    # =========================================================================
    # DATASET EVALUATION
    # =========================================================================

    def evaluate_dataset(
        self,
        dataset_path: Path,
    ) -> None:
        dataframe = self.load_dataset(
            dataset_path
        )

        dataset_name = self.dataset_label(
            dataset_path
        )

        label_column = self.find_label_column(
            dataframe
        )

        bounds = {
            column: self.input_bounds(
                dataframe[column]
            )
            for column in INPUT_COLUMNS
        }

        print(
            f"\nEvaluating {dataset_path.name} "
            f"({len(dataframe)} profiles)"
        )

        if label_column:
            print(
                f"Reference labels: {label_column}"
            )
        else:
            print(
                "Reference labels: model consensus "
                "(no ground-truth column detected)"
            )

        all_outputs: Dict[
            Any,
            Dict[str, Recommendation]
        ] = defaultdict(dict)

        for _, profile in dataframe.iterrows():
            profile_id = profile["Profile_ID"]

            for model_name in MODEL_NAMES:
                model_function = (
                    self.get_model_function(
                        model_name
                    )
                )

                recommendation = model_function(
                    profile
                )

                all_outputs[
                    profile_id
                ][model_name] = recommendation

        for _, profile in dataframe.iterrows():
            profile_id = profile["Profile_ID"]

            profile_outputs = all_outputs[
                profile_id
            ]

            if label_column:
                reference = self.canonical_pathway(
                    profile[label_column]
                )

                reference_source = (
                    f"Dataset column: {label_column}"
                )
            else:
                ordered_recommendations = [
                    profile_outputs[
                        model_name
                    ].pathway
                    for model_name in MODEL_NAMES
                ]

                reference = self.consensus_reference(
                    ordered_recommendations
                )

                reference_source = (
                    "Four-model consensus"
                )

            for model_name in MODEL_NAMES:
                result = profile_outputs[
                    model_name
                ]

                predicted = self.canonical_pathway(
                    result.pathway
                )

                correct = (
                    predicted == reference
                    if predicted is not None
                    and reference is not None
                    else False
                )

                self.profile_rows.append(
                    {
                        "Dataset": dataset_name,
                        "Profile_ID": profile_id,
                        "Model": model_name,
                        "Recommended_Pathway": predicted,
                        "Recommended_Track": result.track,
                        "Reference_Pathway": reference,
                        "Reference_Source": reference_source,
                        "Correct_Recommendation": correct,
                        "Recommendation_Generated": result.generated,
                        "Complete_Recommendation": result.complete,
                        "Explainable": result.explainable,
                        "Confidence_Percentage": round(
                            result.confidence,
                            6,
                        ),
                        "Activated_Rules": result.activated_rules,
                        "Total_Rules": result.total_rules,
                        "Rule_Utilization_Percentage": round(
                            result.rule_utilization_percentage,
                            6,
                        ),
                        "Winning_Rule": result.winning_rule,
                        "Explanation": result.explanation,
                    }
                )

                for direction in (
                    "increase",
                    "decrease",
                ):
                    perturbed = self.perturb_profile(
                        profile,
                        direction,
                        bounds,
                    )

                    perturbed_result = (
                        self.get_model_function(
                            model_name
                        )(perturbed)
                    )

                    perturbed_pathway = (
                        self.canonical_pathway(
                            perturbed_result.pathway
                        )
                    )

                    pathway_stable = (
                        predicted
                        == perturbed_pathway
                    )

                    track_stable = (
                        result.track
                        == perturbed_result.track
                    )

                    self.stability_rows.append(
                        {
                            "Dataset": dataset_name,
                            "Profile_ID": profile_id,
                            "Model": model_name,
                            "Perturbation": direction,
                            "Original_Pathway": predicted,
                            "Perturbed_Pathway": perturbed_pathway,
                            "Original_Track": result.track,
                            "Perturbed_Track": perturbed_result.track,
                            "Pathway_Stable": pathway_stable,
                            "Track_Stable": track_stable,
                            "Complete_Recommendation_Stable": (
                                pathway_stable
                                and track_stable
                            ),
                            "Original_Confidence_Percentage": round(
                                result.confidence,
                                6,
                            ),
                            "Perturbed_Confidence_Percentage": round(
                                perturbed_result.confidence,
                                6,
                            ),
                            "Confidence_Change_Percentage_Points": round(
                                perturbed_result.confidence
                                - result.confidence,
                                6,
                            ),
                        }
                    )

        for model_name in MODEL_NAMES:
            resource_values = (
                self.measure_model_resources(
                    model_name,
                    dataframe,
                )
            )

            self.runtime_rows.append(
                {
                    "Dataset": dataset_name,
                    "Model": model_name,
                    "Repetition": "MEDIAN",
                    **resource_values,
                }
            )

    # =========================================================================
    # BUILD TABLES
    # =========================================================================

    def build_performance_metrics(
        self,
    ) -> pd.DataFrame:
        profiles = pd.DataFrame(
            self.profile_rows
        )

        stability = pd.DataFrame(
            self.stability_rows
        )

        runtime = pd.DataFrame(
            self.runtime_rows
        )

        runtime_medians = runtime[
            runtime["Repetition"] == "MEDIAN"
        ].copy()

        rows: List[Dict[str, Any]] = []

        grouped = profiles.groupby(
            ["Dataset", "Model"],
            sort=False,
        )

        for (
            dataset,
            model,
        ), group in grouped:
            stable_group = stability[
                (stability["Dataset"] == dataset)
                & (stability["Model"] == model)
            ]

            resource = runtime_medians[
                (runtime_medians["Dataset"] == dataset)
                & (runtime_medians["Model"] == model)
            ]

            if resource.empty:
                raise RuntimeError(
                    f"Missing resource measurements for "
                    f"{dataset} / {model}"
                )

            resource_row = resource.iloc[0]

            rows.append(
                {
                    "Dataset": dataset,
                    "Model": model,
                    "Profiles": len(group),
                    "Recommendation_Coverage_Percentage": round(
                        self.percentage(
                            group[
                                "Recommendation_Generated"
                            ]
                        ),
                        4,
                    ),
                    "Reliability_Percentage": round(
                        self.percentage(
                            group[
                                "Correct_Recommendation"
                            ]
                        ),
                        4,
                    ),
                    "Complete_Recommendation_Percentage": round(
                        self.percentage(
                            group[
                                "Complete_Recommendation"
                            ]
                        ),
                        4,
                    ),
                    "Explainability_Percentage": round(
                        self.percentage(
                            group["Explainable"]
                        ),
                        4,
                    ),
                    "Mean_Confidence_Percentage": round(
                        group[
                            "Confidence_Percentage"
                        ].mean(),
                        4,
                    ),
                    "Recommendation_Stability_Percentage": round(
                        self.percentage(
                            stable_group[
                                "Complete_Recommendation_Stable"
                            ]
                        ),
                        4,
                    ),
                    "Pathway_Stability_Percentage": round(
                        self.percentage(
                            stable_group[
                                "Pathway_Stable"
                            ]
                        ),
                        4,
                    ),
                    "Track_Stability_Percentage": round(
                        self.percentage(
                            stable_group[
                                "Track_Stable"
                            ]
                        ),
                        4,
                    ),
                    "Mean_Absolute_Confidence_Change": round(
                        stable_group[
                            "Confidence_Change_Percentage_Points"
                        ].abs().mean(),
                        4,
                    ),
                    "Rule_Utilization_Percentage": round(
                        group[
                            "Rule_Utilization_Percentage"
                        ].mean(),
                        4,
                    ),
                    "Processing_Time_Seconds": round(
                        self.safe_float(
                            resource_row[
                                "Processing_Time_Seconds"
                            ]
                        ),
                        8,
                    ),
                    "Response_Time_Milliseconds_Per_Profile": round(
                        self.safe_float(
                            resource_row[
                                "Response_Time_Milliseconds_Per_Profile"
                            ]
                        ),
                        8,
                    ),
                    "Peak_Memory_MB": round(
                        self.safe_float(
                            resource_row[
                                "Peak_Memory_MB"
                            ]
                        ),
                        8,
                    ),
                }
            )

        return pd.DataFrame(rows)

    def build_model_summary(
        self,
        performance: pd.DataFrame,
    ) -> pd.DataFrame:
        numeric_columns = [
            column
            for column in performance.columns
            if column not in (
                "Dataset",
                "Model",
            )
        ]

        return (
            performance.groupby(
                "Model",
                sort=False,
            )[numeric_columns]
            .mean()
            .reset_index()
            .round(6)
        )

    def normalize_metric(
        self,
        series: pd.Series,
        higher_is_better: bool,
    ) -> pd.Series:
        minimum = series.min()
        maximum = series.max()

        if maximum == minimum:
            return pd.Series(
                [100.0] * len(series),
                index=series.index,
            )

        if higher_is_better:
            return (
                (series - minimum)
                / (maximum - minimum)
                * 100.0
            )

        return (
            (maximum - series)
            / (maximum - minimum)
            * 100.0
        )

    def build_ranking(
        self,
        summary: pd.DataFrame,
    ) -> pd.DataFrame:
        scored = summary.copy()

        metric_weights = {
            "Recommendation_Coverage_Percentage": (
                0.10,
                True,
            ),
            "Reliability_Percentage": (
                0.20,
                True,
            ),
            "Complete_Recommendation_Percentage": (
                0.10,
                True,
            ),
            "Explainability_Percentage": (
                0.10,
                True,
            ),
            "Mean_Confidence_Percentage": (
                0.10,
                True,
            ),
            "Recommendation_Stability_Percentage": (
                0.15,
                True,
            ),
            "Rule_Utilization_Percentage": (
                0.10,
                True,
            ),
            "Processing_Time_Seconds": (
                0.05,
                False,
            ),
            "Peak_Memory_MB": (
                0.05,
                False,
            ),
            "Mean_Absolute_Confidence_Change": (
                0.05,
                False,
            ),
        }

        composite = pd.Series(
            [0.0] * len(scored),
            index=scored.index,
        )

        for metric, (
            weight,
            higher_is_better,
        ) in metric_weights.items():
            normalized = self.normalize_metric(
                scored[metric],
                higher_is_better,
            )

            scored[
                f"Normalized_{metric}"
            ] = normalized

            composite += normalized * weight

        scored[
            "Composite_Performance_Score"
        ] = composite

        scored["Overall_Rank"] = (
            scored[
                "Composite_Performance_Score"
            ]
            .rank(
                ascending=False,
                method="min",
            )
            .astype(int)
        )

        columns = [
            "Model",
            "Composite_Performance_Score",
            "Overall_Rank",
        ]

        ranking = scored[
            columns
        ].copy()

        ranking[
            "Composite_Performance_Score"
        ] = ranking[
            "Composite_Performance_Score"
        ].round(4)

        return ranking.sort_values(
            [
                "Overall_Rank",
                "Model",
            ]
        ).reset_index(drop=True)

    def build_statistical_comparison(
        self,
        summary: pd.DataFrame,
    ) -> pd.DataFrame:
        proposed_row = summary[
            summary["Model"] == MODEL_FUZZY
        ]

        if proposed_row.empty:
            raise RuntimeError(
                "Proposed fuzzy model summary was not found."
            )

        proposed = proposed_row.iloc[0]

        metrics = [
            "Recommendation_Coverage_Percentage",
            "Reliability_Percentage",
            "Complete_Recommendation_Percentage",
            "Explainability_Percentage",
            "Mean_Confidence_Percentage",
            "Recommendation_Stability_Percentage",
            "Rule_Utilization_Percentage",
            "Processing_Time_Seconds",
            "Response_Time_Milliseconds_Per_Profile",
            "Peak_Memory_MB",
        ]

        rows: List[Dict[str, Any]] = []

        for baseline_model in (
            MODEL_APS,
            MODEL_RIASEC,
            MODEL_CRISP,
        ):
            baseline_row = summary[
                summary["Model"]
                == baseline_model
            ]

            if baseline_row.empty:
                continue

            baseline = baseline_row.iloc[0]

            for metric in metrics:
                baseline_value = self.safe_float(
                    baseline[metric]
                )

                proposed_value = self.safe_float(
                    proposed[metric]
                )

                difference = (
                    proposed_value
                    - baseline_value
                )

                relative_change = (
                    (difference / baseline_value)
                    * 100.0
                    if baseline_value != 0.0
                    else None
                )

                rows.append(
                    {
                        "Baseline_Model": baseline_model,
                        "Metric": metric,
                        "Baseline_Value": round(
                            baseline_value,
                            6,
                        ),
                        "Proposed_Fuzzy_Value": round(
                            proposed_value,
                            6,
                        ),
                        "Absolute_Difference": round(
                            difference,
                            6,
                        ),
                        "Relative_Change_Percentage": (
                            round(
                                relative_change,
                                4,
                            )
                            if relative_change
                            is not None
                            else None
                        ),
                    }
                )

        return pd.DataFrame(rows)

    def build_overall_results(
        self,
        summary: pd.DataFrame,
        ranking: pd.DataFrame,
    ) -> pd.DataFrame:
        return (
            summary.merge(
                ranking,
                on="Model",
                how="left",
            )
            .sort_values(
                [
                    "Overall_Rank",
                    "Model",
                ]
            )
            .reset_index(drop=True)
        )

    # =========================================================================
    # SAVE TABLES
    # =========================================================================

    def save_tables(
        self,
    ) -> None:
        profile_results = pd.DataFrame(
            self.profile_rows
        )

        stability_results = pd.DataFrame(
            self.stability_rows
        )

        performance = (
            self.build_performance_metrics()
        )

        summary = self.build_model_summary(
            performance
        )

        ranking = self.build_ranking(
            summary
        )

        statistical = (
            self.build_statistical_comparison(
                summary
            )
        )

        overall = self.build_overall_results(
            summary,
            ranking,
        )

        profile_results.to_csv(
            self.tables_directory
            / "experiment7_profile_results.csv",
            index=False,
        )

        stability_results.to_csv(
            self.tables_directory
            / "experiment7_stability_results.csv",
            index=False,
        )

        performance.to_csv(
            self.tables_directory
            / "model_performance_metrics.csv",
            index=False,
        )

        summary.to_csv(
            self.tables_directory
            / "model_comparison_summary.csv",
            index=False,
        )

        ranking.to_csv(
            self.tables_directory
            / "model_ranking.csv",
            index=False,
        )

        statistical.to_csv(
            self.tables_directory
            / "statistical_comparison.csv",
            index=False,
        )

        overall.to_csv(
            self.tables_directory
            / "experiment7_overall_results.csv",
            index=False,
        )

        self.profile_results_df = profile_results
        self.stability_results_df = stability_results
        self.performance_df = performance
        self.summary_df = summary
        self.ranking_df = ranking
        self.statistical_df = statistical
        self.overall_df = overall

    # =========================================================================
    # FIGURES
    # =========================================================================

    def create_bar_chart(
        self,
        values: pd.Series,
        labels: pd.Series,
        ylabel: str,
        title: str,
        filename: str,
        upper_limit: Optional[float] = None,
    ) -> None:
        plt.figure(
            figsize=(11, 6)
        )

        plt.bar(
            labels,
            values,
        )

        plt.xlabel("Model")
        plt.ylabel(ylabel)
        plt.title(title)

        if upper_limit is not None:
            plt.ylim(
                0,
                upper_limit,
            )

        plt.xticks(
            rotation=25,
            ha="right",
        )

        plt.tight_layout()

        plt.savefig(
            self.figures_directory
            / filename,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

    def generate_figures(
        self,
    ) -> None:
        self.create_bar_chart(
            values=self.summary_df[
                "Reliability_Percentage"
            ],
            labels=self.summary_df["Model"],
            ylabel="Reliability (%)",
            title=(
                "Comparative Recommendation Reliability"
            ),
            filename="model_accuracy_comparison.png",
            upper_limit=105,
        )

        self.create_bar_chart(
            values=self.summary_df[
                "Processing_Time_Seconds"
            ],
            labels=self.summary_df["Model"],
            ylabel="Processing Time (Seconds)",
            title=(
                "Comparative Model Processing Time"
            ),
            filename="model_processing_time.png",
        )

        self.create_bar_chart(
            values=self.summary_df[
                "Peak_Memory_MB"
            ],
            labels=self.summary_df["Model"],
            ylabel="Peak Memory (MB)",
            title=(
                "Comparative Peak Memory Utilization"
            ),
            filename="model_memory_usage.png",
        )

        self.create_bar_chart(
            values=self.summary_df[
                "Mean_Confidence_Percentage"
            ],
            labels=self.summary_df["Model"],
            ylabel="Mean Confidence (%)",
            title=(
                "Comparative Recommendation Confidence"
            ),
            filename="model_confidence.png",
            upper_limit=105,
        )

        ordered = self.ranking_df.sort_values(
            "Overall_Rank"
        )

        self.create_bar_chart(
            values=ordered[
                "Composite_Performance_Score"
            ],
            labels=ordered["Model"],
            ylabel="Composite Score",
            title=(
                "Overall Comparative Model Ranking"
            ),
            filename="overall_model_ranking.png",
            upper_limit=105,
        )

    # =========================================================================
    # CONSOLE REPORT
    # =========================================================================

    def print_summary(
        self,
    ) -> None:
        columns = [
            "Model",
            "Recommendation_Coverage_Percentage",
            "Reliability_Percentage",
            "Explainability_Percentage",
            "Mean_Confidence_Percentage",
            "Recommendation_Stability_Percentage",
            "Processing_Time_Seconds",
            "Peak_Memory_MB",
            "Composite_Performance_Score",
            "Overall_Rank",
        ]

        print(
            "\n"
            + "=" * 120
        )

        print(
            "EXPERIMENT 7 VERSION 2: "
            "COMPARATIVE PERFORMANCE EVALUATION"
        )

        print(
            "=" * 120
        )

        print(
            self.overall_df[
                columns
            ].to_string(index=False)
        )

        best = self.ranking_df.iloc[0]

        print(
            "\nBest-performing model:"
        )

        print(
            f"  {best['Model']} "
            f"(Composite score: "
            f"{best['Composite_Performance_Score']:.2f}; "
            f"Rank: {int(best['Overall_Rank'])})"
        )

        print(
            "\nInterpretation warning:"
        )

        profile_source_values = (
            self.profile_results_df[
                "Reference_Source"
            ]
            .dropna()
            .unique()
            .tolist()
        )

        if any(
            "consensus" in str(value).lower()
            for value in profile_source_values
        ):
            print(
                "  No external ground-truth pathway column was "
                "detected in at least one dataset. Reliability "
                "for that dataset is agreement with the four-model "
                "consensus and should be reported as agreement-based "
                "reliability, not classification accuracy."
            )
        else:
            print(
                "  Reliability was calculated against the dataset's "
                "ground-truth pathway labels."
            )

        print(
            "\nGenerated tables:"
        )

        for filename in (
            "model_comparison_summary.csv",
            "model_performance_metrics.csv",
            "model_ranking.csv",
            "statistical_comparison.csv",
            "experiment7_overall_results.csv",
            "experiment7_profile_results.csv",
            "experiment7_stability_results.csv",
        ):
            print(
                f"  {self.tables_directory / filename}"
            )

        print(
            "\nGenerated figures:"
        )

        for filename in (
            "model_accuracy_comparison.png",
            "model_processing_time.png",
            "model_memory_usage.png",
            "model_confidence.png",
            "overall_model_ranking.png",
        ):
            print(
                f"  {self.figures_directory / filename}"
            )

        print(
            "=" * 120
        )

    # =========================================================================
    # MAIN EXECUTION
    # =========================================================================

    def run(
        self,
    ) -> None:
        print(
            "\nStarting Experiment 7 Version 2..."
        )

        print(
            "Exact fuzzy-engine pathway labels:"
        )

        for pathway in PATHWAYS:
            print(
                f"  - {pathway}"
            )

        for dataset_path in self.dataset_paths:
            self.evaluate_dataset(
                dataset_path
            )

        self.save_tables()
        self.generate_figures()
        self.print_summary()

        print(
            "\nExperiment 7 Version 2 completed successfully."
        )


# =============================================================================
# ENTRY POINT
# =============================================================================

def main() -> None:
    datasets = [
        PROJECT_ROOT
        / "data"
        / "dataset_100.csv",

        PROJECT_ROOT
        / "data"
        / "dataset_500.csv",

        PROJECT_ROOT
        / "data"
        / "dataset_1000.csv",
    ]

    evaluator = Experiment7Evaluator(
        dataset_paths=datasets,
        tables_directory=(
            PROJECT_ROOT
            / "tables"
        ),
        figures_directory=(
            PROJECT_ROOT
            / "figures"
        ),
        repetitions=3,
        perturbation_percentage=5.0,
    )

    evaluator.run()


if __name__ == "__main__":
    main()