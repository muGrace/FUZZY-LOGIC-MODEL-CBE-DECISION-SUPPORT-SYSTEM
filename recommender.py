"""
recommender.py
=========================================================
Integration wrapper for the Hierarchical Mamdani Fuzzy
Academic Recommender System.

Designed for Python 3.11 and later integration with a
RASA custom action and SQLite persistence layer.

Expected engine modules in the same package:
    membership_functions.py
    pathway_rules.py
    aggregation.py
    defuzzification.py
    track_rules.py
    track_inference.py
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from statistics import mean
from typing import Any, Dict, Mapping, Optional, Sequence

from .membership_functions import fuzzify_profile
from .pathway_rules import evaluate_pathway_rules
from .aggregation import aggregate_pathways
from .defuzzification import height_defuzzification
from .track_rules import evaluate_track_rules
from .track_inference import aggregate_tracks, defuzzify_track
RIASEC_KEYS = (
    "Realistic",
    "Investigative",
    "Artistic",
    "Social",
    "Enterprising",
    "Conventional",
)

DEFAULT_SUBJECT_GROUPS: Dict[str, tuple[str, ...]] = {
    "STEM_Performance": (
        "Mathematics",
        "Integrated Science",
        "Computer Studies",
        "Pre-Technical Studies",
    ),
    "Social_Performance": (
        "English",
        "Kiswahili",
        "Social Studies",
    ),
    "Arts_Performance": (
        "Creative Arts",
        "Physical Education and Sports",
    ),
}


@dataclass(frozen=True)
class RecommendationResult:
    """Complete output returned to RASA and SQLite."""

    learner_id: Optional[str]
    weighted_subject_scores: Dict[str, float]
    pathway_performance: Dict[str, float]
    fuzzy_profile: Dict[str, Dict[str, float]]
    pathway: Optional[str]
    pathway_confidence: float
    pathway_winning_rule: Optional[str]
    pathway_reason: str
    pathway_activated_rules: list[Dict[str, Any]]
    pathway_aggregated_outputs: Dict[str, float]
    track: Optional[str]
    track_confidence: float
    track_winning_rule: Optional[str]
    track_reason: str
    track_activated_rules: list[Dict[str, Any]]
    track_aggregated_outputs: Dict[str, float]
    overall_confidence: float
    explanation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class HierarchicalFuzzyRecommender:
    """
    Orchestrates preprocessing and the two-level Mamdani FIS.

    Input format
    ------------
    riasec_scores:
        Mapping containing the six RIASEC dimensions, each in [0, 100].

    subject_scores:
        Mapping where each subject has Grade 7, Grade 8 and Grade 9
        values. Both forms below are accepted:

        {
            "Mathematics": {"grade_7": 70, "grade_8": 75, "grade_9": 80}
        }

        or:

        {
            "Mathematics": [70, 75, 80]
        }
    """

    def __init__(
        self,
        subject_groups: Optional[Mapping[str, Sequence[str]]] = None,
        grade_weights: tuple[float, float, float] = (0.2, 0.2, 0.6),
    ) -> None:
        self.subject_groups = {
            name: tuple(subjects)
            for name, subjects in (
                subject_groups or DEFAULT_SUBJECT_GROUPS
            ).items()
        }
        self.grade_weights = grade_weights
        self._validate_configuration()

    def recommend(
        self,
        riasec_scores: Mapping[str, float],
        subject_scores: Mapping[str, Any],
        learner_id: Optional[str] = None,
    ) -> RecommendationResult:
        """Generate pathway, track, confidence and explanation."""

        clean_riasec = self._validate_riasec(riasec_scores)
        weighted_subject_scores = self._calculate_weighted_subject_scores(
            subject_scores
        )
        pathway_performance = self._calculate_pathway_performance(
            weighted_subject_scores
        )

        crisp_profile: Dict[str, float] = {
            **clean_riasec,
            **pathway_performance,
        }

        fuzzy_profile = fuzzify_profile(crisp_profile)

        pathway_rules = evaluate_pathway_rules(fuzzy_profile)
        pathway_outputs = aggregate_pathways(pathway_rules)

        # Prevent max(dict) from selecting STEM when every output is zero.
        highest_pathway_strength = max(pathway_outputs.values(), default=0.0)

        if highest_pathway_strength <= 0.0:
            pathway_result = {
                "recommended_pathway": None,
                "confidence": 0.0,
                "winning_rule": None,
                "reason": "No pathway rule was activated.",
                "activated_rules": 0,
                "aggregated_outputs": pathway_outputs,
            }
        else:
            pathway_result = height_defuzzification(
                pathway_outputs,
                pathway_rules,
            )

        pathway = pathway_result["recommended_pathway"]

        if pathway is None:
            track_rules: list[Dict[str, Any]] = []
            track_result = {
                "recommended_track": None,
                "confidence": 0.0,
                "winning_rule": None,
                "reason": (
                    "No track recommendation was attempted because "
                    "no pathway was selected."
                ),
                "activated_rules": 0,
                "aggregated_outputs": {},
            }
        else:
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

        pathway_confidence = float(pathway_result["confidence"])
        track_confidence = float(track_result["confidence"])
        overall_confidence = self._overall_confidence(
            pathway_confidence,
            track_confidence,
            track_result["recommended_track"],
        )

        explanation = self._build_explanation(
            pathway_result=pathway_result,
            track_result=track_result,
        )

        return RecommendationResult(
            learner_id=learner_id,
            weighted_subject_scores=weighted_subject_scores,
            pathway_performance=pathway_performance,
            fuzzy_profile=fuzzy_profile,
            pathway=pathway,
            pathway_confidence=pathway_confidence,
            pathway_winning_rule=pathway_result["winning_rule"],
            pathway_reason=pathway_result["reason"],
            pathway_activated_rules=pathway_rules,
            pathway_aggregated_outputs=pathway_outputs,
            track=track_result["recommended_track"],
            track_confidence=track_confidence,
            track_winning_rule=track_result["winning_rule"],
            track_reason=track_result["reason"],
            track_activated_rules=track_rules,
            track_aggregated_outputs=track_result["aggregated_outputs"],
            overall_confidence=overall_confidence,
            explanation=explanation,
        )

    def _calculate_weighted_subject_scores(
        self,
        subject_scores: Mapping[str, Any],
    ) -> Dict[str, float]:
        results: Dict[str, float] = {}

        required_subjects = {
            subject
            for subjects in self.subject_groups.values()
            for subject in subjects
        }

        missing = sorted(required_subjects - set(subject_scores))
        if missing:
            raise ValueError(
                "Missing subject scores for: " + ", ".join(missing)
            )

        for subject in required_subjects:
            g7, g8, g9 = self._extract_grade_scores(
                subject,
                subject_scores[subject],
            )
            weighted = (
                self.grade_weights[0] * g7
                + self.grade_weights[1] * g8
                + self.grade_weights[2] * g9
            )
            results[subject] = round(weighted, 3)

        return results

    def _calculate_pathway_performance(
        self,
        weighted_subject_scores: Mapping[str, float],
    ) -> Dict[str, float]:
        results: Dict[str, float] = {}

        for performance_name, subjects in self.subject_groups.items():
            values = [
                weighted_subject_scores[subject]
                for subject in subjects
            ]
            results[performance_name] = round(mean(values), 3)

        return results

    @staticmethod
    def _extract_grade_scores(
        subject: str,
        values: Any,
    ) -> tuple[float, float, float]:
        if isinstance(values, Mapping):
            try:
                grades = (
                    float(values["grade_7"]),
                    float(values["grade_8"]),
                    float(values["grade_9"]),
                )
            except KeyError as exc:
                raise ValueError(
                    f"{subject} must contain grade_7, grade_8 and grade_9."
                ) from exc
        elif isinstance(values, Sequence) and not isinstance(
            values, (str, bytes)
        ):
            if len(values) != 3:
                raise ValueError(
                    f"{subject} must contain exactly three grade scores."
                )
            grades = tuple(float(value) for value in values)
        else:
            raise ValueError(
                f"Unsupported score structure for {subject}."
            )

        for score in grades:
            HierarchicalFuzzyRecommender._validate_score(
                score,
                f"{subject} score",
            )

        return grades  # type: ignore[return-value]

    @staticmethod
    def _validate_riasec(
        riasec_scores: Mapping[str, float],
    ) -> Dict[str, float]:
        missing = [key for key in RIASEC_KEYS if key not in riasec_scores]
        if missing:
            raise ValueError(
                "Missing RIASEC scores for: " + ", ".join(missing)
            )

        clean: Dict[str, float] = {}
        for key in RIASEC_KEYS:
            value = float(riasec_scores[key])
            HierarchicalFuzzyRecommender._validate_score(
                value,
                f"{key} score",
            )
            clean[key] = value

        return clean

    @staticmethod
    def _validate_score(value: float, label: str) -> None:
        if not 0.0 <= value <= 100.0:
            raise ValueError(
                f"{label} must be between 0 and 100; received {value}."
            )

    def _validate_configuration(self) -> None:
        required_outputs = {
            "STEM_Performance",
            "Social_Performance",
            "Arts_Performance",
        }
        if set(self.subject_groups) != required_outputs:
            raise ValueError(
                "subject_groups must define exactly: "
                "STEM_Performance, Social_Performance and Arts_Performance."
            )

        if len(self.grade_weights) != 3:
            raise ValueError("Three grade weights are required.")

        if abs(sum(self.grade_weights) - 1.0) > 1e-9:
            raise ValueError("Grade weights must add up to 1.0.")

    @staticmethod
    def _overall_confidence(
        pathway_confidence: float,
        track_confidence: float,
        track: Optional[str],
    ) -> float:
        if pathway_confidence <= 0.0:
            return 0.0
        if track is None:
            return round(pathway_confidence, 3)
        return round(
            (pathway_confidence + track_confidence) / 2.0,
            3,
        )

    @staticmethod
    def _build_explanation(
        pathway_result: Mapping[str, Any],
        track_result: Mapping[str, Any],
    ) -> str:
        pathway = pathway_result["recommended_pathway"]
        if pathway is None:
            return (
                "No pathway recommendation was generated because none "
                "of the pathway rules achieved a positive firing strength."
            )

        parts = [
            (
                f"{pathway} was selected by rule "
                f"{pathway_result['winning_rule']} because "
                f"{pathway_result['reason']}."
            )
        ]

        track = track_result["recommended_track"]
        if track is not None:
            parts.append(
                (
                    f"{track} was selected by rule "
                    f"{track_result['winning_rule']} because "
                    f"{track_result['reason']}."
                )
            )
        else:
            parts.append(
                "A track was not assigned because no track rule achieved "
                "a positive firing strength for the selected pathway."
            )

        return " ".join(parts)


if __name__ == "__main__":
    # Simple local smoke test. Replace these values with a real profile.
    recommender = HierarchicalFuzzyRecommender()

    sample_riasec = {
        "Realistic": 82,
        "Investigative": 88,
        "Artistic": 45,
        "Social": 50,
        "Enterprising": 40,
        "Conventional": 68,
    }

    sample_subjects = {
        "Mathematics": [72, 78, 86],
        "Integrated Science": [74, 80, 88],
        "Computer Studies": [76, 82, 90],
        "Pre-Technical Studies": [70, 76, 84],
        "English": [65, 68, 72],
        "Kiswahili": [66, 69, 73],
        "Social Studies": [64, 67, 71],
        "Creative Arts": [58, 60, 64],
        "Physical Education and Sports": [62, 65, 68],
    }

    result = recommender.recommend(
        riasec_scores=sample_riasec,
        subject_scores=sample_subjects,
        learner_id="TEST-001",
    )

    print(result.to_dict())