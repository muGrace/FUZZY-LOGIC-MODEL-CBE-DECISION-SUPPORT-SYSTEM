from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd


RANDOM_SEED = 42
DATA_DIRECTORY = Path("data")

RIASEC_DIMENSIONS = [
    "Realistic",
    "Investigative",
    "Artistic",
    "Social",
    "Enterprising",
    "Conventional",
]

SUBJECTS = [
    "Mathematics",
    "Integrated_Science",
    "Agriculture",
    "PreTechnical_Studies",
    "English",
    "Kiswahili",
    "Social_Studies",
    "Creative_Arts",
]

DATASET_SIZES = [100, 500, 1000]


def bounded_normal(
    mean: float,
    standard_deviation: float,
    minimum: float = 0,
    maximum: float = 100,
) -> float:
    """Generate a normally distributed score restricted to a valid range."""
    value = np.random.normal(mean, standard_deviation)
    return round(float(np.clip(value, minimum, maximum)), 2)


def generate_riasec_scores() -> dict[str, float]:
    """
    Generate six RIASEC dimension scores.

    The scores represent aggregated psychometric results converted
    to a 0–100 scale.
    """
    dominant_dimension = random.choice(RIASEC_DIMENSIONS)

    scores: dict[str, float] = {}

    for dimension in RIASEC_DIMENSIONS:
        if dimension == dominant_dimension:
            scores[dimension] = bounded_normal(78, 12)
        else:
            scores[dimension] = bounded_normal(55, 18)

    return scores


def generate_subject_scores() -> dict[str, float]:
    """
    Generate Grade 7, Grade 8 and Grade 9 subject scores.

    Scores follow a normal distribution to represent realistic
    educational performance variation.
    """
    learner_ability = bounded_normal(65, 12, 25, 95)

    subject_scores: dict[str, float] = {}

    for subject in SUBJECTS:
        subject_bias = np.random.normal(0, 8)

        grade_7 = bounded_normal(learner_ability + subject_bias - 2, 7)
        grade_8 = bounded_normal(learner_ability + subject_bias, 7)
        grade_9 = bounded_normal(learner_ability + subject_bias + 2, 7)

        subject_scores[f"{subject}_G7"] = grade_7
        subject_scores[f"{subject}_G8"] = grade_8
        subject_scores[f"{subject}_G9"] = grade_9

    return subject_scores


def calculate_aps(subject_scores: dict[str, float]) -> dict[str, float]:
    """
    Calculate the Academic Performance Score for each subject.

    APS = 0.2(G7) + 0.2(G8) + 0.6(G9)
    """
    aps_scores: dict[str, float] = {}

    for subject in SUBJECTS:
        grade_7 = subject_scores[f"{subject}_G7"]
        grade_8 = subject_scores[f"{subject}_G8"]
        grade_9 = subject_scores[f"{subject}_G9"]

        aps = (0.2 * grade_7) + (0.2 * grade_8) + (0.6 * grade_9)
        aps_scores[f"{subject}_APS"] = round(aps, 2)

    return aps_scores


def calculate_pathway_performance(
    aps_scores: dict[str, float],
) -> dict[str, float]:
    """Group subject APS values into pathway performance indicators."""

    stem_subjects = [
        "Mathematics_APS",
        "Integrated_Science_APS",
        "Agriculture_APS",
        "PreTechnical_Studies_APS",
    ]

    social_subjects = [
        "English_APS",
        "Kiswahili_APS",
        "Social_Studies_APS",
    ]

    arts_subjects = [
        "Creative_Arts_APS",
    ]

    stem_performance = np.mean([aps_scores[item] for item in stem_subjects])
    social_performance = np.mean([aps_scores[item] for item in social_subjects])
    arts_performance = np.mean([aps_scores[item] for item in arts_subjects])

    return {
        "STEM_Performance": round(float(stem_performance), 2),
        "Social_Performance": round(float(social_performance), 2),
        "Arts_Performance": round(float(arts_performance), 2),
    }


def generate_profile(profile_id: int) -> dict[str, float | int]:
    """Generate one complete simulated learner profile."""
    riasec_scores = generate_riasec_scores()
    subject_scores = generate_subject_scores()
    aps_scores = calculate_aps(subject_scores)
    pathway_scores = calculate_pathway_performance(aps_scores)

    return {
        "Profile_ID": profile_id,
        **riasec_scores,
        **subject_scores,
        **aps_scores,
        **pathway_scores,
    }


def generate_dataset(size: int) -> pd.DataFrame:
    """Generate a dataset containing the requested number of profiles."""
    profiles = [
        generate_profile(profile_id=index)
        for index in range(1, size + 1)
    ]

    return pd.DataFrame(profiles)


def save_dataset(size: int) -> Path:
    """Generate and save one dataset."""
    DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)

    dataset = generate_dataset(size)
    output_path = DATA_DIRECTORY / f"dataset_{size}.csv"

    dataset.to_csv(output_path, index=False)

    return output_path


def main() -> None:
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    print("Generating simulated learner datasets...")

    for size in DATASET_SIZES:
        output_path = save_dataset(size)
        print(f"Created: {output_path}")

    print("Dataset generation completed successfully.")


if __name__ == "__main__":
    main()