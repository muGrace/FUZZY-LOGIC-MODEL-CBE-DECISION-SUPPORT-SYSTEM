"""
track_inference.py
--------------------------------------------------
Aggregation and height defuzzification for the
Tier 2 track recommendation engine.
"""

from typing import Dict, List, Any


TRACKS = {
    "STEM": [
        "Pure Sciences",
        "Engineering and Technology",
        "Applied Sciences"
    ],

    "Social Sciences": [
        "Business Studies",
        "Humanities and Social Sciences",
        "Languages and Literature"
    ],

    "Arts & Sports Science": [
        "Performing and Creative Arts",
        "Sports Science"
    ]
}


def aggregate_tracks(
    activated_rules: List[Dict[str, Any]],
    recommended_pathway: str
) -> Dict[str, float]:
    """
    Aggregate activated track rules using the Mamdani MAX operator.
    """

    if recommended_pathway not in TRACKS:
        raise ValueError(
            f"Unknown pathway: {recommended_pathway}"
        )

    aggregated = {
        track: 0.0
        for track in TRACKS[recommended_pathway]
    }

    for rule in activated_rules:
        track = rule["track"]
        strength = float(rule["strength"])

        aggregated[track] = max(
            aggregated.get(track, 0.0),
            strength
        )

    return aggregated


def defuzzify_track(
    aggregated_tracks: Dict[str, float],
    activated_rules: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Select the track with the highest aggregated firing strength.
    """

    if not aggregated_tracks:
        return {
            "recommended_track": None,
            "confidence": 0.0,
            "winning_rule": None,
            "reason": "No track outputs were available.",
            "activated_rules": 0,
            "aggregated_outputs": {}
        }

    recommended_track = max(
        aggregated_tracks,
        key=aggregated_tracks.get
    )

    confidence = float(
        aggregated_tracks[recommended_track]
    )

    if confidence == 0:
        return {
            "recommended_track": None,
            "confidence": 0.0,
            "winning_rule": None,
            "reason": (
                "No track rule was activated for the "
                "selected pathway."
            ),
            "activated_rules": len(activated_rules),
            "aggregated_outputs": aggregated_tracks
        }

    matching_rules = [
        rule for rule in activated_rules
        if rule["track"] == recommended_track
    ]

    winning_rule = max(
        matching_rules,
        key=lambda rule: rule["strength"]
    )

    return {
        "recommended_track": recommended_track,
        "confidence": float(round(confidence, 3)),
        "winning_rule": winning_rule["id"],
        "reason": winning_rule["reason"],
        "activated_rules": len(activated_rules),
        "aggregated_outputs": aggregated_tracks
    }