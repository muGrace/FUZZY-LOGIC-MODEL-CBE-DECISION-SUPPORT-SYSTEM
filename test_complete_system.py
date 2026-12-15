"""
test_complete_system.py
--------------------------------------------------
Complete end-to-end test of the fuzzy recommender
system.

Pipeline:
Dataset
    ↓
Fuzzification
    ↓
Tier 1 Pathway Recommendation
    ↓
Tier 2 Track Recommendation
"""

import pandas as pd

from fuzzy_engine.membership_functions import fuzzify_profile
from fuzzy_engine.pathway_rules import evaluate_pathway_rules
from fuzzy_engine.aggregation import aggregate_pathways
from fuzzy_engine.defuzzification import height_defuzzification

from fuzzy_engine.track_rules import evaluate_track_rules
from fuzzy_engine.track_inference import (
    aggregate_tracks,
    defuzzify_track
)


# ======================================================
# Load one learner profile
# ======================================================

df = pd.read_csv("data/dataset_100.csv")

profile = df.iloc[0]

print("=" * 70)
print("LEARNER PROFILE")
print("=" * 70)

print(profile)

# ======================================================
# STEP 1: FUZZIFICATION
# ======================================================

fuzzy_profile = fuzzify_profile(profile)

# ======================================================
# STEP 2: PATHWAY RECOMMENDATION
# ======================================================

activated_pathway_rules = evaluate_pathway_rules(fuzzy_profile)

aggregated_pathways = aggregate_pathways(
    activated_pathway_rules
)

pathway_result = height_defuzzification(
    aggregated_pathways,
    activated_pathway_rules
)

print("\n")
print("=" * 70)
print("PATHWAY RECOMMENDATION")
print("=" * 70)

print(f"Recommended Pathway : {pathway_result['recommended_pathway']}")
print(f"Confidence          : {pathway_result['confidence']}")
print(f"Winning Rule        : {pathway_result['winning_rule']}")
print(f"Reason              : {pathway_result['reason']}")

# ======================================================
# STEP 3: TRACK RECOMMENDATION
# ======================================================

activated_track_rules = evaluate_track_rules(
    fuzzy_profile,
    pathway_result["recommended_pathway"]
)

aggregated_tracks = aggregate_tracks(
    activated_track_rules,
    pathway_result["recommended_pathway"]
)

track_result = defuzzify_track(
    aggregated_tracks,
    activated_track_rules
)

print("\n")
print("=" * 70)
print("TRACK RECOMMENDATION")
print("=" * 70)

print(f"Recommended Track   : {track_result['recommended_track']}")
print(f"Confidence          : {track_result['confidence']}")
print(f"Winning Rule        : {track_result['winning_rule']}")
print(f"Reason              : {track_result['reason']}")

# ======================================================
# FINAL DSS OUTPUT
# ======================================================

print("\n")
print("=" * 70)
print("FINAL DECISION SUPPORT RECOMMENDATION")
print("=" * 70)

print(f"PATHWAY : {pathway_result['recommended_pathway']}")
print(f"TRACK   : {track_result['recommended_track']}")

print("\nExplanation")

print(
    f"The learner demonstrates strengths that best align with the "
    f"{pathway_result['recommended_pathway']} pathway. "
    f"Within this pathway, the most appropriate track is "
    f"{track_result['recommended_track']}. "
    f"This recommendation is supported by "
    f"{pathway_result['reason']} "
    f"and further refined using "
    f"{track_result['reason']}."
)

print("\n")
print("=" * 70)
print("SYSTEM TEST COMPLETED SUCCESSFULLY")
print("=" * 70)