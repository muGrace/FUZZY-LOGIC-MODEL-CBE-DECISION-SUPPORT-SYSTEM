import pandas as pd

from fuzzy_engine.membership_functions import fuzzify_profile
from fuzzy_engine.pathway_rules import evaluate_pathway_rules
from fuzzy_engine.aggregation import aggregate_pathways
from fuzzy_engine.defuzzification import height_defuzzification

# ---------------------------------------------------
# Load one learner profile
# ---------------------------------------------------
df = pd.read_csv("data/dataset_100.csv")

profile = df.iloc[0]

print("=" * 60)
print("PROFILE")
print("=" * 60)

print(profile)

# ---------------------------------------------------
# Fuzzification
# ---------------------------------------------------
fuzzy_profile = fuzzify_profile(profile)

print("\n")
print("=" * 60)
print("FUZZIFIED VARIABLES")
print("=" * 60)

for variable, memberships in fuzzy_profile.items():
    print(f"{variable:22} {memberships}")

# ---------------------------------------------------
# Rule Evaluation
# ---------------------------------------------------
activated_rules = evaluate_pathway_rules(fuzzy_profile)

print("\n")
print("=" * 60)
print("ACTIVATED RULES")
print("=" * 60)

for rule in activated_rules:
    print(
        f'{rule["id"]} | '
        f'{rule["pathway"]} | '
        f'Strength={rule["strength"]:.3f} | '
        f'{rule["reason"]}'
    )

# ---------------------------------------------------
# Aggregation
# ---------------------------------------------------
aggregated = aggregate_pathways(activated_rules)

print("\n")
print("=" * 60)
print("AGGREGATED OUTPUTS")
print("=" * 60)

for pathway, value in aggregated.items():
    print(f"{pathway:25} {value:.3f}")

# ---------------------------------------------------
# Height Defuzzification
# ---------------------------------------------------
result = height_defuzzification(
    aggregated,
    activated_rules
)

print("\n")
print("=" * 60)
print("FINAL RECOMMENDATION")
print("=" * 60)

print(f"Recommended Pathway : {result['recommended_pathway']}")
print(f"Confidence          : {result['confidence']}")
print(f"Winning Rule        : {result['winning_rule']}")
print(f"Reason              : {result['reason']}")
print(f"Activated Rules     : {result['activated_rules']}")

print("\n")
print("=" * 60)
print("END OF TEST")
print("=" * 60)