import pandas as pd

from fuzzy_engine.membership_functions import fuzzify_profile
from fuzzy_engine.pathway_rules import evaluate_pathway_rules
from fuzzy_engine.aggregation import aggregate_pathways


df = pd.read_csv("data/dataset_100.csv")

profile = df.iloc[0]

fuzzy = fuzzify_profile(profile)

rules = evaluate_pathway_rules(fuzzy)

aggregated = aggregate_pathways(rules)

print("\nACTIVATED RULES\n")

for rule in rules:
    print(rule)

print("\nAGGREGATED OUTPUT\n")

print(aggregated)