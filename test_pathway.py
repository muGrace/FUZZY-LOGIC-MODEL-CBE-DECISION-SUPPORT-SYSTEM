import pandas as pd

from fuzzy_engine.membership_functions import fuzzify_profile
from fuzzy_engine.pathway_rules import evaluate_pathway_rules
from fuzzy_engine.inference_engine import select_best_pathway


df = pd.read_csv("data/dataset_100.csv")

profile = df.iloc[0]

fuzzy = fuzzify_profile(profile)

rules = evaluate_pathway_rules(fuzzy)

best = select_best_pathway(rules)

print("\nPATHWAY RECOMMENDATION\n")

print(best)