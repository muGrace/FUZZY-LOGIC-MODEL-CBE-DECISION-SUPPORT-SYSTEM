import pandas as pd

from fuzzy_engine.membership_functions import fuzzify_profile

df = pd.read_csv("data/dataset_100.csv")

profile = df.iloc[0]

print("\nFIRST LEARNER PROFILE\n")

print(profile)

print("\nFUZZIFIED VALUES\n")

fuzzy = fuzzify_profile(profile)

for variable, memberships in fuzzy.items():
    print(variable)
    print(memberships)
    print()