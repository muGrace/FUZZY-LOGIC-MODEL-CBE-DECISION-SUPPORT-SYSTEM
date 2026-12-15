"""
inference_engine.py
-----------------------------------
Implements Mamdani Max Membership
"""

def select_best_pathway(recommendations):

    valid = [
        rule
        for rule in recommendations
        if rule["strength"] > 0
    ]

    if len(valid) == 0:
        return None

    best = max(
        valid,
        key=lambda r: r["strength"]
    )

    return best