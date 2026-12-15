"""
aggregation.py
--------------------------------------------------
Mamdani MAX Aggregation

Aggregates all activated pathway rules using
the Mamdani Maximum (MAX) operator.
"""


def aggregate_pathways(activated_rules):
    """
    Aggregate pathway firing strengths using
    the Mamdani MAX operator.

    Parameters
    ----------
    activated_rules : list
        Activated fuzzy rules from Tier 1.

    Returns
    -------
    dict
        Aggregated membership values for each pathway.
    """

    aggregated = {
        "STEM": 0.0,
        "Social Sciences": 0.0,
        "Arts & Sports Science": 0.0
    }

    # No activated rules
    if not activated_rules:
        return aggregated

    # Aggregate using MAX
    for rule in activated_rules:

        pathway = rule["pathway"]
        strength = float(rule["strength"])

        aggregated[pathway] = max(
            aggregated[pathway],
            strength
        )

    return aggregated