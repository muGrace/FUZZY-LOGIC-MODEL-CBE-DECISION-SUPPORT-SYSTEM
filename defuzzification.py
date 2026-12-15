"""
defuzzification.py
--------------------------------------------------
Height Defuzzification

Selects the final pathway recommendation using
the Maximum Membership (Height) method and
provides explainability information.
"""


def height_defuzzification(aggregated_outputs, activated_rules):
    """
    Height Defuzzification

    Parameters
    ----------
    aggregated_outputs : dict
        Aggregated membership values for each pathway.

    activated_rules : list
        List of activated pathway rules.

    Returns
    -------
    dict
        Final pathway recommendation and explanation.
    """

    # -------------------------------------------------
    # Handle case where no pathway rule is activated
    # -------------------------------------------------

    if not aggregated_outputs or max(aggregated_outputs.values()) == 0:

        return {

            "recommended_pathway": None,

            "confidence": 0.0,

            "winning_rule": None,

            "reason": "No pathway rule was activated.",

            "activated_rules": len(activated_rules),

            "aggregated_outputs": aggregated_outputs

        }

    # -------------------------------------------------
    # Select pathway with highest membership
    # -------------------------------------------------

    recommended_pathway = max(
        aggregated_outputs,
        key=aggregated_outputs.get
    )

    confidence = round(
        aggregated_outputs[recommended_pathway],
        3
    )

    # -------------------------------------------------
    # Find winning rule
    # -------------------------------------------------

    winning_rules = [

        rule

        for rule in activated_rules

        if rule["pathway"] == recommended_pathway
        and rule["strength"] == confidence

    ]

    if winning_rules:

        winning_rule = winning_rules[0]

    else:

        winning_rule = None

    # -------------------------------------------------
    # Return final recommendation
    # -------------------------------------------------

    return {

        "recommended_pathway": recommended_pathway,

        "confidence": confidence,

        "winning_rule":
            winning_rule["id"] if winning_rule else None,

        "reason":
            winning_rule["reason"] if winning_rule else "No rule fired.",

        "activated_rules": len(activated_rules),

        "aggregated_outputs": aggregated_outputs

    }