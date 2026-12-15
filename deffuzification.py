"""
defuzzification.py
--------------------------------------------------
Height Defuzzification Method

Converts aggregated fuzzy pathway strengths into
a final crisp pathway recommendation.
"""


def height_defuzzification(aggregated_outputs):
    """
    Implements the Height (Maximum Membership)
    Defuzzification Method.

    Parameters
    ----------
    aggregated_outputs : dict

    Returns
    -------
    dict
    """

    best_pathway = max(
        aggregated_outputs,
        key=aggregated_outputs.get
    )

    confidence = round(
        aggregated_outputs[best_pathway],
        3
    )

    return {
        "recommended_pathway": best_pathway,
        "confidence": confidence,
        "aggregated_outputs": aggregated_outputs
    }