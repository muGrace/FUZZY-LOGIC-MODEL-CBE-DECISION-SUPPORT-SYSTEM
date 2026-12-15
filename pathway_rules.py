"""
pathway_rules.py
--------------------------------------------------
Tier 1 Fuzzy Rule Base

Determines the most appropriate Senior School
Pathway using RIASEC interests and pathway
academic performance.

Outputs:
    STEM
    Social Sciences
    Arts & Sports Science
"""

from typing import List, Dict


def evaluate_pathway_rules(fuzzy_profile: Dict) -> List[Dict]:
    """
    Evaluate all Tier 1 fuzzy pathway rules.

    Returns
    -------
    List of activated rules with their firing strengths.
    """

    activated_rules = []

    rules = [

        # ==========================================================
        # STEM PATHWAY
        # ==========================================================

        {
            "id": "R1",
            "pathway": "STEM",
            "reason": "High Realistic AND High STEM Performance",
            "strength": min(
                fuzzy_profile["Realistic"]["High"],
                fuzzy_profile["STEM_Performance"]["High"]
            )
        },

        {
            "id": "R2",
            "pathway": "STEM",
            "reason": "High Investigative AND High STEM Performance",
            "strength": min(
                fuzzy_profile["Investigative"]["High"],
                fuzzy_profile["STEM_Performance"]["High"]
            )
        },

        {
            "id": "R3",
            "pathway": "STEM",
            "reason": "High Realistic AND Medium STEM Performance",
            "strength": min(
                fuzzy_profile["Realistic"]["High"],
                fuzzy_profile["STEM_Performance"]["Medium"]
            )
        },

        {
            "id": "R4",
            "pathway": "STEM",
            "reason": "High Investigative AND Medium STEM Performance",
            "strength": min(
                fuzzy_profile["Investigative"]["High"],
                fuzzy_profile["STEM_Performance"]["Medium"]
            )
        },

        # ==========================================================
        # SOCIAL SCIENCES
        # ==========================================================

        {
            "id": "R5",
            "pathway": "Social Sciences",
            "reason": "High Social AND High Social Performance",
            "strength": min(
                fuzzy_profile["Social"]["High"],
                fuzzy_profile["Social_Performance"]["High"]
            )
        },

        {
            "id": "R6",
            "pathway": "Social Sciences",
            "reason": "High Enterprising AND High Social Performance",
            "strength": min(
                fuzzy_profile["Enterprising"]["High"],
                fuzzy_profile["Social_Performance"]["High"]
            )
        },

        {
            "id": "R7",
            "pathway": "Social Sciences",
            "reason": "High Conventional AND High Social Performance",
            "strength": min(
                fuzzy_profile["Conventional"]["High"],
                fuzzy_profile["Social_Performance"]["High"]
            )
        },

        {
            "id": "R8",
            "pathway": "Social Sciences",
            "reason": "High Social AND Medium Social Performance",
            "strength": min(
                fuzzy_profile["Social"]["High"],
                fuzzy_profile["Social_Performance"]["Medium"]
            )
        },

        
        # ARTS & SPORTS SCIENCE
        

        {
            "id": "R9",
            "pathway": "Arts & Sports Science",
            "reason": "High Artistic AND High Arts Performance",
            "strength": min(
                fuzzy_profile["Artistic"]["High"],
                fuzzy_profile["Arts_Performance"]["High"]
            )
        },

        {
            "id": "R10",
            "pathway": "Arts & Sports Science",
            "reason": "High Artistic AND Medium Arts Performance",
            "strength": min(
                fuzzy_profile["Artistic"]["High"],
                fuzzy_profile["Arts_Performance"]["Medium"]
            )
        },

        {
            "id": "R11",
            "pathway": "Arts & Sports Science",
            "reason": "High Artistic AND High Social Performance",
            "strength": min(
                fuzzy_profile["Artistic"]["High"],
                fuzzy_profile["Social_Performance"]["High"]
            )
        },

        {
            "id": "R12",
            "pathway": "Arts & Sports Science",
            "reason": "High Artistic AND Medium Social Performance",
            "strength": min(
                fuzzy_profile["Artistic"]["High"],
                fuzzy_profile["Social_Performance"]["Medium"]
            )
        }

    ]

    # Keep only activated rules
    for rule in rules:
        if rule["strength"] > 0:
            activated_rules.append(rule)

    return activated_rules