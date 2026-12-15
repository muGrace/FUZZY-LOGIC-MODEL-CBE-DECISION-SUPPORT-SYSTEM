"""
membership_functions.py
--------------------------------------------------
Trapezoidal Membership Functions

Implements fuzzification for the CBC Fuzzy
Recommendation System.

Author: Thesis Experiment
"""

from typing import Dict

# ==========================================================
# Membership Function Parameters
# ==========================================================

LOW = (0, 0, 40, 55)

MEDIUM = (45, 55, 65, 75)

HIGH = (65, 80, 100, 100)


# ==========================================================
# Fuzzy Input Variables
# ==========================================================

FUZZY_INPUTS = [

    "Realistic",

    "Investigative",

    "Artistic",

    "Social",

    "Enterprising",

    "Conventional",

    "STEM_Performance",

    "Social_Performance",

    "Arts_Performance"

]


# ==========================================================
# Trapezoidal Membership Function
# ==========================================================

def trapezoidal(x: float, a: float, b: float, c: float, d: float) -> float:
    """
    Trapezoidal Membership Function

    Returns a membership degree between 0 and 1.
    """

    x = float(x)

    if x < a or x > d:
        return 0.0

    elif a <= x <= b:

        if b == a:
            return 1.0

        return float((x - a) / (b - a))

    elif b < x <= c:
        return 1.0

    elif c < x <= d:

        if d == c:
            return 1.0

        return float((d - x) / (d - c))

    else:
        return 0.0


# ==========================================================
# Fuzzify One Variable
# ==========================================================

def fuzzify(value: float) -> Dict[str, float]:
    """
    Convert one crisp value into
    Low, Medium and High memberships.
    """

    return {

        "Low":
            float(round(trapezoidal(value, *LOW), 3)),

        "Medium":
            float(round(trapezoidal(value, *MEDIUM), 3)),

        "High":
            float(round(trapezoidal(value, *HIGH), 3))

    }


# ==========================================================
# Fuzzify Entire Learner Profile
# ==========================================================

def fuzzify_profile(profile) -> Dict:
    """
    Fuzzify all variables required by the
    inference engine.
    """

    fuzzy_profile = {}

    for variable in FUZZY_INPUTS:

        fuzzy_profile[variable] = fuzzify(
            float(profile[variable])
        )

    return fuzzy_profile
