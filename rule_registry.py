"""
rule_registry.py
--------------------------------------------------
Central registry of all fuzzy rules.

Used during evaluation to compute
rule coverage and rule activation frequency.
"""

# ==========================================================
# Pathway Rules
# ==========================================================

PATHWAY_RULES = [
    "R1",
    "R2",
    "R3",
    "R4",
    "R5",
    "R6",
    "R7",
    "R8",
    "R9",
    "R10",
    "R11",
    "R12"
]

# ==========================================================
# Track Rules
# ==========================================================

TRACK_RULES = [
    "T1",
    "T2",
    "T3",
    "T4",
    "T5",
    "T6",
    "T7",
    "T8",
    "T9",
    "T10",
    "T11",
    "T12",
    "T13",
    "T14",
    "T15",
    "T16",
    "T17",
    "T18",
    "T19",
    "T20",
    "T21",
    "T22",
    "T23",
    "T24"
]

# ==========================================================
# Combined Rule Set
# ==========================================================

ALL_RULES = PATHWAY_RULES + TRACK_RULES

TOTAL_RULES = len(ALL_RULES)