"""
rule_statistics.py
--------------------------------------------------
Utilities for collecting rule activation statistics.
"""

from collections import Counter


class RuleStatistics:

    def __init__(self):
        self.counter = Counter()

    def update(self, activated_rules):
        """
        Count activated rules.
        """

        for rule in activated_rules:
            self.counter[rule["id"]] += 1

    def frequencies(self):
        """
        Return dictionary of rule frequencies.
        """

        return dict(self.counter)

    def total_activations(self):
        return sum(self.counter.values())