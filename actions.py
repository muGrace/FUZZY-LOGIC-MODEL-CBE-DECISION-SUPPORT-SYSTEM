"""RASA custom actions for the upgraded RIASEC questionnaire chatbot."""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Text

from rasa_sdk import Action, Tracker
from rasa_sdk.events import AllSlotsReset, EventType, SlotSet
from rasa_sdk.executor import CollectingDispatcher
from rasa_sdk.forms import FormValidationAction
from rasa_sdk.types import DomainDict

from fuzzy_engine.recommender import HierarchicalFuzzyRecommender
from fuzzy_engine.database_service import DatabaseService

LOGGER = logging.getLogger(__name__)

SUBJECT_SLOT_TO_ENGINE = {
    "mathematics": "Mathematics",
    "integrated_science": "Integrated Science",
    "computer_studies": "Computer Studies",
    "pretechnical_studies": "Pre-Technical Studies",
    "english": "English",
    "kiswahili": "Kiswahili",
    "social_studies": "Social Studies",
    "creative_arts": "Creative Arts",
    "physical_education_sports": "Physical Education and Sports",
}

RIASEC_QUESTION_GROUPS = {
    "Realistic": ["q1", "q2", "q3", "q4", "q5"],
    "Investigative": ["q6", "q7", "q8", "q9", "q10"],
    "Artistic": ["q11", "q12", "q13", "q14", "q15"],
    "Social": ["q16", "q17", "q18", "q19", "q20"],
    "Enterprising": ["q21", "q22", "q23", "q24", "q25"],
    "Conventional": ["q26", "q27", "q28", "q29", "q30"],
}

ACADEMIC_SLOTS = [
    f"{subject}_g{grade}"
    for grade in (7, 8, 9)
    for subject in SUBJECT_SLOT_TO_ENGINE
]

QUESTION_SLOTS = [
    question
    for questions in RIASEC_QUESTION_GROUPS.values()
    for question in questions
]


def _to_float(value: Any) -> Optional[float]:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


class ValidateAssessmentForm(FormValidationAction):
    def name(self) -> Text:
        return "validate_assessment_form"

    async def required_slots(
        self,
        domain_slots: List[Text],
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: DomainDict,
    ) -> List[Text]:
        return domain_slots

    async def validate_learner_id(
        self,
        slot_value: Any,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: DomainDict,
    ) -> Dict[Text, Any]:
        learner_id = str(slot_value or "").strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{2,40}", learner_id):
            dispatcher.utter_message(response="utter_invalid_learner_id")
            return {"learner_id": None}
        return {"learner_id": learner_id}

    async def _validate_academic(
        self,
        slot_name: Text,
        slot_value: Any,
        dispatcher: CollectingDispatcher,
    ) -> Dict[Text, Any]:
        value = _to_float(slot_value)
        if value is None or not 0 <= value <= 100:
            dispatcher.utter_message(response="utter_invalid_score")
            return {slot_name: None}
        return {slot_name: round(value, 2)}

    async def _validate_likert(
        self,
        slot_name: Text,
        slot_value: Any,
        dispatcher: CollectingDispatcher,
    ) -> Dict[Text, Any]:
        value = _to_float(slot_value)
        if value is None or not value.is_integer() or not 1 <= value <= 5:
            dispatcher.utter_message(response="utter_invalid_likert")
            return {slot_name: None}
        return {slot_name: int(value)}


def _make_academic_validator(slot_name: str):
    async def validator(self, slot_value, dispatcher, tracker, domain):
        return await self._validate_academic(slot_name, slot_value, dispatcher)
    validator.__name__ = f"validate_{slot_name}"
    return validator


def _make_likert_validator(slot_name: str):
    async def validator(self, slot_value, dispatcher, tracker, domain):
        return await self._validate_likert(slot_name, slot_value, dispatcher)
    validator.__name__ = f"validate_{slot_name}"
    return validator


for _slot in ACADEMIC_SLOTS:
    setattr(ValidateAssessmentForm, f"validate_{_slot}", _make_academic_validator(_slot))

for _slot in QUESTION_SLOTS:
    setattr(ValidateAssessmentForm, f"validate_{_slot}", _make_likert_validator(_slot))


class ActionGenerateRecommendation(Action):
    def name(self) -> Text:
        return "action_generate_recommendation"

    @staticmethod
    def _calculate_riasec(tracker: Tracker) -> Dict[str, float]:
        """
        Convert five Likert responses per dimension to a 0-100 score.

        Minimum sum = 5, maximum sum = 25:
            normalized score = ((sum - 5) / 20) * 100
        """
        scores: Dict[str, float] = {}
        for dimension, slots in RIASEC_QUESTION_GROUPS.items():
            responses = [float(tracker.get_slot(slot)) for slot in slots]
            total = sum(responses)
            scores[dimension] = round(((total - 5.0) / 20.0) * 100.0, 2)
        return scores

    @staticmethod
    def _build_subject_scores(tracker: Tracker) -> Dict[str, Dict[str, float]]:
        subject_scores: Dict[str, Dict[str, float]] = {}
        for slot_prefix, engine_name in SUBJECT_SLOT_TO_ENGINE.items():
            subject_scores[engine_name] = {
                "grade_7": float(tracker.get_slot(f"{slot_prefix}_g7")),
                "grade_8": float(tracker.get_slot(f"{slot_prefix}_g8")),
                "grade_9": float(tracker.get_slot(f"{slot_prefix}_g9")),
            }
        return subject_scores

    def run(
        self,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: DomainDict,
    ) -> List[EventType]:
        learner_id = str(tracker.get_slot("learner_id") or "").strip()
        required = ["learner_id"] + ACADEMIC_SLOTS + QUESTION_SLOTS
        missing = [slot for slot in required if tracker.get_slot(slot) in (None, "")]

        if missing:
            dispatcher.utter_message(
                text="The recommendation cannot be generated because some assessment values are missing."
            )
            return []

        try:
            riasec_scores = self._calculate_riasec(tracker)
            subject_scores = self._build_subject_scores(tracker)

            recommender = HierarchicalFuzzyRecommender()
            result = recommender.recommend(
                riasec_scores=riasec_scores,
                subject_scores=subject_scores,
                learner_id=learner_id,
            )
            result_dict = result.to_dict()

            database = DatabaseService()
            record_id = database.save_recommendation(
                recommendation=result_dict,
                riasec_scores=riasec_scores,
            )

            pathway = result.pathway or "Not determined"
            track = result.track or "Not determined"

            dispatcher.utter_message(
                text=(
                    " PATHWAY RECOMMENDATION \n\n"
                    f"Learner ID: {learner_id}\n"
                    f"Recommended Pathway: {pathway}\n"
                    f"Recommended Track: {track}\n"
                    f"Pathway Confidence: {result.pathway_confidence:.2f}\n"
                    f"Track Confidence: {result.track_confidence:.2f}\n"
                    f"Overall Confidence: {result.overall_confidence:.2f}\n\n"
                    "Calculated RIASEC Profile (0-100):\n"
                    f"Realistic: {riasec_scores['Realistic']:.2f}\n"
                    f"Investigative: {riasec_scores['Investigative']:.2f}\n"
                    f"Artistic: {riasec_scores['Artistic']:.2f}\n"
                    f"Social: {riasec_scores['Social']:.2f}\n"
                    f"Enterprising: {riasec_scores['Enterprising']:.2f}\n"
                    f"Conventional: {riasec_scores['Conventional']:.2f}\n\n"
                    f"Explanation:\n{result.explanation}\n\n"
                    f"Database Record ID: {record_id}"
                )
            )

            return [
                SlotSet("realistic", riasec_scores["Realistic"]),
                SlotSet("investigative", riasec_scores["Investigative"]),
                SlotSet("artistic", riasec_scores["Artistic"]),
                SlotSet("social", riasec_scores["Social"]),
                SlotSet("enterprising", riasec_scores["Enterprising"]),
                SlotSet("conventional", riasec_scores["Conventional"]),
                SlotSet("recommended_pathway", pathway),
                SlotSet("recommended_track", track),
                SlotSet("pathway_confidence", result.pathway_confidence),
                SlotSet("track_confidence", result.track_confidence),
                SlotSet("overall_confidence", result.overall_confidence),
                SlotSet("recommendation_explanation", result.explanation),
                SlotSet("database_record_id", record_id),
            ]

        except Exception as exc:
            LOGGER.exception("Recommendation generation failed.")
            dispatcher.utter_message(
                text=f"I could not generate the recommendation because an internal error occurred: {exc}"
            )
            return []


class ActionResetAssessment(Action):
    def name(self) -> Text:
        return "action_reset_assessment"

    def run(
        self,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: DomainDict,
    ) -> List[EventType]:
        return [AllSlotsReset()]
