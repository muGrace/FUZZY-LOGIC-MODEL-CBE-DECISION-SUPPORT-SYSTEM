"""
database_service.py
=========================================================
SQLite persistence service for the Hierarchical Mamdani
Fuzzy Academic Recommender System.

Compatible with Python 3.11 and designed to store outputs
returned by recommender.py.

Main responsibilities:
    - Create the SQLite database automatically
    - Create the recommendations table
    - Save learner recommendations
    - Retrieve one learner's recommendation history
    - Retrieve recent recommendations
    - Count stored recommendations
    - Delete/reset a learner's stored records when required
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional


DEFAULT_DB_PATH = Path(__file__).resolve().parent / "recommender.db"


class DatabaseService:
    """Manage SQLite storage for learner recommendations."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_database()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize_database(self) -> None:
        """Create the recommendations table and indexes."""

        create_table_sql = """
        CREATE TABLE IF NOT EXISTS recommendations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            learner_id TEXT,
            assessment_date TEXT NOT NULL,

            realistic REAL NOT NULL,
            investigative REAL NOT NULL,
            artistic REAL NOT NULL,
            social REAL NOT NULL,
            enterprising REAL NOT NULL,
            conventional REAL NOT NULL,

            stem_performance REAL NOT NULL,
            social_performance REAL NOT NULL,
            arts_performance REAL NOT NULL,

            recommended_pathway TEXT,
            recommended_track TEXT,

            pathway_confidence REAL NOT NULL,
            track_confidence REAL NOT NULL,
            overall_confidence REAL NOT NULL,

            pathway_winning_rule TEXT,
            track_winning_rule TEXT,

            pathway_reason TEXT NOT NULL,
            track_reason TEXT NOT NULL,
            explanation TEXT NOT NULL,

            weighted_subject_scores_json TEXT NOT NULL,
            fuzzy_profile_json TEXT NOT NULL,
            pathway_activated_rules_json TEXT NOT NULL,
            track_activated_rules_json TEXT NOT NULL,
            pathway_aggregated_outputs_json TEXT NOT NULL,
            track_aggregated_outputs_json TEXT NOT NULL
        )
        """

        create_learner_index_sql = """
        CREATE INDEX IF NOT EXISTS idx_recommendations_learner_id
        ON recommendations (learner_id)
        """

        create_date_index_sql = """
        CREATE INDEX IF NOT EXISTS idx_recommendations_assessment_date
        ON recommendations (assessment_date)
        """

        with self._connection() as connection:
            connection.execute(create_table_sql)
            connection.execute(create_learner_index_sql)
            connection.execute(create_date_index_sql)

    def save_recommendation(
        self,
        recommendation: Mapping[str, Any],
        riasec_scores: Mapping[str, float],
        assessment_date: Optional[str] = None,
    ) -> int:
        """
        Save one complete recommendation.

        Parameters
        ----------
        recommendation:
            Dictionary returned by RecommendationResult.to_dict().

        riasec_scores:
            Original six crisp RIASEC values.

        assessment_date:
            Optional ISO-8601 timestamp. If omitted, the current UTC
            timestamp is used.

        Returns
        -------
        int
            Database row ID of the inserted recommendation.
        """

        self._validate_riasec_scores(riasec_scores)
        self._validate_recommendation(recommendation)

        timestamp = assessment_date or datetime.now(
            timezone.utc
        ).isoformat(timespec="seconds")

        pathway_performance = recommendation["pathway_performance"]

        insert_sql = """
        INSERT INTO recommendations (
            learner_id,
            assessment_date,

            realistic,
            investigative,
            artistic,
            social,
            enterprising,
            conventional,

            stem_performance,
            social_performance,
            arts_performance,

            recommended_pathway,
            recommended_track,

            pathway_confidence,
            track_confidence,
            overall_confidence,

            pathway_winning_rule,
            track_winning_rule,

            pathway_reason,
            track_reason,
            explanation,

            weighted_subject_scores_json,
            fuzzy_profile_json,
            pathway_activated_rules_json,
            track_activated_rules_json,
            pathway_aggregated_outputs_json,
            track_aggregated_outputs_json
        )
        VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?
        )
        """

        values = (
            recommendation.get("learner_id"),
            timestamp,

            float(riasec_scores["Realistic"]),
            float(riasec_scores["Investigative"]),
            float(riasec_scores["Artistic"]),
            float(riasec_scores["Social"]),
            float(riasec_scores["Enterprising"]),
            float(riasec_scores["Conventional"]),

            float(pathway_performance["STEM_Performance"]),
            float(pathway_performance["Social_Performance"]),
            float(pathway_performance["Arts_Performance"]),

            recommendation.get("pathway"),
            recommendation.get("track"),

            float(recommendation["pathway_confidence"]),
            float(recommendation["track_confidence"]),
            float(recommendation["overall_confidence"]),

            recommendation.get("pathway_winning_rule"),
            recommendation.get("track_winning_rule"),

            str(recommendation["pathway_reason"]),
            str(recommendation["track_reason"]),
            str(recommendation["explanation"]),

            self._to_json(recommendation["weighted_subject_scores"]),
            self._to_json(recommendation["fuzzy_profile"]),
            self._to_json(recommendation["pathway_activated_rules"]),
            self._to_json(recommendation["track_activated_rules"]),
            self._to_json(recommendation["pathway_aggregated_outputs"]),
            self._to_json(recommendation["track_aggregated_outputs"]),
        )

        with self._connection() as connection:
            cursor = connection.execute(insert_sql, values)
            return int(cursor.lastrowid)

    def get_recommendation(self, record_id: int) -> Optional[Dict[str, Any]]:
        """Retrieve one stored recommendation using its row ID."""

        sql = """
        SELECT *
        FROM recommendations
        WHERE id = ?
        """

        with self._connection() as connection:
            row = connection.execute(sql, (record_id,)).fetchone()

        return self._row_to_dict(row) if row else None

    def get_learner_history(
        self,
        learner_id: str,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """Retrieve a learner's recommendation history."""

        if not learner_id.strip():
            raise ValueError("learner_id cannot be empty.")

        if limit <= 0:
            raise ValueError("limit must be greater than zero.")

        sql = """
        SELECT *
        FROM recommendations
        WHERE learner_id = ?
        ORDER BY assessment_date DESC, id DESC
        LIMIT ?
        """

        with self._connection() as connection:
            rows = connection.execute(
                sql,
                (learner_id.strip(), limit),
            ).fetchall()

        return [self._row_to_dict(row) for row in rows]

    def get_recent_recommendations(
        self,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """Retrieve the most recently stored recommendations."""

        if limit <= 0:
            raise ValueError("limit must be greater than zero.")

        sql = """
        SELECT *
        FROM recommendations
        ORDER BY assessment_date DESC, id DESC
        LIMIT ?
        """

        with self._connection() as connection:
            rows = connection.execute(sql, (limit,)).fetchall()

        return [self._row_to_dict(row) for row in rows]

    def count_recommendations(self) -> int:
        """Return the total number of stored recommendations."""

        sql = "SELECT COUNT(*) AS total FROM recommendations"

        with self._connection() as connection:
            row = connection.execute(sql).fetchone()

        return int(row["total"])

    def delete_learner_history(self, learner_id: str) -> int:
        """
        Delete all persisted records belonging to one learner.

        This is separate from resetting RASA conversation slots.
        Use it only when the user explicitly requests deletion.
        """

        if not learner_id.strip():
            raise ValueError("learner_id cannot be empty.")

        sql = """
        DELETE FROM recommendations
        WHERE learner_id = ?
        """

        with self._connection() as connection:
            cursor = connection.execute(sql, (learner_id.strip(),))
            return int(cursor.rowcount)

    def delete_recommendation(self, record_id: int) -> bool:
        """Delete one recommendation record."""

        sql = """
        DELETE FROM recommendations
        WHERE id = ?
        """

        with self._connection() as connection:
            cursor = connection.execute(sql, (record_id,))
            return cursor.rowcount > 0

    @staticmethod
    def _validate_riasec_scores(
        riasec_scores: Mapping[str, float],
    ) -> None:
        required = (
            "Realistic",
            "Investigative",
            "Artistic",
            "Social",
            "Enterprising",
            "Conventional",
        )

        missing = [key for key in required if key not in riasec_scores]
        if missing:
            raise ValueError(
                "Missing RIASEC scores for: " + ", ".join(missing)
            )

        for key in required:
            value = float(riasec_scores[key])
            if not 0.0 <= value <= 100.0:
                raise ValueError(
                    f"{key} score must be between 0 and 100."
                )

    @staticmethod
    def _validate_recommendation(
        recommendation: Mapping[str, Any],
    ) -> None:
        required = (
            "pathway_performance",
            "pathway_confidence",
            "track_confidence",
            "overall_confidence",
            "pathway_reason",
            "track_reason",
            "explanation",
            "weighted_subject_scores",
            "fuzzy_profile",
            "pathway_activated_rules",
            "track_activated_rules",
            "pathway_aggregated_outputs",
            "track_aggregated_outputs",
        )

        missing = [key for key in required if key not in recommendation]
        if missing:
            raise ValueError(
                "Recommendation is missing fields: "
                + ", ".join(missing)
            )

        required_performance = (
            "STEM_Performance",
            "Social_Performance",
            "Arts_Performance",
        )

        pathway_performance = recommendation["pathway_performance"]
        performance_missing = [
            key
            for key in required_performance
            if key not in pathway_performance
        ]

        if performance_missing:
            raise ValueError(
                "Pathway performance is missing: "
                + ", ".join(performance_missing)
            )

    @staticmethod
    def _to_json(value: Any) -> str:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
        )

    @staticmethod
    def _from_json(value: Optional[str]) -> Any:
        if value is None:
            return None
        return json.loads(value)

    def _row_to_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        result = dict(row)

        json_fields = (
            "weighted_subject_scores_json",
            "fuzzy_profile_json",
            "pathway_activated_rules_json",
            "track_activated_rules_json",
            "pathway_aggregated_outputs_json",
            "track_aggregated_outputs_json",
        )

        for field in json_fields:
            result[field.removesuffix("_json")] = self._from_json(
                result.pop(field)
            )

        return result


if __name__ == "__main__":
    # Basic database smoke test.
    service = DatabaseService()
    print(f"Database ready: {service.db_path}")
    print(
        "Stored recommendations:",
        service.count_recommendations(),
    )