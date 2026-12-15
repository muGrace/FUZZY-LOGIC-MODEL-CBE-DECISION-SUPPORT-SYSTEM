from fuzzy_engine.recommender import HierarchicalFuzzyRecommender
from fuzzy_engine.database_service import DatabaseService

# ----------------------------------------------------
# Initialize Components
# ----------------------------------------------------

recommender = HierarchicalFuzzyRecommender()
database = DatabaseService()

# ----------------------------------------------------
# Sample Learner
# ----------------------------------------------------

riasec_scores = {
    "Realistic": 82,
    "Investigative": 88,
    "Artistic": 42,
    "Social": 56,
    "Enterprising": 48,
    "Conventional": 70
}

subject_scores = {

    "Mathematics": [72, 78, 86],
    "Integrated Science": [74, 80, 88],
    "Computer Studies": [76, 82, 90],
    "Pre-Technical Studies": [70, 76, 84],

    "English": [65, 68, 72],
    "Kiswahili": [66, 69, 73],
    "Social Studies": [64, 67, 71],

    "Creative Arts": [58, 60, 64],
    "Physical Education and Sports": [62, 65, 68]

}

# ----------------------------------------------------
# Run Recommender
# ----------------------------------------------------

result = recommender.recommend(
    learner_id="LRN001",
    riasec_scores=riasec_scores,
    subject_scores=subject_scores
)

print("\n========== FINAL RECOMMENDATION ==========\n")

print("Learner ID :", result.learner_id)
print("Pathway    :", result.pathway)
print("Track      :", result.track)
print("Confidence :", result.overall_confidence)
print("Explanation:", result.explanation)

# ----------------------------------------------------
# Save to SQLite
# ----------------------------------------------------

record_id = database.save_recommendation(
    recommendation=result.to_dict(),
    riasec_scores=riasec_scores
)

print("\nSaved Successfully")
print("Record ID :", record_id)

# ----------------------------------------------------
# Read Back
# ----------------------------------------------------

record = database.get_recommendation(record_id)

print("\n========== DATABASE ==========\n")

print(record)