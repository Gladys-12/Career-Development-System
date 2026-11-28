from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
from datetime import date, timedelta

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split


TRAIT_LABELS = ["Realistic", "Investigative", "Artistic", "Social", "Enterprising", "Conventional"]


@dataclass
class PsychometricModel:
    classifier: RandomForestClassifier
    metrics: Dict[str, float]


def load_training_dataframe() -> pd.DataFrame:
    dataset_path = Path(__file__).resolve().parent / "data" / "psychometric_training.csv"
    return pd.read_csv(dataset_path)


def train_psychometric_model() -> PsychometricModel:
    """
    Train a RandomForest model on a bundled RIASEC-style dataset.

    This is still project-sized, but much stronger and more realistic than the
    old 6-row placeholder model.
    """
    df = load_training_dataframe()
    X = df[TRAIT_LABELS].to_numpy(dtype=float)
    y = df["label"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    clf = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        max_depth=8,
        min_samples_leaf=1,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    metrics = {
        "accuracy": round(float(accuracy), 3),
        "precision": round(float(precision), 3),
        "recall": round(float(recall), 3),
        "f1_score": round(float(f1), 3),
        "training_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
    }
    return PsychometricModel(classifier=clf, metrics=metrics)


PSY_MODEL = train_psychometric_model()


def resource(label: str, url: str) -> Dict[str, str]:
    return {"label": label, "url": url}


def scores_to_trait_profile(scores: Dict[str, float]) -> Dict[str, float]:
    """
    Normalize raw RIASEC-like scores to a 0–1 trait profile.
    Missing traits default to 0.
    """
    ordered_scores = [scores.get(label, 0.0) for label in TRAIT_LABELS]
    total = sum(ordered_scores) or 1.0
    return {label: round(val / total, 3) for label, val in zip(TRAIT_LABELS, ordered_scores)}


def predict_primary_trait(scores: Dict[str, float]) -> str:
    """
    Use the Decision Tree to map quiz scores to a primary trait label.
    """
    vec = np.array([[scores.get(label, 0.0) for label in TRAIT_LABELS]])
    return str(PSY_MODEL.classifier.predict(vec)[0])


def predict_trait_confidence(scores: Dict[str, float]) -> float:
    """
    Return the model confidence for the predicted primary trait.
    """
    vec = np.array([[scores.get(label, 0.0) for label in TRAIT_LABELS]])
    probabilities = PSY_MODEL.classifier.predict_proba(vec)[0]
    return round(float(np.max(probabilities)), 3)


def get_model_metrics() -> Dict[str, float]:
    return PSY_MODEL.metrics


def trait_to_careers(primary_trait: str) -> list[str]:
    """
    Map a primary trait to a small set of simple, age-friendly career ideas.
    These are deliberately broad examples, not prescriptions.
    """
    mapping = {
        "Realistic": [
            "engineer or technician",
            "mechanic or robotics builder",
            "lab or workshop assistant",
        ],
        "Investigative": [
            "scientist or researcher",
            "data or computer specialist",
            "doctor or environmental scientist",
        ],
        "Artistic": [
            "designer or animator",
            "writer or content creator",
            "musician or visual artist",
        ],
        "Social": [
            "teacher or mentor",
            "counsellor or support worker",
            "community organiser or coach",
        ],
        "Enterprising": [
            "entrepreneur or start‑up founder",
            "sales or marketing specialist",
            "project or product manager",
        ],
        "Conventional": [
            "accountant or finance specialist",
            "operations or logistics planner",
            "administrative or data specialist",
        ],
    }
    return mapping.get(primary_trait, [])


def compute_peer_benchmark(
    users_skill_rows: List[Tuple[int, int, Dict[str, float]]],
    current_user_id: int,
    n_clusters: int = 3,
) -> Dict:
    """
    Run KMeans clustering on skills + age_group and compute:
    - current user's cluster average per skill
    - user vs cluster averages for bar chart

    users_skill_rows: list of (user_id, age_group_code, {skill_name: level})
    """
    if not users_skill_rows:
        return {
            "cluster_stats": {},
            "user_stats": {},
            "skill_names": [],
            "cluster_name": "Not enough data",
            "top_gap_skill": None,
            "top_strength_skill": None,
        }

    # Build a unified skill vector space
    all_skill_names = sorted(
        {skill for _, _, skills in users_skill_rows for skill in skills.keys()}
    )
    if not all_skill_names:
        return {
            "cluster_stats": {},
            "user_stats": {},
            "skill_names": [],
            "cluster_name": "Not enough data",
            "top_gap_skill": None,
            "top_strength_skill": None,
        }

    def row_to_vec(row):
        user_id, age_code, skills = row
        # basic age code as additional feature (junior=0, teen=1, adult=2)
        base = [skills.get(name, 0.0) for name in all_skill_names]
        base.append(float(age_code))
        return user_id, np.array(base, dtype=float)

    vectors = []
    user_ids = []
    for row in users_skill_rows:
        uid, vec = row_to_vec(row)
        user_ids.append(uid)
        vectors.append(vec)

    X = np.vstack(vectors)

    # Limit clusters to number of samples
    k = min(n_clusters, len(X))
    kmeans = KMeans(n_clusters=k, random_state=42, n_init="auto")
    labels = kmeans.fit_predict(X)

    df = pd.DataFrame(X, columns=all_skill_names + ["age_code"])
    df["user_id"] = user_ids
    df["cluster"] = labels

    # Find current user's cluster
    current_row = df[df["user_id"] == current_user_id].iloc[0]
    cluster_id = int(current_row["cluster"])

    cluster_df = df[df["cluster"] == cluster_id]

    # Compute averages per skill for this cluster
    cluster_means = cluster_df[all_skill_names].mean().to_dict()
    user_values = current_row[all_skill_names].to_dict()
    avg_skill_score = float(np.mean(list(user_values.values()) or [0.0]))

    if avg_skill_score < 40:
        cluster_name = "Beginner"
    elif avg_skill_score < 60:
        cluster_name = "Intermediate"
    elif avg_skill_score < 80:
        cluster_name = "Advanced"
    else:
        cluster_name = "Industry-Ready"

    skill_gaps = {
        name: float(cluster_means[name]) - float(user_values[name]) for name in all_skill_names
    }
    top_gap_skill = max(skill_gaps, key=skill_gaps.get) if skill_gaps else None
    top_strength_skill = min(skill_gaps, key=skill_gaps.get) if skill_gaps else None

    return {
        "skill_names": all_skill_names,
        "cluster_stats": cluster_means,
        "user_stats": user_values,
        "cluster_id": cluster_id,
        "cluster_name": cluster_name,
        "top_gap_skill": top_gap_skill,
        "top_strength_skill": top_strength_skill,
    }


def build_adaptive_roadmap(
    trait_profile: Dict[str, float],
    skills: Dict[str, float],
    age_group: str,
    primary_trait: str,
) -> List[Dict]:
    """
    Build age-aware roadmap steps with progression based on current skill level.

    The roadmap is different for junior, teen, and adult users and adjusts
    pacing/content using their average skill readiness and strongest/weakest skills.
    """

    skill_average = float(np.mean(list(skills.values()) or [50.0]))
    strongest_skill = max(skills, key=skills.get) if skills else "Communication"
    weakest_skill = min(skills, key=skills.get) if skills else "Python"

    if skill_average < 45:
        level = "foundation"
    elif skill_average < 70:
        level = "growing"
    else:
        level = "advanced"

    trait_focus_map = {
        "Realistic": "hands-on problem solving",
        "Investigative": "research and analysis",
        "Artistic": "creative expression",
        "Social": "people support and teamwork",
        "Enterprising": "initiative and leadership",
        "Conventional": "planning and organization",
    }
    trait_focus = trait_focus_map.get(primary_trait, "balanced growth")

    roadmap_templates = {
        "junior": [
            (
                "Discover Your Power Zone",
                f"Start with fun activities around {trait_focus}. Try two mini tasks this week and notice which one feels exciting and easy to repeat.",
                "foundation",
                [
                    resource("Fun learning videos", "https://www.youtube.com/results?search_query=kids+career+activities"),
                    resource("Hands-on home projects", "https://www.wikihow.com/Category:Crafts-for-Children"),
                ],
                "Create a one-page 'My favorite activities' board with drawings or labels.",
            ),
            (
                "Boost Your Weakest Skill",
                f"Practice {weakest_skill} with one short challenge, game, or guided activity three times this week so it feels less scary and more natural.",
                "foundation",
                [
                    resource("Beginner practice ideas", "https://www.khanacademy.org/"),
                    resource("Simple challenge activities", "https://scratch.mit.edu/ideas"),
                ],
                f"Finish a tiny {weakest_skill} challenge and explain what you learned.",
            ),
            (
                "Build a Tiny Project",
                f"Create a small project using your strongest skill, {strongest_skill}. It can be a drawing, model, story, chart, or mini coding task you can proudly show someone.",
                "growing",
                [
                    resource("Canva for Kids", "https://www.canva.com/education/students/"),
                    resource("Scratch project ideas", "https://scratch.mit.edu/explore/projects/all"),
                ],
                f"Make a mini project that shows your {strongest_skill} skill in action.",
            ),
            (
                "Team Quest",
                "Work with a friend, sibling, or classmate on a shared activity to strengthen communication, confidence, and problem solving.",
                "growing",
                [
                    resource("Teamwork games", "https://www.weareteachers.com/team-building-games-and-activities/"),
                    resource("Presentation practice tips", "https://kidshealth.org/"),
                ],
                "Complete a 2-person challenge and present your result together.",
            ),
            (
                "Dream Career Explorer",
                f"Explore one age-friendly career connected to {primary_trait}. Watch a video, ask a teacher, or note what skills that career uses in real life.",
                "advanced",
                [
                    resource("Career videos", "https://www.youtube.com/results?search_query=career+videos+for+kids"),
                    resource("Jobs explained", "https://kids.britannica.com/"),
                ],
                "Make a 'future me' poster for one job that looks exciting.",
            ),
        ],
        "teen": [
            (
                "Clarify Your Study Track",
                f"Match your main trait, {primary_trait}, with suitable subjects, clubs, and project types so your academic choices feel intentional.",
                "foundation",
                [
                    resource("Subject guidance", "https://www.khanacademy.org/college-careers-more"),
                    resource("Club and project ideas", "https://www.instructables.com/projects/"),
                ],
                "Create a study-interest map linking subjects, projects, and possible careers.",
            ),
            (
                "Close the Main Skill Gap",
                f"Focus on {weakest_skill} first. Spend 30 to 45 minutes on targeted practice or a guided resource three times this week.",
                "foundation",
                [
                    resource("Khan Academy practice", "https://www.khanacademy.org/"),
                    resource("freeCodeCamp learning", "https://www.freecodecamp.org/"),
                ],
                f"Complete one guided exercise set focused on {weakest_skill}.",
            ),
            (
                "Create a Profile Project",
                f"Build one visible mini project that highlights {strongest_skill}. This can become part of your portfolio, resume, or student showcase.",
                "growing",
                [
                    resource("Project inspiration", "https://www.behance.net/"),
                    resource("GitHub student portfolio ideas", "https://github.com/topics/student-project"),
                ],
                f"Build a portfolio-ready mini project around {strongest_skill}.",
            ),
            (
                "Benchmark and Reflect",
                "Compare your current level with peers, then write down one strength to keep building and one weakness to improve over the next month.",
                "growing",
                [
                    resource("Reflection template ideas", "https://www.notion.so/templates"),
                    resource("Study planning tools", "https://trello.com/templates"),
                ],
                "Write a one-page reflection and next-month improvement plan.",
            ),
            (
                "Career Prep Milestone",
                f"Choose one next-step opportunity linked to {trait_focus}: certification, hackathon, internship prep, competition, or mentorship.",
                "advanced",
                [
                    resource("Coursera student learning", "https://www.coursera.org/"),
                    resource("Internship and opportunity search", "https://www.linkedin.com/jobs/"),
                ],
                "Prepare one application-ready profile item: certificate plan, resume bullet, or project summary.",
            ),
        ],
        "adult": [
            (
                "Role Alignment Review",
                f"Use your {primary_trait} profile to shortlist roles and work environments that better match your natural strengths and decision style.",
                "foundation",
                [
                    resource("Role search", "https://www.linkedin.com/jobs/"),
                    resource("Career role research", "https://www.indeed.com/career-advice"),
                ],
                "Create a target-role comparison sheet with fit notes.",
            ),
            (
                "Priority Upskilling Sprint",
                f"Your weakest area is {weakest_skill}. Start a focused upskilling sprint with structured practice and measurable weekly progress.",
                "foundation",
                [
                    resource("Coursera professional courses", "https://www.coursera.org/"),
                    resource("edX career learning", "https://www.edx.org/"),
                ],
                f"Finish one practical module and produce proof of progress in {weakest_skill}.",
            ),
            (
                "Proof of Capability",
                f"Turn your strongest area, {strongest_skill}, into proof: a portfolio piece, case study, process improvement, or real project outcome.",
                "growing",
                [
                    resource("GitHub portfolio", "https://github.com/"),
                    resource("Case study examples", "https://www.notion.so/templates"),
                ],
                f"Publish or document a case study built around {strongest_skill}.",
            ),
            (
                "Professional Positioning",
                "Update your profile, communication style, and networking approach so your skills and goals are visible to the right people.",
                "growing",
                [
                    resource("LinkedIn profile tips", "https://www.linkedin.com/help/linkedin"),
                    resource("Resume guidance", "https://www.indeed.com/career-advice/resumes-cover-letters"),
                ],
                "Rewrite your headline, summary, and 3 strongest impact bullets.",
            ),
            (
                "Transition or Advancement Plan",
                f"Define your next 30-60-90 day move around {trait_focus}: promotion readiness, job switch, specialization, leadership growth, or career pivot.",
                "advanced",
                [
                    resource("30-60-90 planning guide", "https://www.atlassian.com/blog/productivity/30-60-90-day-plan"),
                    resource("Professional goal tracking", "https://trello.com/templates"),
                ],
                "Write a concrete 30-60-90 day advancement plan with measurable checkpoints.",
            ),
        ],
    }

    templates = roadmap_templates.get(age_group, roadmap_templates["adult"])
    level_rank = {"foundation": 0, "growing": 1, "advanced": 2}
    current_rank = level_rank[level]

    milestones = []
    start_anchor = date.today()
    current_assigned = False

    for index, (title, description, step_level, resources, project_idea) in enumerate(templates, start=1):
        step_rank = level_rank[step_level]
        is_skipped = 1 if current_rank > step_rank else 0
        if is_skipped:
            status = "completed"
        elif not current_assigned and current_rank == step_rank:
            status = "current"
            current_assigned = True
        else:
            status = "upcoming"

        if age_group == "junior":
            duration_days = 7 if step_level == "foundation" else 10
        elif age_group == "teen":
            duration_days = 14 if step_level == "foundation" else 21
        else:
            duration_days = 21 if step_level == "foundation" else 30

        recommended_start = start_anchor
        recommended_end = recommended_start + timedelta(days=duration_days - 1)
        start_anchor = recommended_end + timedelta(days=1)

        if is_skipped:
            final_description = f"{description} You are already past this stage, so this step is marked as completed."
        elif status == "current":
            final_description = f"{description} This is your best next step right now."
        else:
            final_description = f"{description} Keep this as an upcoming milestone after your current focus area."

        milestones.append(
                {
                    "order_index": index,
                    "title": title,
                    "description": final_description,
                    "is_skipped": is_skipped,
                    "status": status,
                    "duration_days": duration_days,
                    "recommended_start": recommended_start.isoformat(),
                    "recommended_end": recommended_end.isoformat(),
                    "resources": resources,
                    "project_idea": project_idea,
                }
            )

    return milestones


def mbti_from_scores(scores: Dict[str, float]) -> str:
    """
    Turn simple MBTI dimension scores into a 4-letter code.

    Expected keys (0–10 scale):
    - EI: higher -> E, lower -> I
    - SN: higher -> S, lower -> N
    - TF: higher -> T, lower -> F
    - JP: higher -> J, lower -> P
    """
    if not scores:
        return ""

    def pick(dim_key: str, high: str, low: str) -> str:
        val = scores.get(dim_key, 5)
        return high if val >= 5 else low

    letters = [
        pick("EI", "E", "I"),
        pick("SN", "S", "N"),
        pick("TF", "T", "F"),
        pick("JP", "J", "P"),
    ]
    return "".join(letters)

