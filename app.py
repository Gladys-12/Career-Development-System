from __future__ import annotations

from datetime import datetime, timedelta
from io import BytesIO
from typing import Dict, Any

from flask import Flask, jsonify, request, session, send_file
from flask_cors import CORS
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

from config import config
from models import (
    SessionLocal,
    init_db,
    User,
    Skill,
    Result,
    Roadmap,
    ChatMessage,
    WeeklyGoal,
    calculate_age_group,
)
from ml import (
    scores_to_trait_profile,
    predict_primary_trait,
    predict_trait_confidence,
    compute_peer_benchmark,
    build_adaptive_roadmap,
    trait_to_careers,
    mbti_from_scores,
    get_model_metrics,
)


def build_chatbot_reply(
    user: User,
    latest_result: Result | None,
    assessment_history: list[Result],
    roadmap: list[Roadmap],
    weekly_goals: list[WeeklyGoal],
    benchmarking: Dict[str, Any],
    message: str,
) -> str:
    text = message.lower().strip()
    primary_trait = predict_primary_trait(latest_result.raw_scores) if latest_result else None
    careers = trait_to_careers(primary_trait) if primary_trait else []
    next_step = next((item for item in roadmap if item.status == "current"), None) or next(
        (item for item in roadmap if item.status == "upcoming"), None
    )
    completed_steps = sum(1 for item in roadmap if item.status == "completed")
    total_steps = len(roadmap)
    gap_skill = benchmarking.get("top_gap_skill")
    strength_skill = benchmarking.get("top_strength_skill")
    cluster_name = benchmarking.get("cluster_name")
    active_goal = next((goal for goal in weekly_goals if not goal.is_completed), None)
    completed_goals = sum(1 for goal in weekly_goals if goal.is_completed)
    current_mbti = (latest_result.raw_scores or {}).get("mbti_type") if latest_result else None

    trend_note = ""
    if len(assessment_history) >= 2:
        prev = assessment_history[-2].trait_profile or {}
        curr = assessment_history[-1].trait_profile or {}
        trait_deltas = {
            key: float(curr.get(key, 0)) - float(prev.get(key, 0))
            for key in set(prev) | set(curr)
        }
        if trait_deltas:
            biggest_change = max(trait_deltas, key=lambda key: abs(trait_deltas[key]))
            delta = trait_deltas[biggest_change]
            direction = "up" if delta > 0 else "down"
            trend_note = (
                f" Compared with your previous assessment, {biggest_change} has moved {direction} by "
                f"{round(abs(delta) * 100)}%."
            )

    if any(word in text for word in ["hello", "hi", "hey"]):
        if primary_trait:
            return (
                f"Hi {user.name}! Your strongest pattern is {primary_trait}. "
                f"You are currently grouped in the {cluster_name} peer band, "
                f"and your next roadmap step is {next_step.title if next_step else 'to review your dashboard milestones'}. "
                f"You have completed {completed_steps} of {total_steps} roadmap steps."
            )
        return f"Hi {user.name}! Complete your assessment and I can suggest career directions, peer insights, and learning steps."

    if any(word in text for word in ["career", "job", "role", "future"]):
        if careers:
            return (
                f"Based on your profile, suitable directions include {', '.join(careers[:3])}. "
                f"Treat these as exploration ideas, then use your roadmap to test what fits you best."
                f"{trend_note}"
            )
        return "I need your assessment results before I can suggest career directions."

    if any(word in text for word in ["roadmap", "learn", "study", "next step", "course", "skill"]):
        if next_step:
            detail = f"Your next recommended step is {next_step.title}: {next_step.description}"
            if gap_skill:
                detail += f" Your biggest growth opportunity versus peers is {gap_skill}."
            if next_step.project_idea:
                detail += f" A strong project idea for this step is: {next_step.project_idea}."
            if next_step.resources:
                first_resource = next_step.resources[0]
                detail += f" A good starting resource is {first_resource.get('label')}."
            return detail
        return "Your roadmap is empty right now. Submit an assessment and I will generate personalized learning milestones."

    if any(word in text for word in ["benchmark", "peer", "compare", "cluster"]):
        if cluster_name:
            response = f"You are currently in the {cluster_name} peer group."
            if strength_skill:
                response += f" Your strongest relative area is {strength_skill}."
            if gap_skill and gap_skill != strength_skill:
                response += f" The clearest area to improve next is {gap_skill}."
            response += f" You have completed {completed_steps} of {total_steps} roadmap steps so far."
            return response
        return "I do not have enough peer data yet to compare your profile."

    if any(word in text for word in ["mbti", "personality", "trait"]):
        if primary_trait and current_mbti:
            return (
                f"Your profile currently points to {primary_trait} as the main RIASEC trait and "
                f"{current_mbti} as your MBTI-style pattern.{trend_note}"
            )
        if primary_trait:
            return f"Your profile currently points to {primary_trait} as your main trait."
        return "I need your assessment results before I can explain your personality pattern."

    if any(word in text for word in ["goal", "streak", "week", "weekly"]):
        if active_goal:
            return (
                f"Your active weekly goal is '{active_goal.title}'. "
                f"You have finished {active_goal.completed_count} of {active_goal.target_count} target actions, "
                f"and your current streak is {active_goal.streak}."
            )
        if completed_goals:
            return f"You do not have an active weekly goal right now, but you have completed {completed_goals} goals recently. Set a new one to keep your streak going."
        return "You do not have a weekly goal yet. Create one from the dashboard to turn your roadmap into a short-term action plan."

    if any(word in text for word in ["progress", "history", "improve", "improvement", "growth"]):
        if total_steps:
            response = f"You have completed {completed_steps} of {total_steps} roadmap steps."
            if trend_note:
                response += trend_note
            if active_goal:
                response += (
                    f" Your active weekly goal is '{active_goal.title}' with "
                    f"{active_goal.completed_count}/{active_goal.target_count} actions completed."
                )
            return response
        return "I need your dashboard data before I can summarize your progress."

    return (
        "I can help with career suggestions, peer benchmarking, roadmap planning, weekly goals, progress history, or your trait profile. "
        "Try asking things like 'What career suits me?', 'What should I learn next?', 'How is my progress?', or 'What is my weekly goal?'."
    )


def build_pdf_report(payload: Dict[str, Any]) -> bytes:
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36,
    )
    styles = getSampleStyleSheet()
    story = []

    def add_heading(text: str):
        story.append(Paragraph(f"<b>{text}</b>", styles["Heading2"]))
        story.append(Spacer(1, 0.12 * inch))

    def add_body(text: str):
        story.append(Paragraph(text, styles["BodyText"]))
        story.append(Spacer(1, 0.1 * inch))

    story.append(Paragraph("<b>Career Development Report</b>", styles["Title"]))
    story.append(Spacer(1, 0.15 * inch))
    add_body(f"Generated on {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}")

    profile = payload["profile"]
    add_heading("Profile Summary")
    profile_data = [
        ["Name", profile["name"]],
        ["Email", profile["email"]],
        ["Age Group", profile["age_group"]],
        ["Primary Trait", payload.get("primary_trait") or "--"],
        ["MBTI Style", payload.get("mbti_type") or "--"],
    ]
    profile_table = Table(profile_data, colWidths=[1.5 * inch, 4.7 * inch])
    profile_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E2E8F0")),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.grey),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(profile_table)
    story.append(Spacer(1, 0.15 * inch))

    add_heading("Psychometric Traits")
    for trait, value in (payload.get("traits") or {}).items():
        add_body(f"{trait}: {round(float(value) * 100)}%")

    add_heading("Peer Benchmarking")
    benchmarking = payload.get("benchmarking") or {}
    add_body(f"Peer Band: {benchmarking.get('cluster_name', '--')}")
    add_body(f"Top Strength: {benchmarking.get('top_strength_skill') or '--'}")
    add_body(f"Top Gap: {benchmarking.get('top_gap_skill') or '--'}")

    add_heading("Roadmap Progress")
    progress = payload.get("roadmap_progress") or {}
    add_body(
        f"Completed {progress.get('completed_steps', 0)} of {progress.get('total_steps', 0)} steps "
        f"({progress.get('progress_percent', 0)}%)"
    )

    add_heading("Adaptive Roadmap")
    roadmap_rows = [["Step", "Status", "Timeline", "Title"]]
    for step in payload.get("roadmap") or []:
        roadmap_rows.append(
            [
                str(step["order_index"]),
                step.get("status", "--"),
                f"{step.get('recommended_start', '--')} to {step.get('recommended_end', '--')}",
                step["title"],
            ]
        )
    roadmap_table = Table(roadmap_rows, colWidths=[0.55 * inch, 1.0 * inch, 2.2 * inch, 2.65 * inch])
    roadmap_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DBEAFE")),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.grey),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(roadmap_table)
    story.append(Spacer(1, 0.15 * inch))

    for step in payload.get("roadmap") or []:
        add_body(
            f"<b>{step['order_index']}. {step['title']}</b><br/>"
            f"Status: {step.get('status', '--')}<br/>"
            f"Duration: {step.get('duration_days', '--')} days<br/>"
            f"{step['description']}<br/>"
            f"Project Idea: {step.get('project_idea') or '--'}"
        )

    add_heading("Weekly Goals")
    weekly_goals = payload.get("weekly_goals") or []
    if weekly_goals:
        for goal in weekly_goals:
            add_body(
                f"{goal['title']} | {goal['completed_count']}/{goal['target_count']} complete | "
                f"Streak: {goal['streak']}"
            )
    else:
        add_body("No weekly goals yet.")

    add_heading("Assessment History")
    history = payload.get("assessment_history") or []
    if history:
        for index, entry in enumerate(history, start=1):
            add_body(
                f"Attempt {index}: {entry['created_at'][:10]} | {entry['test_type']} | "
                f"MBTI: {entry.get('mbti_type') or '--'}"
            )
    else:
        add_body("No previous assessments available.")

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


def extract_resume_text(uploaded_file, pasted_text: str) -> str:
    if pasted_text.strip():
        return pasted_text.strip()

    if not uploaded_file:
        return ""

    filename = (uploaded_file.filename or "").lower()
    if filename.endswith(".txt"):
        return uploaded_file.read().decode("utf-8", errors="replace")

    if filename.endswith(".pdf"):
        reader = PdfReader(uploaded_file.stream)
        parts = []
        for page in reader.pages:
            parts.append(page.extract_text() or "")
        return "\n".join(parts).strip()

    return ""


def analyze_resume_text(
    resume_text: str,
    primary_trait: str | None,
    career_suggestions: list[str],
    roadmap: list[Roadmap],
    skills: dict[str, float],
) -> Dict[str, Any]:
    text = resume_text.lower()

    keyword_map = {
        "Python": ["python", "flask", "django", "pandas", "numpy", "api"],
        "Math": ["mathematics", "statistics", "probability", "calculus", "analysis"],
        "Creativity": ["design", "creative", "content", "figma", "canva", "ui", "ux"],
        "Communication": ["communication", "presentation", "public speaking", "teamwork", "collaboration"],
        "Leadership": ["leadership", "led", "managed", "captain", "organized", "coordinated"],
    }

    matched_skills = []
    missing_skills = []
    for skill_name, keywords in keyword_map.items():
        found = any(keyword in text for keyword in keywords)
        if found:
            matched_skills.append(skill_name)
        elif skills.get(skill_name, 0) < 70:
            missing_skills.append(skill_name)

    roadmap_keywords = []
    for step in roadmap:
        title_words = step.title.lower().split()
        if any(word in text for word in title_words if len(word) > 4):
            roadmap_keywords.append(step.title)

    projects_found = []
    project_terms = ["project", "internship", "certification", "portfolio", "hackathon", "workshop"]
    for term in project_terms:
        if term in text:
            projects_found.append(term)

    fit_score = 40
    fit_score += min(30, len(matched_skills) * 8)
    fit_score += min(20, len(projects_found) * 4)
    fit_score += min(10, len(roadmap_keywords) * 3)
    fit_score = min(100, fit_score)

    strengths = []
    if matched_skills:
        strengths.append(f"Your resume already shows evidence of {', '.join(matched_skills[:4])}.")
    if projects_found:
        strengths.append(
            f"You mention practical experience such as {', '.join(projects_found[:3])}, which improves profile strength."
        )
    if primary_trait:
        strengths.append(f"Your current target profile is aligned around the {primary_trait} trait.")

    gaps = []
    if missing_skills:
        gaps.append(f"The resume does not strongly highlight these improvement areas yet: {', '.join(missing_skills[:4])}.")
    if not projects_found:
        gaps.append("Your resume would be stronger with clearer project, internship, certification, or portfolio evidence.")
    if not roadmap_keywords and roadmap:
        gaps.append("Your resume does not yet reflect your roadmap priorities clearly.")

    recommendations = []
    if roadmap:
        current_step = next((step for step in roadmap if step.status == "current"), roadmap[0])
        recommendations.append(f"Prioritize your current roadmap step: {current_step.title}.")
        if current_step.project_idea:
            recommendations.append(f"Convert this into resume evidence: {current_step.project_idea}")
    if career_suggestions:
        recommendations.append(
            f"Tailor your resume toward roles like {', '.join(career_suggestions[:2])} using skills, projects, and measurable impact."
        )
    if missing_skills:
        recommendations.append(f"Add or strengthen proof for {missing_skills[0]} through a project or certification.")

    return {
        "fit_score": fit_score,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "matched_roadmap_steps": roadmap_keywords,
        "strengths": strengths,
        "gaps": gaps,
        "recommendations": recommendations,
    }


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["SECRET_KEY"] = config.SECRET_KEY
    app.config["SQLALCHEMY_DATABASE_URI"] = config.SQLALCHEMY_DATABASE_URI

    CORS(app, supports_credentials=True)

    init_db()

    @app.teardown_appcontext
    def remove_session(exc=None):
        SessionLocal.remove()

    @app.post("/api/register")
    def register():
        """
        Register a user, capture DOB, determine age-gated test and lock dashboard
        until assessment is completed.
        """
        data = request.json or {}
        name = data.get("name")
        email = data.get("email")
        dob_str = data.get("date_of_birth")

        if not all([name, email, dob_str]):
            return jsonify({"error": "name, email, and date_of_birth are required"}), 400

        try:
            dob = datetime.strptime(dob_str, "%Y-%m-%d").date()
        except ValueError:
            return jsonify({"error": "date_of_birth must be YYYY-MM-DD"}), 400

        db = SessionLocal()

        existing = db.query(User).filter_by(email=email).first()
        if existing:
            user = existing
        else:
            age_group, required_test = calculate_age_group(dob)
            user = User(
                name=name,
                email=email,
                date_of_birth=dob,
                age_group=age_group,
                required_test=required_test,
                test_completed=0,
            )
            db.add(user)
            db.commit()
            db.refresh(user)

        # Lock dashboard until assessment completed
        session["user_id"] = user.id
        session["test_completed"] = bool(user.test_completed)
        session["required_test"] = user.required_test

        return jsonify(
            {
                "user_id": user.id,
                "age_group": user.age_group,
                "required_test": user.required_test,
                "test_completed": bool(user.test_completed),
            }
        )

    @app.post("/api/login")
    def login():
        """
        Lightweight login: look up an existing user by email and restore
        their session so they can continue their assessment or dashboard.
        """
        data = request.json or {}
        email = data.get("email")

        if not email:
            return jsonify({"error": "email is required"}), 400

        db = SessionLocal()
        user = db.query(User).filter_by(email=email).first()
        if not user:
            return jsonify({"error": "No account found for this email"}), 404

        session["user_id"] = user.id
        session["test_completed"] = bool(user.test_completed)
        session["required_test"] = user.required_test

        return jsonify(
            {
                "user_id": user.id,
                "age_group": user.age_group,
                "required_test": user.required_test,
                "test_completed": bool(user.test_completed),
            }
        )

    @app.post("/api/logout")
    def logout():
        """Clear the current session cookie and log the user out."""
        session.clear()
        return jsonify({"success": True})

    @app.get("/api/session-status")
    def session_status():
        user_id = session.get("user_id")
        if not user_id:
            return jsonify({"authenticated": False}), 200

        return jsonify(
            {
                "authenticated": True,
                "user_id": user_id,
                "required_test": session.get("required_test"),
                "test_completed": bool(session.get("test_completed")),
            }
        )

    def require_dashboard_access() -> tuple[User | None, Any]:
        user_id = session.get("user_id")
        if not user_id:
            return None, (jsonify({"error": "not authenticated"}), 401)
        if not session.get("test_completed"):
            return None, (jsonify({"error": "assessment not completed"}), 403)

        db = SessionLocal()
        user = db.query(User).get(user_id)
        if not user:
            return None, (jsonify({"error": "user not found"}), 404)
        return user, db

    @app.post("/api/update-profile")
    def update_profile():
        """
        Allow the signed-in user to update simple profile fields (name, email, DOB).
        We also recalculate age_group and required_test so that when a learner moves
        into a new age band their assessment and roadmap can adapt.
        """
        user_id = session.get("user_id")
        if not user_id:
            return jsonify({"error": "not authenticated"}), 401

        data = request.json or {}
        name = data.get("name")
        email = data.get("email")
        dob_str = data.get("date_of_birth")

        db = SessionLocal()
        user = db.query(User).get(user_id)
        if not user:
            return jsonify({"error": "user not found"}), 404

        if name is not None:
            user.name = name
        if email is not None:
            user.email = email

        previous_required_test = user.required_test

        if dob_str:
            try:
                dob = datetime.strptime(dob_str, "%Y-%m-%d").date()
            except ValueError:
                return jsonify({"error": "date_of_birth must be YYYY-MM-DD"}), 400

            user.date_of_birth = dob
            age_group, required_test = calculate_age_group(dob)
            user.age_group = age_group
            user.required_test = required_test

        # If their required_test changed (e.g. junior -> teen), clear old results
        if user.required_test != previous_required_test:
            user.test_completed = 0
            db.query(Result).filter_by(user_id=user.id).delete()
            db.query(Roadmap).filter_by(user_id=user.id).delete()

        db.commit()

        session["required_test"] = user.required_test
        session["test_completed"] = bool(user.test_completed)

        return jsonify(
            {
                "user_id": user.id,
                "age_group": user.age_group,
                "required_test": user.required_test,
                "test_completed": bool(user.test_completed),
                "name": user.name,
                "email": user.email,
            }
        )

    @app.post("/api/submit-assessment")
    def submit_assessment():
        """
        Accept quiz results for all flows.

        Payload:
        {
          "user_id": int,
          "test_type": "intergalactic" | "riasec" | "pro",
          "scores": { "Realistic": 5, ... },
          "skills": { "Python": 70, "Communication": 50, ... }
        }
        """
        data = request.json or {}
        user_id = data.get("user_id")
        test_type = data.get("test_type")
        scores: Dict[str, float] = data.get("scores") or {}
        skills_in = data.get("skills") or {}
        mbti_scores: Dict[str, float] = data.get("mbti") or {}

        if not all([user_id, test_type, scores]):
            return jsonify({"error": "user_id, test_type, and scores are required"}), 400

        db = SessionLocal()
        user = db.query(User).get(user_id)
        if not user:
            return jsonify({"error": "user not found"}), 404

        trait_profile = scores_to_trait_profile(scores)
        primary_trait = predict_primary_trait(scores)
        prediction_confidence = predict_trait_confidence(scores)
        mbti_type = mbti_from_scores(mbti_scores) if mbti_scores else ""

        # Upsert skills
        for name, level in skills_in.items():
            skill = (
                db.query(Skill)
                .filter(Skill.user_id == user.id, Skill.name == name)
                .first()
            )
            if not skill:
                skill = Skill(user_id=user.id, name=name, level=float(level))
                db.add(skill)
            else:
                skill.level = float(level)

        result = Result(
            user_id=user.id,
            test_type=test_type,
            trait_profile=trait_profile,
            raw_scores={**scores, "mbti": mbti_scores, "mbti_type": mbti_type},
        )
        db.add(result)

        # Build adaptive roadmap based on traits + skills
        skills_flat = {s.name: s.level for s in user.skills}
        skills_flat.update({k: float(v) for k, v in skills_in.items()})

        roadmap_items = build_adaptive_roadmap(
            trait_profile,
            skills_flat,
            user.age_group,
            primary_trait,
        )

        # Clear old roadmap
        db.query(Roadmap).filter_by(user_id=user.id).delete()

        for item in roadmap_items:
            db.add(
                Roadmap(
                    user_id=user.id,
                    order_index=item["order_index"],
                    title=item["title"],
                    description=item["description"],
                    is_skipped=item["is_skipped"],
                    status=item["status"],
                    duration_days=item["duration_days"],
                    resources=item["resources"],
                    project_idea=item["project_idea"],
                    recommended_start=datetime.strptime(item["recommended_start"], "%Y-%m-%d").date(),
                    recommended_end=datetime.strptime(item["recommended_end"], "%Y-%m-%d").date(),
                )
            )

        # Mark test as completed & unlock dashboard
        user.test_completed = 1
        db.commit()

        session["test_completed"] = True

        return jsonify(
            {
                "trait_profile": trait_profile,
                "primary_trait": primary_trait,
                "prediction_confidence": prediction_confidence,
                "mbti_type": mbti_type,
                "roadmap": roadmap_items,
            }
        )

    @app.post("/api/retake-assessment")
    def retake_assessment():
        """
        Reset the current learner's assessment so they can take a fresh test.
        We clear their previous results and roadmap and lock the dashboard again.
        """
        user_id = session.get("user_id")
        if not user_id:
            return jsonify({"error": "not authenticated"}), 401

        db = SessionLocal()
        user = db.query(User).get(user_id)
        if not user:
            return jsonify({"error": "user not found"}), 404

        user.test_completed = 0
        db.query(Result).filter_by(user_id=user.id).delete()
        db.query(Roadmap).filter_by(user_id=user.id).delete()
        db.commit()

        session["test_completed"] = False

        return jsonify(
            {
                "user_id": user.id,
                "age_group": user.age_group,
                "required_test": user.required_test,
                "test_completed": False,
            }
        )

    @app.get("/api/dashboard")
    def dashboard():
        """
        Protected dashboard endpoint. Locked until assessment completed.
        Returns user profile, latest trait profile, roadmap, and benchmarking data.
        """
        user, db_or_resp = require_dashboard_access()
        if not user:
            return db_or_resp
        db = db_or_resp

        latest_result = (
            db.query(Result)
            .filter(Result.user_id == user.id)
            .order_by(Result.created_at.desc())
            .first()
        )
        trait_profile = latest_result.trait_profile if latest_result else {}

        roadmap = (
            db.query(Roadmap)
            .filter(Roadmap.user_id == user.id)
            .order_by(Roadmap.order_index.asc())
            .all()
        )
        results_history = (
            db.query(Result)
            .filter(Result.user_id == user.id)
            .order_by(Result.created_at.asc())
            .all()
        )
        weekly_goals = (
            db.query(WeeklyGoal)
            .filter(WeeklyGoal.user_id == user.id)
            .order_by(WeeklyGoal.created_at.desc())
            .all()
        )
        roadmap_payload = [
            {
                "id": r.id,
                "order_index": r.order_index,
                "title": r.title,
                "description": r.description,
                "is_skipped": bool(r.is_skipped),
                "status": r.status,
                "duration_days": r.duration_days,
                "recommended_start": r.recommended_start.isoformat() if r.recommended_start else None,
                "recommended_end": r.recommended_end.isoformat() if r.recommended_end else None,
                "resources": r.resources or [],
                "project_idea": r.project_idea,
                "completed_at": r.completed_at.isoformat() if r.completed_at else None,
            }
            for r in roadmap
        ]
        assessment_history = [
            {
                "id": item.id,
                "created_at": item.created_at.isoformat(),
                "test_type": item.test_type,
                "trait_profile": item.trait_profile,
                "mbti_type": (item.raw_scores or {}).get("mbti_type"),
            }
            for item in results_history
        ]
        weekly_goals_payload = [
            {
                "id": goal.id,
                "title": goal.title,
                "target_count": goal.target_count,
                "completed_count": goal.completed_count,
                "week_start": goal.week_start.isoformat(),
                "streak": goal.streak,
                "is_completed": bool(goal.is_completed),
            }
            for goal in weekly_goals
        ]

        total_steps = len(roadmap_payload) or 1
        completed_steps = sum(1 for item in roadmap_payload if item["status"] == "completed")
        current_steps = sum(1 for item in roadmap_payload if item["status"] == "current")
        progress_percent = round((completed_steps / total_steps) * 100)

        primary_trait = (
            predict_primary_trait(latest_result.raw_scores) if latest_result else None
        )
        prediction_confidence = (
            predict_trait_confidence(latest_result.raw_scores) if latest_result else None
        )
        mbti_type = (
            (latest_result.raw_scores or {}).get("mbti_type") if latest_result else None
        )
        career_suggestions = trait_to_careers(primary_trait) if primary_trait else []
        model_metrics = get_model_metrics()

        # Prepare clustering input: (user_id, age_group_code, {skill_name: level})
        age_code_map = {"junior": 0, "teen": 1, "adult": 2}
        users = db.query(User).all()
        all_rows = []
        for u in users:
            skills_map = {s.name: s.level for s in u.skills}
            if not skills_map:
                continue
            age_code = age_code_map.get(u.age_group, 2)
            all_rows.append((u.id, age_code, skills_map))

        benchmarking = compute_peer_benchmark(all_rows, current_user_id=user.id)

        return jsonify(
            {
                "profile": {
                    "name": user.name,
                    "email": user.email,
                    "age_group": user.age_group,
                },
                "traits": trait_profile,
                "roadmap": roadmap_payload,
                "benchmarking": benchmarking,
                "roadmap_progress": {
                    "total_steps": total_steps,
                    "completed_steps": completed_steps,
                    "current_steps": current_steps,
                    "progress_percent": progress_percent,
                },
                "assessment_history": assessment_history,
                "weekly_goals": weekly_goals_payload,
                "primary_trait": primary_trait,
                "prediction_confidence": prediction_confidence,
                "model_metrics": model_metrics,
                "mbti_type": mbti_type,
                "career_suggestions": career_suggestions,
            }
        )

    @app.post("/api/roadmap-step-status")
    def roadmap_step_status():
        user, db_or_resp = require_dashboard_access()
        if not user:
            return db_or_resp
        db = db_or_resp

        data = request.json or {}
        roadmap_id = data.get("roadmap_id")
        status = data.get("status")

        if not roadmap_id or status not in {"completed", "current", "upcoming"}:
            return jsonify({"error": "roadmap_id and valid status are required"}), 400

        step = (
            db.query(Roadmap)
            .filter(Roadmap.id == roadmap_id, Roadmap.user_id == user.id)
            .first()
        )
        if not step:
            return jsonify({"error": "roadmap step not found"}), 404

        all_steps = (
            db.query(Roadmap)
            .filter(Roadmap.user_id == user.id)
            .order_by(Roadmap.order_index.asc())
            .all()
        )

        if status == "current":
            for item in all_steps:
                if item.id != step.id and item.status == "current":
                    item.status = "upcoming"
        elif status == "completed":
            step.completed_at = datetime.utcnow()
            for item in all_steps:
                if item.order_index < step.order_index:
                    item.status = "completed"
                    if not item.completed_at:
                        item.completed_at = datetime.utcnow()
            next_step = next(
                (item for item in all_steps if item.order_index > step.order_index and item.status != "completed"),
                None,
            )
            if next_step:
                next_step.status = "current"

        if status != "completed":
            step.completed_at = None

        step.status = status
        db.commit()

        return jsonify({"success": True, "roadmap_id": step.id, "status": step.status})

    @app.post("/api/weekly-goals")
    def create_weekly_goal():
        user, db_or_resp = require_dashboard_access()
        if not user:
            return db_or_resp
        db = db_or_resp

        data = request.json or {}
        title = (data.get("title") or "").strip()
        target_count = int(data.get("target_count") or 1)

        if not title:
            return jsonify({"error": "title is required"}), 400

        today = datetime.utcnow().date()
        week_start = today - timedelta(days=today.weekday())
        previous_goal = (
            db.query(WeeklyGoal)
            .filter(WeeklyGoal.user_id == user.id)
            .order_by(WeeklyGoal.created_at.desc())
            .first()
        )
        streak = previous_goal.streak if previous_goal and previous_goal.is_completed else 0

        goal = WeeklyGoal(
            user_id=user.id,
            title=title,
            target_count=max(1, target_count),
            completed_count=0,
            week_start=week_start,
            streak=streak,
            is_completed=0,
        )
        db.add(goal)
        db.commit()
        db.refresh(goal)

        return jsonify({"success": True, "goal_id": goal.id})

    @app.post("/api/weekly-goals/progress")
    def update_weekly_goal_progress():
        user, db_or_resp = require_dashboard_access()
        if not user:
            return db_or_resp
        db = db_or_resp

        data = request.json or {}
        goal_id = data.get("goal_id")
        action = data.get("action")
        if not goal_id or action not in {"increment", "complete"}:
            return jsonify({"error": "goal_id and valid action are required"}), 400

        goal = (
            db.query(WeeklyGoal)
            .filter(WeeklyGoal.id == goal_id, WeeklyGoal.user_id == user.id)
            .first()
        )
        if not goal:
            return jsonify({"error": "goal not found"}), 404

        if action == "increment":
            goal.completed_count = min(goal.target_count, goal.completed_count + 1)
        if action == "complete" or goal.completed_count >= goal.target_count:
            goal.completed_count = goal.target_count
            if not goal.is_completed:
                goal.is_completed = 1
                goal.streak = (goal.streak or 0) + 1

        db.commit()
        return jsonify({"success": True, "goal_id": goal.id})

    @app.get("/api/chat-history")
    def chat_history():
        user, db_or_resp = require_dashboard_access()
        if not user:
            return db_or_resp
        db = db_or_resp

        history = (
            db.query(ChatMessage)
            .filter(ChatMessage.user_id == user.id)
            .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
            .all()
        )

        return jsonify(
            [
                {
                    "id": item.id,
                    "role": item.role,
                    "message": item.message,
                    "created_at": item.created_at.isoformat(),
                }
                for item in history
            ]
        )

    @app.post("/api/chatbot")
    def chatbot():
        user, db_or_resp = require_dashboard_access()
        if not user:
            return db_or_resp
        db = db_or_resp

        data = request.json or {}
        message = (data.get("message") or "").strip()
        if not message:
            return jsonify({"error": "message is required"}), 400

        latest_result = (
            db.query(Result)
            .filter(Result.user_id == user.id)
            .order_by(Result.created_at.desc())
            .first()
        )
        assessment_history = (
            db.query(Result)
            .filter(Result.user_id == user.id)
            .order_by(Result.created_at.asc())
            .all()
        )
        roadmap = (
            db.query(Roadmap)
            .filter(Roadmap.user_id == user.id)
            .order_by(Roadmap.order_index.asc())
            .all()
        )
        weekly_goals = (
            db.query(WeeklyGoal)
            .filter(WeeklyGoal.user_id == user.id)
            .order_by(WeeklyGoal.created_at.desc())
            .all()
        )

        age_code_map = {"junior": 0, "teen": 1, "adult": 2}
        users = db.query(User).all()
        all_rows = []
        for learner in users:
            skills_map = {s.name: s.level for s in learner.skills}
            if not skills_map:
                continue
            age_code = age_code_map.get(learner.age_group, 2)
            all_rows.append((learner.id, age_code, skills_map))
        benchmarking = compute_peer_benchmark(all_rows, current_user_id=user.id)

        reply = build_chatbot_reply(
            user,
            latest_result,
            assessment_history,
            roadmap,
            weekly_goals,
            benchmarking,
            message,
        )

        db.add(ChatMessage(user_id=user.id, role="user", message=message))
        assistant_message = ChatMessage(user_id=user.id, role="assistant", message=reply)
        db.add(assistant_message)
        db.commit()
        db.refresh(assistant_message)

        return jsonify(
            {
                "reply": reply,
                "message_id": assistant_message.id,
            }
        )

    @app.get("/api/export-report")
    def export_report():
        user, db_or_resp = require_dashboard_access()
        if not user:
            return db_or_resp

        dashboard_response = dashboard()
        payload = dashboard_response.get_json()
        pdf_bytes = build_pdf_report(payload)
        filename = f"career-report-{user.id}.pdf"

        return send_file(
            BytesIO(pdf_bytes),
            mimetype="application/pdf",
            as_attachment=True,
            download_name=filename,
        )

    @app.post("/api/resume-analyze")
    def resume_analyze():
        user, db_or_resp = require_dashboard_access()
        if not user:
            return db_or_resp
        db = db_or_resp

        pasted_text = request.form.get("resume_text", "")
        uploaded_file = request.files.get("resume_file")
        resume_text = extract_resume_text(uploaded_file, pasted_text)

        if not resume_text:
            return jsonify({"error": "Provide resume text or upload a PDF/TXT file"}), 400

        latest_result = (
            db.query(Result)
            .filter(Result.user_id == user.id)
            .order_by(Result.created_at.desc())
            .first()
        )
        primary_trait = (
            predict_primary_trait(latest_result.raw_scores) if latest_result else None
        )
        career_suggestions = trait_to_careers(primary_trait) if primary_trait else []
        roadmap = (
            db.query(Roadmap)
            .filter(Roadmap.user_id == user.id)
            .order_by(Roadmap.order_index.asc())
            .all()
        )
        skills = {skill.name: skill.level for skill in user.skills}

        analysis = analyze_resume_text(
            resume_text,
            primary_trait,
            career_suggestions,
            roadmap,
            skills,
        )
        analysis["resume_excerpt"] = resume_text[:500]
        return jsonify(analysis)

    return app


app = create_app()

