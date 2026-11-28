from __future__ import annotations

import random
from datetime import date, timedelta

from models import init_db, SessionLocal, User, Skill, Result, ChatMessage
from ml import scores_to_trait_profile


FIRST_NAMES = [
    "Ava",
    "Ben",
    "Chloe",
    "Daniel",
    "Evelyn",
    "Finn",
    "Grace",
    "Henry",
    "Isla",
    "Jack",
]

LAST_NAMES = ["Smith", "Johnson", "Lee", "Patel", "Garcia", "Brown"]


def random_dob_for_group(group: str) -> date:
    today = date.today()
    if group == "junior":
        age = random.randint(8, 13)
    elif group == "teen":
        age = random.randint(14, 18)
    else:
        age = random.randint(19, 35)
    return date(today.year - age, random.randint(1, 12), random.randint(1, 28))


def main():
    init_db()
    db = SessionLocal()

    db.query(ChatMessage).delete()
    db.query(Skill).delete()
    db.query(Result).delete()
    db.query(User).delete()
    db.commit()

    groups = ["junior", "teen", "adult"]
    skill_names = ["Python", "Math", "Creativity", "Communication", "Leadership"]

    for i in range(50):
        group = random.choice(groups)
        if group == "junior":
            required_test = "intergalactic"
        elif group == "teen":
            required_test = "riasec"
        else:
            required_test = "pro"

        first = random.choice(FIRST_NAMES)
        last = random.choice(LAST_NAMES)
        name = f"{first} {last}"
        email = f"user{i+1}@example.com"
        dob = random_dob_for_group(group)

        user = User(
            name=name,
            email=email,
            date_of_birth=dob,
            age_group=group,
            required_test=required_test,
            test_completed=1,  # seeded users already completed assessments
        )
        db.add(user)
        db.flush()

        # Random skills
        for sname in skill_names:
            level = random.uniform(20, 95)
            db.add(Skill(user_id=user.id, name=sname, level=level))

        # Random RIASEC-like scores
        scores = {
            "Realistic": random.randint(1, 10),
            "Investigative": random.randint(1, 10),
            "Artistic": random.randint(1, 10),
            "Social": random.randint(1, 10),
            "Enterprising": random.randint(1, 10),
            "Conventional": random.randint(1, 10),
        }
        trait_profile = scores_to_trait_profile(scores)

        db.add(
            Result(
                user_id=user.id,
                test_type=required_test,
                trait_profile=trait_profile,
                raw_scores=scores,
            )
        )

    db.commit()
    db.close()
    print("Seeded 50 users with skills and results.")


if __name__ == "__main__":
    main()

