"""
Generates a synthetic but structurally realistic dataset for local
development/demo: users and items each get random latent taste/attribute
vectors, and interaction ratings are generated from the dot product of
those vectors plus noise - so collaborative filtering has genuine signal
to recover, not pure randomness. Items also get category/tag metadata so
content-based filtering has something meaningful to work with too.
"""
import random
import numpy as np
from sqlalchemy.orm import Session

from app.config import settings
from app.models import User, Item, Interaction

CATEGORIES = ["movie", "product", "music", "content"]

GENRE_TAGS = {
    "movie": ["action", "comedy", "drama", "sci-fi", "horror", "romance", "documentary", "thriller"],
    "product": ["electronics", "home", "fashion", "sports", "books", "toys", "beauty", "grocery"],
    "music": ["pop", "rock", "hiphop", "classical", "jazz", "electronic", "country", "indie"],
    "content": ["news", "tutorial", "vlog", "podcast", "review", "interview", "documentary", "opinion"],
}


def _generate_items(num_items: int, num_latent_factors: int) -> tuple:
    items_meta = []
    item_latent_vectors = np.random.normal(0, 1, size=(num_items, num_latent_factors))

    for i in range(num_items):
        category = random.choice(CATEGORIES)
        tags = random.sample(GENRE_TAGS[category], k=random.randint(2, 3))
        items_meta.append({
            "external_ref": f"item_{i:04d}",
            "title": f"{category.capitalize()} Item {i}",
            "category": category,
            "tags": ",".join(tags),
            "description": f"A {category} tagged as {' and '.join(tags)}.",
        })
    return items_meta, item_latent_vectors


def _generate_users(num_users: int, num_latent_factors: int) -> tuple:
    users_meta = [{"external_ref": f"user_{i:04d}"} for i in range(num_users)]
    user_latent_vectors = np.random.normal(0, 1, size=(num_users, num_latent_factors))
    return users_meta, user_latent_vectors


def seed_synthetic_dataset(db: Session, force: bool = False) -> dict:
    existing_users = db.query(User).count()
    if existing_users > 0 and not force:
        return {"seeded": False, "reason": "Data already exists. Pass force=true to reseed."}

    if force:
        db.query(Interaction).delete()
        db.query(Item).delete()
        db.query(User).delete()
        db.commit()

    num_users = settings.SEED_NUM_USERS
    num_items = settings.SEED_NUM_ITEMS
    num_interactions = settings.SEED_NUM_INTERACTIONS
    num_latent = settings.CF_LATENT_FACTORS

    users_meta, user_vectors = _generate_users(num_users, num_latent)
    items_meta, item_vectors = _generate_items(num_items, num_latent)

    user_objs = [User(external_ref=u["external_ref"]) for u in users_meta]
    db.add_all(user_objs)
    db.commit()
    for u in user_objs:
        db.refresh(u)

    from app.ab_group import compute_ab_group
    for u in user_objs:
        u.ab_group = compute_ab_group(u.id)
    db.commit()

    item_objs = [
        Item(external_ref=m["external_ref"], title=m["title"], category=m["category"],
             tags=m["tags"], description=m["description"])
        for m in items_meta
    ]
    db.add_all(item_objs)
    db.commit()
    for it in item_objs:
        db.refresh(it)

    # Generate interactions from the dot product of latent vectors + noise,
    # so there's real recoverable signal for the CF model to learn.
    interactions = []
    for _ in range(num_interactions):
        u_idx = random.randrange(num_users)
        i_idx = random.randrange(num_items)

        raw_affinity = float(np.dot(user_vectors[u_idx], item_vectors[i_idx]))
        noisy_affinity = raw_affinity + np.random.normal(0, 0.5)
        # squash into a 1-5 rating scale
        rating = max(1.0, min(5.0, 3.0 + noisy_affinity))

        interaction_type = "rating" if random.random() < 0.7 else random.choice(["view", "click", "purchase"])

        interactions.append(Interaction(
            user_id=user_objs[u_idx].id,
            item_id=item_objs[i_idx].id,
            interaction_type=interaction_type,
            rating=round(rating, 2) if interaction_type == "rating" else None,
        ))

    db.add_all(interactions)
    db.commit()

    return {
        "seeded": True,
        "num_users": num_users,
        "num_items": num_items,
        "num_interactions": num_interactions,
    }
