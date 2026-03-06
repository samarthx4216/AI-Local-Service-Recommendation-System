"""
generate_dataset.py
-------------------
Generates a synthetic dataset of local service workers.
Run this script first before training the model.
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)

SERVICE_TYPES = ["Electrician", "Plumber", "Mechanic", "Carpenter"]
FIRST_NAMES = ["James", "Maria", "David", "Priya", "Chen", "Ahmed", "Sarah", "Carlos",
               "Amara", "Lucas", "Fatima", "Noah", "Yuki", "Omar", "Elena"]
LAST_NAMES  = ["Smith", "Johnson", "Patel", "Williams", "Garcia", "Kim", "Brown",
               "Davis", "Martinez", "Wilson", "Taylor", "Anderson", "Thomas", "Moore"]

NUM_WORKERS = 500


def generate_workers(n: int = NUM_WORKERS) -> pd.DataFrame:
    records = []
    for i in range(n):
        service      = np.random.choice(SERVICE_TYPES)
        experience   = np.random.randint(1, 31)               # years: 1‒30
        rating       = round(np.random.uniform(2.0, 5.0), 1)  # stars
        price_per_hr = np.random.randint(15, 151)              # $/hr: 15‒150
        distance_km  = round(np.random.uniform(0.5, 50.0), 1) # km from user
        completed_jobs = np.random.randint(5, 501)
        available    = np.random.choice([0, 1], p=[0.3, 0.7])  # 70 % available

        # --- Suitability score (ground truth for ML) ---
        # Higher is better. Weighted formula:
        #   rating (40 %) + experience (25 %) + completed jobs (15 %)
        #   – price penalty (10 %) – distance penalty (10 %)
        score = (
            (rating / 5.0)                  * 40
            + (experience / 30.0)           * 25
            + (completed_jobs / 500.0)      * 15
            - (price_per_hr / 150.0)        * 10
            - (distance_km / 50.0)          * 10
        )
        # Availability bonus
        score += available * 5
        # Clip to [0, 100] and add a little noise
        score = float(np.clip(score + np.random.normal(0, 1.5), 0, 100))

        first = np.random.choice(FIRST_NAMES)
        last  = np.random.choice(LAST_NAMES)

        records.append({
            "worker_id":     f"W{i+1:04d}",
            "name":          f"{first} {last}",
            "service_type":  service,
            "experience_yrs": experience,
            "rating":        rating,
            "price_per_hr":  price_per_hr,
            "distance_km":   distance_km,
            "completed_jobs": completed_jobs,
            "available":     available,
            "suitability_score": round(score, 2),
        })

    df = pd.DataFrame(records)
    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate_workers()
    path = "data/workers.csv"
    df.to_csv(path, index=False)
    print(f"✅  Dataset saved to '{path}'  ({len(df)} rows)")
    print(df.describe())
