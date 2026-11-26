import numpy as np
import pandas as pd
import pytest


def weibull_cohort(n=4000, k=1.5, lam=2000.0, window=120.0, seed=1, model="HX-12"):
    """Synthetic left-truncated cohort: drives of random age enter and are watched for `window` days."""
    rng = np.random.default_rng(seed)
    entry = rng.uniform(0, 1500, n)
    life = lam * (-np.log(1 - rng.random(n))) ** (1 / k)  # Weibull lifetimes
    keep = life > entry  # a drive must be alive to be observed
    entry, life = entry[keep], life[keep]
    event = life <= entry + window
    exit = np.where(event, life, entry + window)
    df = pd.DataFrame({"entry": entry, "exit": exit, "event": event.astype(int), "model": model})
    df["duration"] = df["exit"] - df["entry"]
    return df


@pytest.fixture
def cohort():
    return weibull_cohort()
