from __future__ import annotations

import pytest

from churn_save.features import labelled_frame
from churn_save.synthetic import Dataset, SimConfig, generate_dataset


@pytest.fixture(scope="session")
def small_data() -> Dataset:
    return generate_dataset(SimConfig(n_customers=3000, seed=7))


@pytest.fixture(scope="session")
def small_frame(small_data: Dataset):
    return labelled_frame(small_data)
