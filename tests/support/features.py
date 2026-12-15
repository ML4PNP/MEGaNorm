"""Synthetic feature tables with captured MEGaNorm provenance."""

import numpy as np
import pandas as pd
from meganorm.API import Config, Dataset, FeatureDataset
from meganorm.API._provenance import capture_provenance

PUBLIC = dict(
    title="Synthetic reference",
    description="Software verification fixture.",
    authors=["Test group"],
    license="CC-BY-4.0",
    datasets=[
        dict(
            name="Reference A",
            description="Synthetic cohort A",
            input_profiles=["input_001"],
        ),
        dict(
            name="Reference B",
            description="Synthetic cohort B",
            input_profiles=["input_001"],
        ),
    ],
)


def features(
    root,
    *,
    seed=42,
    responses=("roi",),
    units=None,
    config=None,
    multi=False,
    numeric_sex=False,
):
    rng = np.random.default_rng(seed)
    n = 32
    frame = pd.DataFrame(
        dict(
            age=np.tile(np.linspace(20, 70, 16), 2),
            site=np.repeat(["A", "B"], 16),
            sex=["F", "M"] * 16,
            dataset=np.repeat(["reference_a", "reference_b"], 16),
            weight=rng.uniform(50, 90, n),
        ),
        index=pd.Index(
            [f"PRIVATE_{seed}_{i:03}" for i in range(n)], name="participant_id"
        ),
    )
    if numeric_sex:
        frame["sex"] = frame.sex.map({"F": 0, "M": 1})
    for i, name in enumerate(responses):
        frame[name] = (i + 1) * (1 + 0.03 * frame.age + rng.normal(0, 0.3, n))
    datasets = [
        Dataset(
            name=name,
            root=root / name,
            task="rest",
            extension=".fif",
            device="MEGIN",
            units={"age": "years", "weight": "kg"} if units is None else units,
        )
        for name in ("reference_a", "reference_b")
    ]
    record = capture_provenance(config or Config(), datasets, frame, responses)
    return FeatureDataset(
        frame, tuple(responses), pd.DataFrame(), pd.DataFrame(), {}, root, {}, record
    )
