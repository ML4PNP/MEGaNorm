"""Synthetic recording layouts and feature extraction boundary."""

import math
import pandas as pd
from meganorm.API import Dataset

FEATURE = "Exponent____MEG001"


def dataset(tmp_path, name, *, site="A", count=12, offset=0):
    root = tmp_path / name
    for i in range(count):
        subject = f"{i + offset:03d}"
        folder = root / subject
        folder.mkdir(parents=True)
        (folder / f"{subject}_rest.fif").touch()
    pd.DataFrame(
        {
            "participant_id": [f"{i + offset:03d}" for i in range(count)],
            "age": [20 + i * 2 for i in range(count)],
            "sex": ["F", "M"] * (count // 2),
            "site": site,
        }
    ).to_csv(root / "participants.tsv", sep="\t", index=False)
    return Dataset(
        name=name,
        root=root,
        task="rest",
        extension=".fif",
        device="MEGIN",
        demographics="participants.tsv",
    )


def worker(info, *, participant_id, config_path, temp_dir):
    # Keep the slow recording reader mocked; real discovery/join/report/fit run.
    assert participant_id == info["recording_paths"][0].parent.name
    pd.DataFrame(
        {
            FEATURE: [
                1 + int(participant_id) / 100 + 0.03 * math.sin(int(participant_id))
            ],
            "scanner": ["MEGIN"],
        },
        index=[participant_id],
    ).to_csv(temp_dir / f"{participant_id}.csv")
