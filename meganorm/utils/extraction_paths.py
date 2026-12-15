"""Public resting-state extraction paths and legacy worker product categories."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ParticipantOutputs:
    dataset_dir: Path
    log_dir: Path

    def product_dir(self, category):
        if category == "BEM_logs":
            return self.log_dir
        return scientific_dir(self.dataset_dir, category)


def scientific_dir(dataset_dir, category):
    plots = {
        "auto_reject_plot": "autoreject",
        "BEM_figures": "bem",
        "Covariance_figures": "covariance",
        "figures": "source",
        "PSD_figures": "psd",
    }
    if category in plots:
        return dataset_dir / "plots" / plots[category]
    return dataset_dir / "derivatives" / category


def product_dir(project_dir, category):
    """Standalone workers still use their private engine layout."""
    if isinstance(project_dir, ParticipantOutputs):
        return project_dir.product_dir(category)
    return Path(project_dir) / "Saved_outputs" / category
