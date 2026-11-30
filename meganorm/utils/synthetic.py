"""Small reproducible synthetic cohorts for examples and workflow checks."""

from collections.abc import Mapping

import numpy as np
import pandas as pd


def make_cohort(prefix, sites, rows_per_site, seed, *, config):
    """Generate age/site feature tables from explicit linear configuration.

    ``config`` declares ``age_range``, ``site_offsets`` and ``responses``. Each
    response has ``intercept``, ``slope`` and nonnegative ``noise_sd``. Prefixes
    distinguish training, calibration and evaluation participant identifiers.
    This generator is an API demonstration, not a physiological simulator.
    """
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError("Supply a nonempty cohort prefix.")
    if isinstance(sites, str):
        raise ValueError("Supply a sequence of distinct site labels.")
    sites = list(sites)
    if (
        not sites
        or any(not isinstance(s, str) or not s.strip() for s in sites)
        or len(set(sites)) != len(sites)
    ):
        raise ValueError("Supply distinct, nonempty site labels.")
    if type(rows_per_site) is not int or rows_per_site < 2:
        raise ValueError("rows_per_site must be an integer of at least two.")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    try:
        ages = np.asarray(config["age_range"], dtype=float)
        offsets = np.asarray([config["site_offsets"][s] for s in sites], dtype=float)
        responses = config["responses"]
        if ages.shape != (2,) or not np.isfinite(ages).all() or ages[0] >= ages[1]:
            raise ValueError
        if (
            not np.isfinite(offsets).all()
            or not isinstance(responses, Mapping)
            or not responses
        ):
            raise ValueError
        parameters = {}
        for name, settings in responses.items():
            if (
                not isinstance(name, str)
                or not name.strip()
                or name in {"participant_id", "age", "site"}
            ):
                raise ValueError
            values = np.asarray(
                [settings[k] for k in ("intercept", "slope", "noise_sd")], dtype=float
            )
            if not np.isfinite(values).all() or values[2] < 0:
                raise ValueError
            parameters[name] = values
    except (KeyError, TypeError, ValueError, OverflowError):
        raise ValueError("Invalid synthetic cohort configuration.") from None
    rng = np.random.default_rng(seed)
    age = np.tile(np.linspace(*ages, rows_per_site), len(sites))
    frame = pd.DataFrame(
        {
            "participant_id": [f"{prefix}_{i:03d}" for i in range(len(age))],
            "age": age,
            "site": np.repeat(sites, rows_per_site),
        }
    )
    offset = np.repeat(offsets, rows_per_site)
    for name, (intercept, slope, noise_sd) in parameters.items():
        frame[name] = (
            intercept + slope * age + offset + rng.normal(0, noise_sd, len(age))
        )
    return frame
