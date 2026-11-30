"""Supported model configuration for MEGaNorm fitting and portable sharing."""


def hbr_template(*, draws=500, tune=500, chains=2, cores=1, progressbar=True):
    """Return the audited SHASHb HBR template for MEGaNorm NormativeModel.

    Uses native PCNToolkit priors and the PyMC sampler, with a linear age effect
    and random site intercept. Sampling settings remain explicit; short chains
    are suitable for software smoke tests, not scientific inference.
    """
    for value in (draws, tune, chains, cores):
        if type(value) is not int or value < 1:
            raise ValueError("Sampling counts must be positive integers.")
    if type(progressbar) is not bool:
        raise ValueError("progressbar must be a boolean.")
    from .pcn_adapter import profile_model

    model = profile_model("hbr-shashb-linear-site")
    model.draws, model.tune = draws, tune
    model.chains, model.cores = chains, cores
    model.progressbar = progressbar
    return model
