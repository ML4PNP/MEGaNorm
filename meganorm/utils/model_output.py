"""Scoped console controls for normative-model operations."""

from contextlib import contextmanager
from functools import wraps
import logging
from threading import RLock

from pcntoolkit.util.output import Output

_LOCK = RLock()
_BACKENDS = ("pymc", "pytensor", "arviz", "pcntoolkit")


def validate_verbosity(value):
    if not isinstance(value, str) or value not in ("quiet", "normal", "debug"):
        raise ValueError("verbosity must be 'quiet', 'normal', or 'debug'.")


@contextmanager
def model_output(verbosity, operation):
    """Filter backend chatter, preserving warnings and restoring caller settings."""
    validate_verbosity(verbosity)
    with _LOCK:
        loggers = {logging.getLogger(name) for name in _BACKENDS}
        loggers.update(
            logger
            for name, logger in list(logging.Logger.manager.loggerDict.items())
            if isinstance(logger, logging.Logger)
            and name.startswith(tuple(prefix + "." for prefix in _BACKENDS))
        )
        levels = {logger: logger.level for logger in loggers}
        messages = Output.get_show_messages()
        try:
            Output.set_show_messages(verbosity == "debug")
            for logger in loggers:
                logger.setLevel(
                    logging.DEBUG if verbosity == "debug" else logging.WARNING
                )
            if verbosity != "quiet":
                print(f"MEGaNorm: {operation} started.", flush=True)
            yield
            if verbosity != "quiet":
                print(f"MEGaNorm: {operation} completed.", flush=True)
        finally:
            Output.set_show_messages(messages)
            for logger, level in levels.items():
                logger.setLevel(level)


def model_operation(operation):
    """Apply one output policy to an entire public model operation."""

    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            with model_output(kwargs.get("verbosity", "normal"), operation):
                return function(*args, **kwargs)

        return wrapped

    return decorate


@contextmanager
def sampling_progress(model, verbosity):
    """Temporarily hide HBR bars, including on newly fitted response models."""
    if verbosity is None or verbosity == "debug":
        yield
        return
    validate_verbosity(verbosity)
    template = model.template_regression_model
    previous = {
        name: regression.progressbar
        for name, regression in model.regression_models.items()
        if hasattr(regression, "progressbar")
    }
    default = getattr(template, "progressbar", None)
    save = model.savemodel
    try:
        # Native fitting saves before returning. Defer that save so temporary
        # display preferences never become persistent sampler settings.
        model.savemodel = False
        for regression in (template, *model.regression_models.values()):
            if hasattr(regression, "progressbar"):
                regression.progressbar = False
        yield
    finally:
        model.savemodel = save
        if default is not None:
            template.progressbar = default
            for name, regression in model.regression_models.items():
                if hasattr(regression, "progressbar"):
                    regression.progressbar = previous.get(name, default)
    if save:
        model.save()
