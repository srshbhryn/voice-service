"""Errors for bad requests and bad setups, as opposed to the service's own
failures."""


class InvalidInput(ValueError):
    """The request can't be served as given; the message says why."""


class SetupError(RuntimeError):
    """The service isn't set up to do this (a model isn't installed, no GPU);
    the message says how to fix it."""


class ModelMissing(SetupError):
    """A model the request needs isn't in the models directory."""
