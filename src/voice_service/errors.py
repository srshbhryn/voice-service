"""Errors for bad requests, as opposed to the service's own failures."""


class InvalidInput(ValueError):
    """The request can't be served as given; the message says why, for the client."""
