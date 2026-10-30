"""Errors raised by the client, so callers needn't handle gRPC errors."""

import grpc


class VoiceError(Exception):
    """A call to the service failed.

    `code` is the gRPC status name, e.g. "DEADLINE_EXCEEDED".
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}" if message else code)
        self.code = code
        self.message = message


class InvalidInputError(VoiceError, ValueError):
    """The service rejected the input; the message says why.

    For example: empty text, unknown voice, unreadable audio.
    """


class ServiceUnavailableError(VoiceError, ConnectionError):
    """The service couldn't be reached, or is shutting down."""


class ModelsUnavailableError(VoiceError):
    """The service doesn't have a model the call needs installed.

    Not the caller's fault and not passing: the service's operator has to
    install the models.
    """


def from_rpc_error(error: grpc.RpcError) -> VoiceError:
    code = error.code()
    cls = {
        grpc.StatusCode.INVALID_ARGUMENT: InvalidInputError,
        grpc.StatusCode.UNAVAILABLE: ServiceUnavailableError,
        grpc.StatusCode.FAILED_PRECONDITION: ModelsUnavailableError,
    }.get(code, VoiceError)
    return cls(code.name, error.details() or "")
