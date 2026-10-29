"""Errors raised by the client, so callers don't need to handle gRPC errors themselves."""

import grpc


class VoiceError(Exception):
    """A call to the service failed. `code` is the gRPC status name, e.g. "DEADLINE_EXCEEDED"."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}" if message else code)
        self.code = code
        self.message = message


class InvalidInputError(VoiceError, ValueError):
    """The service rejected the input (empty text, unknown voice, unreadable audio…); the message says why."""


class ServiceUnavailableError(VoiceError, ConnectionError):
    """The service couldn't be reached, or is shutting down."""


def from_rpc_error(error: grpc.RpcError) -> VoiceError:
    code = error.code()
    cls = {grpc.StatusCode.INVALID_ARGUMENT: InvalidInputError,
           grpc.StatusCode.UNAVAILABLE: ServiceUnavailableError}.get(code, VoiceError)
    return cls(code.name, error.details() or "")
