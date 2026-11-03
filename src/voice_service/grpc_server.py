"""gRPC frontend: VoiceService over gRPC, plus the standard health and
reflection services."""

import contextlib
import logging
import signal
import threading
import time
from collections.abc import Callable, Iterator
from concurrent import futures
from typing import Any

import grpc
from grpc_health.v1 import health, health_pb2, health_pb2_grpc
from grpc_reflection.v1alpha import reflection

from voice.v1 import voice_pb2, voice_pb2_grpc

from .errors import InvalidInput, ModelMissing
from .service import Report, VoiceService

log = logging.getLogger(__name__)

SERVICE_NAME = voice_pb2.DESCRIPTOR.services_by_name["VoiceService"].full_name


class VoiceServicer(voice_pb2_grpc.VoiceServiceServicer):
    def __init__(self, service: VoiceService) -> None:
        self.service = service

    def ListVoices(
        self,
        request: voice_pb2.ListVoicesRequest,
        context: grpc.ServicerContext,
    ) -> voice_pb2.ListVoicesResponse:
        voices = self.service.voices()
        return voice_pb2.ListVoicesResponse(
            voices=[
                voice_pb2.VoiceInfo(
                    name=v.name,
                    language=v.language,
                    description=v.description,
                )
                for v in voices.voices
            ],
            default_voice=voices.default_voice,
        )

    def Synthesize(
        self,
        request: voice_pb2.SynthesizeRequest,
        context: grpc.ServicerContext,
    ) -> voice_pb2.SynthesizeResponse:
        with report_errors(context):
            speech = self.service.synthesize(
                request.text,
                request.voice,
                request.speed,
            )
        return voice_pb2.SynthesizeResponse(
            audio=speech.audio,
            sample_rate=speech.sample_rate,
            duration_seconds=speech.duration_seconds,
            ipa=speech.ipa,
        )

    def Analyze(
        self,
        request: voice_pb2.AnalyzeRequest,
        context: grpc.ServicerContext,
    ) -> voice_pb2.AnalyzeResponse:
        with report_errors(context):
            report = self.service.analyze(
                request.audio,
                request.language,
                request.skip_pronunciation,
                request.pause_min_seconds,
            )
        return report_to_proto(report)


@contextlib.contextmanager
def report_errors(context: grpc.ServicerContext) -> Iterator[None]:
    """Report bad input and models that aren't installed to the client.

    Anything else that escapes is a server failure (UNKNOWN).
    """
    try:
        yield
    except InvalidInput as e:
        context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
    except ModelMissing as e:
        context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(e))


class RequestLogger(grpc.ServerInterceptor):
    """Logs each unary call: method, status, elapsed time and peer.

    VoiceService calls are logged at INFO; the rest (health checks,
    reflection) at DEBUG, so a healthcheck doesn't flood the log.
    """

    def intercept_service(
        self,
        continuation: Callable[
            [grpc.HandlerCallDetails],
            grpc.RpcMethodHandler | None,
        ],
        handler_call_details: grpc.HandlerCallDetails,
    ) -> grpc.RpcMethodHandler | None:
        handler = continuation(handler_call_details)
        if handler is None or handler.unary_unary is None:
            return handler
        behavior = handler.unary_unary
        method = handler_call_details.method
        level = (
            logging.INFO
            if method.startswith(f"/{SERVICE_NAME}/")
            else logging.DEBUG
        )

        def logged(request: Any, context: grpc.ServicerContext) -> Any:
            start = time.perf_counter()
            ok = False
            try:
                response = behavior(request, context)
                ok = True
                return response
            finally:
                # The code set by abort(); typeshed's stubs leave code() out.
                code = context.code() or (  # type: ignore[attr-defined]
                    grpc.StatusCode.OK if ok else grpc.StatusCode.UNKNOWN
                )
                ms = round((time.perf_counter() - start) * 1000)
                peer = context.peer()
                log.log(
                    level,
                    "%s %s %d ms %s",
                    method,
                    code.name,
                    ms,
                    peer,
                    extra={
                        "grpc_method": method,
                        "grpc_code": code.name,
                        "duration_ms": ms,
                        "peer": peer,
                    },
                )

        return grpc.unary_unary_rpc_method_handler(
            logged,
            request_deserializer=handler.request_deserializer,
            response_serializer=handler.response_serializer,
        )


def report_to_proto(report: Report) -> voice_pb2.AnalyzeResponse:
    fluency = report.fluency
    response = voice_pb2.AnalyzeResponse(
        duration_seconds=report.duration_seconds,
        model=report.model,
        verbatim=report.verbatim,
        intended=report.intended,
        words=[
            voice_pb2.Word(
                text=w.text,
                start_seconds=w.start_seconds,
                end_seconds=w.end_seconds,
                event=w.event,
                filler=w.filler,
                false_start=w.false_start,
                heard_phones=w.heard_phones,
            )
            for w in report.words
        ],
        fluency=voice_pb2.Fluency(
            words_per_minute=fluency.words_per_minute,
            word_count=fluency.word_count,
            speaking_seconds=fluency.speaking_seconds,
            fillers=fluency.fillers,
            repeats=fluency.repeats,
            false_starts=fluency.false_starts,
            pauses=[
                voice_pb2.Pause(
                    start_seconds=p.start_seconds,
                    seconds=p.seconds,
                    before_word=p.before_word,
                )
                for p in fluency.pauses
            ],
        ),
    )
    if report.pronunciation is not None:
        response.pronunciation.CopyFrom(
            voice_pb2.Pronunciation(
                issues=[
                    voice_pb2.PronunciationIssue(
                        word=i.word,
                        start_seconds=i.start_seconds,
                        expected_ipa=i.expected_ipa,
                        heard=i.heard,
                        differences=i.differences,
                    )
                    for i in report.pronunciation.issues
                ],
                recurring=[
                    voice_pb2.RecurringDifference(
                        difference=r.difference,
                        words=r.words,
                    )
                    for r in report.pronunciation.recurring
                ],
            ),
        )
    return response


def build_server(
    servicer: VoiceServicer,
    address: str,
    workers: int = 4,
    max_message_mb: int = 64,
) -> tuple[grpc.Server, health.HealthServicer, int]:
    """A server with all services added and bound to `address`, not started.

    Also returns the health servicer and the bound port.
    """
    limit = max_message_mb * 1024 * 1024
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=workers),
        interceptors=[RequestLogger()],
        options=[
            ("grpc.max_receive_message_length", limit),
            ("grpc.max_send_message_length", limit),
        ],
    )
    voice_pb2_grpc.add_VoiceServiceServicer_to_server(servicer, server)
    health_servicer = health.HealthServicer()
    health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)
    reflection.enable_server_reflection(
        (SERVICE_NAME, health.SERVICE_NAME, reflection.SERVICE_NAME),
        server,
    )
    port = server.add_insecure_port(address)
    return server, health_servicer, port


def set_health(health_servicer: health.HealthServicer, status: int) -> None:
    for name in ("", SERVICE_NAME):
        health_servicer.set(name, status)


def serve(
    service: VoiceService,
    address: str,
    workers: int,
    max_message_mb: int,
) -> None:
    server, health_servicer, port = build_server(
        VoiceServicer(service),
        address,
        workers,
        max_message_mb,
    )
    set_health(health_servicer, health_pb2.HealthCheckResponse.NOT_SERVING)
    server.start()
    log.info("listening on port %d", port)
    service.check_models()
    service.load()
    set_health(health_servicer, health_pb2.HealthCheckResponse.SERVING)

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    stop.wait()
    log.info("shutting down")
    set_health(health_servicer, health_pb2.HealthCheckResponse.NOT_SERVING)
    server.stop(grace=10).wait()
