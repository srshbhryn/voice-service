"""gRPC server: VoiceService, plus the standard health and reflection
services."""

import contextlib
import logging
import signal
import threading
from collections.abc import Iterator
from concurrent import futures

import grpc
from grpc_health.v1 import health, health_pb2, health_pb2_grpc
from grpc_reflection.v1alpha import reflection

from voice.v1 import voice_pb2, voice_pb2_grpc

from . import analysis, audio, tts
from .errors import InvalidInput, ModelMissing

log = logging.getLogger(__name__)

SERVICE_NAME = voice_pb2.DESCRIPTOR.services_by_name["VoiceService"].full_name
DEFAULT_PAUSE = 0.5


class VoiceServicer(voice_pb2_grpc.VoiceServiceServicer):
    def __init__(
        self,
        synthesizer: tts.Synthesizer,
        analyzer: analysis.Analyzer,
    ) -> None:
        self.synthesizer = synthesizer
        self.analyzer = analyzer

    def ListVoices(
        self,
        request: voice_pb2.ListVoicesRequest,
        context: grpc.ServicerContext,
    ) -> voice_pb2.ListVoicesResponse:
        return voice_pb2.ListVoicesResponse(
            voices=[
                voice_pb2.VoiceInfo(
                    name=v.name,
                    language=v.language,
                    description=v.description,
                )
                for v in tts.VOICES.values()
            ],
            default_voice=tts.DEFAULT_VOICE,
        )

    def Synthesize(
        self,
        request: voice_pb2.SynthesizeRequest,
        context: grpc.ServicerContext,
    ) -> voice_pb2.SynthesizeResponse:
        with report_errors(context):
            speech = self.synthesizer.synthesize(
                request.text,
                request.voice or tts.DEFAULT_VOICE,
                request.speed or 1.0,
            )
        return voice_pb2.SynthesizeResponse(
            audio=audio.encode_wav(speech.audio, speech.sample_rate),
            sample_rate=speech.sample_rate,
            duration_seconds=speech.duration,
            ipa=speech.ipa,
        )

    def Analyze(
        self,
        request: voice_pb2.AnalyzeRequest,
        context: grpc.ServicerContext,
    ) -> voice_pb2.AnalyzeResponse:
        if request.pause_min_seconds < 0:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "pause_min_seconds can't be negative",
            )
        with report_errors(context):
            samples = audio.decode(request.audio)
            result = self.analyzer.analyze(
                samples,
                request.language or "en",
                pronunciation=not request.skip_pronunciation,
            )
        return analysis_to_proto(
            result,
            request.pause_min_seconds or DEFAULT_PAUSE,
        )


@contextlib.contextmanager
def report_errors(
    context: grpc.ServicerContext,
) -> Iterator[None]:
    """Report bad input and models that aren't installed to the client.

    Anything else that escapes is a server failure (UNKNOWN).
    """
    try:
        yield
    except InvalidInput as e:
        context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
    except ModelMissing as e:
        context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(e))


def analysis_to_proto(
    result: analysis.Analysis,
    pause_min: float,
) -> voice_pb2.AnalyzeResponse:
    stats = analysis.fluency(result, pause_min)
    response = voice_pb2.AnalyzeResponse(
        duration_seconds=result.duration,
        model=result.model,
        verbatim=result.verbatim,
        intended=result.intended,
        words=[
            voice_pb2.Word(
                text=w.text,
                start_seconds=w.start,
                end_seconds=w.end,
                event=w.is_event,
                filler=result.is_filler(w),
                false_start=w.is_cutoff,
                heard_phones=w.heard,
            )
            for w in result.words
        ],
        fluency=voice_pb2.Fluency(
            words_per_minute=stats.words_per_minute,
            word_count=stats.words,
            speaking_seconds=stats.speaking_seconds,
            fillers=stats.fillers,
            repeats=stats.repeats,
            false_starts=stats.false_starts,
            pauses=[
                voice_pb2.Pause(
                    start_seconds=p.start,
                    seconds=p.seconds,
                    before_word=p.before,
                )
                for p in stats.pauses
            ],
        ),
    )
    if result.issues is not None:
        response.pronunciation.CopyFrom(
            voice_pb2.Pronunciation(
                issues=[
                    voice_pb2.PronunciationIssue(
                        word=i.word.key,
                        start_seconds=i.word.start,
                        expected_ipa=i.expected_ipa,
                        heard="".join(analysis.split_phones(i.word.heard)),
                        differences=i.ops,
                    )
                    for i in result.issues
                ],
                recurring=[
                    voice_pb2.RecurringDifference(difference=op, words=ws)
                    for op, ws in analysis.recurring(result.issues).items()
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
    synthesizer: tts.Synthesizer,
    analyzer: analysis.Analyzer,
    address: str,
    workers: int,
    max_message_mb: int,
    preload: bool,
) -> None:
    server, health_servicer, port = build_server(
        VoiceServicer(synthesizer, analyzer),
        address,
        workers,
        max_message_mb,
    )
    set_health(health_servicer, health_pb2.HealthCheckResponse.NOT_SERVING)
    server.start()
    log.info(
        "listening on port %d (speech-to-text: CrisperWhisper %s, on %s)",
        port,
        analyzer.model_size,
        analyzer.device,
    )
    for engine in (synthesizer, analyzer):
        for spec in engine.store.missing(engine.models()):
            log.warning(
                "%s isn't installed in %s; requests that need it will fail "
                "until it is (`python -m voice_service download`)",
                spec.name,
                engine.store.root,
            )
    if preload:
        log.info("loading models…")
        for engine in (synthesizer, analyzer):
            try:
                engine.load()
            except ModelMissing as e:
                log.error("can't preload: %s", e)
        log.info("models loaded")
    set_health(health_servicer, health_pb2.HealthCheckResponse.SERVING)

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    stop.wait()
    log.info("shutting down")
    set_health(health_servicer, health_pb2.HealthCheckResponse.NOT_SERVING)
    server.stop(grace=10).wait()
