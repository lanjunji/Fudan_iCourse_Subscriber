"""Choose a published playback audio track for an explicitly requested repair."""

import json
import math
import subprocess
from dataclasses import dataclass

from src.ai.transcriber import AUDIO_NORMALIZATION_FILTER, MediaReadError, media_error_summary
from src.data.database import SPARSE_TRANSCRIPT_MAX_LENGTH


@dataclass(frozen=True)
class AudioTrack:
    url: str
    headers: str
    index: int
    channel: int | None


def _probe(url: str, headers: str) -> tuple[float, list[dict]]:
    cmd = [
        "ffprobe", "-v", "warning", "-rw_timeout", "10000000",
        "-headers", headers, "-select_streams", "a",
        "-show_entries", "format=duration:stream=index,channels",
        "-of", "json", url,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, check=True, timeout=15)
        info = json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        raise MediaReadError("track probe timed out") from None
    except subprocess.CalledProcessError as exc:
        raise MediaReadError(media_error_summary(exc.stderr, exc.returncode)) from None
    except ValueError:
        raise MediaReadError("invalid track metadata") from None
    try:
        duration = float(info.get("format", {}).get("duration", 0))
    except (TypeError, ValueError):
        duration = 0.0
    return duration if math.isfinite(duration) else 0.0, info.get("streams", [])


def _speech_length(segments: list[dict]) -> int:
    # The transcriber inserts gap warnings as synthetic segments.
    return sum(
        sum(char.isalnum() for char in segment["text"])
        for segment in segments
        if not segment["text"].lstrip().startswith("[注意")
    )


def _sample_score(transcriber, reporter, source_number: int, track: AudioTrack,
                  offsets: tuple[float, ...]) -> int:
    score = 0
    decoded_sample = False
    for offset in offsets:
        if offset == 0 and decoded_sample:
            break
        sample = (
            f"source {source_number}, track {track.index}, "
            f"channel {track.channel}, offset {offset:.0f}s"
        )
        try:
            segments = transcriber.transcribe_sample(
                track.url, track.headers, track.index, offset,
                channel=track.channel, normalize=True,
            )
        except MediaReadError as exc:
            reporter.info(f"    [Repair] Sample {sample}: {exc}.")
            if str(exc) == "HTTP 403":
                raise
            continue
        decoded_sample = True
        chars = _speech_length(segments)
        reporter.info(f"    [Repair] Sample {sample}: decoded, {chars} speech characters.")
        score += chars
    return score


def _transcribe_regular_source(client, downloader, transcriber, reporter, course_id, sub_id, url):
    reporter.info("    [Repair] Reading first published source with the regular audio downloader.")
    handle = None
    try:
        downloader.schedule(
            client, course_id, sub_id, video_url=url, audio_filter=AUDIO_NORMALIZATION_FILTER
        )
        handle = downloader.get(sub_id)
        if handle is None:
            reporter.info("    [Repair] Regular audio downloader did not start.")
            return None
        transcript, segments = transcriber.transcribe_tail(
            handle.path, handle.process, handle.stderr_chunks, timeout=1800
        )
    except (RuntimeError, TimeoutError, OSError) as exc:
        reason = type(exc).__name__
        if handle is not None:
            exit_code = handle.process.poll()
            if exit_code:
                reason = media_error_summary(b"".join(handle.stderr_chunks), exit_code)
        reporter.info(f"    [Repair] Regular audio read failed ({reason}).")
        return None
    finally:
        downloader.release(sub_id)

    chars = _speech_length(segments)
    reporter.info(f"    [Repair] Regular audio transcription: {chars} speech characters.")
    return (transcript, segments) if chars > SPARSE_TRANSCRIPT_MAX_LENGTH else None


def _rank_source(transcriber, reporter, source_number, url, headers, duration, streams):
    ranked = []
    offsets = (duration * 0.25, duration * 0.55, 0.0) if duration > 40 else (0.0,)
    for stream in streams[:4]:
        index = stream["index"]
        track = AudioTrack(url, headers, index, None)
        score = _sample_score(transcriber, reporter, source_number, track, offsets)
        ranked.append((score, source_number, track))
        if score >= 12 or stream.get("channels", 0) < 2:
            continue
        # Stereo downmix can hide speech present on an individual channel.
        for channel in (0, 1):
            track = AudioTrack(url, headers, index, channel)
            score = _sample_score(transcriber, reporter, source_number, track, offsets)
            ranked.append((score, source_number, track))
    return ranked


def recover_audio_transcript(client, downloader, transcriber, reporter, course_id: str, sub_id: str):
    """Try the regular download path first, then alternate published tracks."""
    urls = client.get_published_video_urls(course_id, sub_id)
    if not urls:
        return None
    recovered = _transcribe_regular_source(
        client, downloader, transcriber, reporter, course_id, sub_id, urls[0]
    )
    if recovered is not None:
        return recovered

    ranked = []
    for source_number, source in enumerate(urls[1:], start=2):
        url, headers = client.get_stream_params(source)
        try:
            duration, streams = _probe(url, headers)
        except MediaReadError as exc:
            reporter.info(f"    [Repair] Playback source {source_number}: probe failed ({exc}).")
            continue
        reporter.info(f"    [Repair] Playback source {source_number}: {len(streams)} audio tracks.")
        try:
            ranked.extend(_rank_source(
                transcriber, reporter, source_number, url, headers, duration, streams
            ))
        except MediaReadError:
            # Stop retrying a source that explicitly denied access.
            continue

    ranked.sort(key=lambda candidate: candidate[0], reverse=True)
    for score, source_number, track in ranked[:2]:
        if score < 12:
            reporter.info("    [Repair] Weak or unavailable samples; reading from the start.")
        reporter.info(
            f"    [Repair] Trying source {source_number}, audio track {track.index}, "
            f"channel {track.channel}, sample speech characters {score}."
        )
        try:
            transcript, segments = transcriber.transcribe_url(
                track.url, timeout=1800, http_headers=track.headers,
                audio_track=track.index, channel=track.channel, normalize=True,
            )
        except (RuntimeError, TimeoutError, subprocess.TimeoutExpired) as exc:
            # ffmpeg exceptions can contain signed source URLs.
            reporter.info(f"    [Repair] Full transcription failed ({type(exc).__name__}).")
            continue
        chars = _speech_length(segments)
        reporter.info(f"    [Repair] Full transcription: {chars} speech characters.")
        if chars > SPARSE_TRANSCRIPT_MAX_LENGTH:
            return transcript, segments
    return None
