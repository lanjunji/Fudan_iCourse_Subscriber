"""Choose a published playback audio track for an explicitly requested repair."""

import json
import math
import subprocess
from dataclasses import dataclass

from src.data.database import SPARSE_TRANSCRIPT_MAX_LENGTH


@dataclass(frozen=True)
class AudioTrack:
    url: str
    headers: str
    index: int
    channel: int | None


def _probe(url: str, headers: str) -> tuple[float, list[dict]]:
    cmd = [
        "ffprobe", "-v", "error", "-rw_timeout", "10000000",
        "-headers", headers, "-select_streams", "a",
        "-show_entries", "format=duration:stream=index,channels",
        "-of", "json", url,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, check=True, timeout=15)
        info = json.loads(result.stdout)
    except (subprocess.SubprocessError, ValueError):
        return 0.0, []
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


def _sample_score(transcriber, track: AudioTrack, offsets: tuple[float, ...]) -> int:
    score = 0
    for offset in offsets:
        try:
            segments = transcriber.transcribe_sample(
                track.url, track.headers, track.index, offset, channel=track.channel
            )
        except subprocess.TimeoutExpired:
            continue
        score += _speech_length(segments)
    return score


def recover_audio_transcript(client, transcriber, reporter, course_id: str, sub_id: str):
    """Sample published audio candidates and retry full ASR on promising tracks."""
    urls = client.get_published_video_urls(course_id, sub_id)
    ranked = []
    for source_number, source in enumerate(urls, start=1):
        url, headers = client.get_stream_params(source)
        duration, streams = _probe(url, headers)
        reporter.info(f"    [Repair] Playback source {source_number}: {len(streams)} audio tracks.")
        offsets = (duration * 0.25, duration * 0.55) if duration > 40 else (0.0,)
        for stream in streams[:4]:
            index = stream["index"]
            track = AudioTrack(url, headers, index, None)
            score = _sample_score(transcriber, track, offsets)
            if score >= 12 or stream.get("channels", 0) < 2:
                ranked.append((score, source_number, track))
                continue
            # Stereo downmix can hide speech present on an individual channel.
            for channel in (0, 1):
                track = AudioTrack(url, headers, index, channel)
                score = _sample_score(transcriber, track, offsets)
                ranked.append((score, source_number, track))

    ranked.sort(key=lambda candidate: candidate[0], reverse=True)
    for score, source_number, track in ranked[:2]:
        if score < 12:
            break
        reporter.info(
            f"    [Repair] Trying source {source_number}, audio track {track.index}, "
            f"channel {track.channel}, sample speech characters {score}."
        )
        try:
            transcript, segments = transcriber.transcribe_url(
                track.url, timeout=1800, http_headers=track.headers,
                audio_track=track.index, channel=track.channel,
            )
        except (RuntimeError, TimeoutError) as exc:
            # ffmpeg exceptions can contain signed source URLs.
            reporter.info(f"    [Repair] Full transcription failed ({type(exc).__name__}).")
            continue
        if _speech_length(segments) > SPARSE_TRANSCRIPT_MAX_LENGTH:
            return transcript, segments
    return None
