"""Step 1: lecture video -> transcript with timestamps.

YouTube link or local file -> audio -> Whisper -> list of timed segments.
Whisper is our "black box": everything after this file is classic NLP on text.

Usage: python src/transcribe.py <youtube link or audio/video file> [model size]
"""

import hashlib
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AUDIO_DIR = PROJECT_ROOT / "data" / "audio"
CACHE_DIR = PROJECT_ROOT / "cache" / "transcripts"
LANGUAGE = "en"


def get_youtube_id(source):
    """Return the 11-character video id of a YouTube link (no network needed)."""
    match = re.search(
        r"(?:youtu\.be/|youtube(?:-nocookie)?\.com/(?:watch\?(?:.*&)?v=|shorts/|embed/|live/))([\w-]{11})",
        source,
    )
    return match.group(1) if match else None


def file_fingerprint(path):
    """Short hash of the file content: two different 'lecture.mp4' never share a cache."""
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()[:10]


def download_audio(video_id):
    """Download only the audio track of a YouTube video. Return (audio path, title)."""
    import yt_dlp

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    options = {
        "format": "bestaudio[ext=m4a]/bestaudio",
        "outtmpl": str(AUDIO_DIR / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "fixup": "never",               # no ffmpeg: Whisper can read the raw file
        "js_runtimes": {"node": {}},    # YouTube needs a JavaScript runtime
        "quiet": True,
        "noprogress": True,
    }
    with yt_dlp.YoutubeDL(options) as downloader:
        info = downloader.extract_info(youtube_url(video_id), download=True)
        return Path(downloader.prepare_filename(info)), info["title"]


def youtube_url(video_id):
    return f"https://www.youtube.com/watch?v={video_id}"


def load_audio(path):
    """Decode any audio/video file to 16 kHz mono samples, the format Whisper expects.

    We do it with PyAV (it contains the FFmpeg libraries) because faster-whisper 1.2.1's
    own decode_audio() crashes with PyAV 19.
    """
    import av
    import numpy as np

    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    chunks = []
    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError(f"No audio track in {path}")
        for frame in container.decode(audio=0):
            chunks += [part.to_ndarray()[0] for part in resampler.resample(frame)]
    chunks += [part.to_ndarray()[0] for part in resampler.resample(None)]  # last samples
    return np.concatenate(chunks).astype(np.float32) / 32768  # 16-bit integers -> [-1, 1]


def add_cuda_dlls_to_path():
    """On Windows, Whisper's engine needs the CUDA DLLs that are shipped inside PyTorch."""
    torch_package = importlib.util.find_spec("torch")
    if sys.platform != "win32" or torch_package is None:
        return
    dll_folder = str(Path(torch_package.origin).parent / "lib")
    if dll_folder not in os.environ["PATH"]:
        os.environ["PATH"] = dll_folder + os.pathsep + os.environ["PATH"]


def run_whisper(audio, model_size, device, compute_type):
    """Transcribe the audio on one device. Return (segments, duration in seconds)."""
    from faster_whisper import WhisperModel

    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    # vad_filter = voice activity detection: skips the silences
    lazy_segments, info = model.transcribe(audio, language=LANGUAGE, vad_filter=True)

    # Whisper only does the work while we loop, so a GPU error can appear here
    segments = [
        {"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()}
        for s in lazy_segments
    ]
    return segments, round(info.duration, 2)


def transcribe_audio(audio_path, model_size):
    """Try the GPU first, and use the CPU if the GPU does not work."""
    add_cuda_dlls_to_path()
    # Decoded once, outside the try: an unreadable file is not a GPU problem
    audio = load_audio(audio_path)

    start = time.time()
    device = "cuda (int8_float16)"
    try:
        result = run_whisper(audio, model_size, "cuda", "int8_float16")
    except (RuntimeError, ValueError) as error:
        print(f"NOTICE: the GPU could not be used ({error}).")
        print("NOTICE: using the CPU instead, this will be slower.")
        start = time.time()
        device = "cpu (int8)"
        result = run_whisper(audio, model_size, "cpu", "int8")

    print(f"Device: {device}, Whisper took {time.time() - start:.1f} s")
    return result


def save_json(data, path):
    """Write to a temporary file, then rename it: an interrupted run leaves no broken cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def get_transcript(source, model_size="small"):
    """Return the transcript of a YouTube link or a local file (see docs/interfaces.md)."""
    source = str(source).strip()
    video_id = get_youtube_id(source)

    if video_id:
        name = video_id
    elif re.match(r"https?://", source):
        raise ValueError(f"Not a link to a YouTube video: {source}")
    elif Path(source).is_file():
        name = f"{Path(source).stem}_{file_fingerprint(source)}"
    else:
        raise FileNotFoundError(f"File not found: {source}")

    # Whisper is slow, so each video is transcribed only once per model size
    cache_file = CACHE_DIR / f"{name}_{model_size}.json"
    if cache_file.exists():
        print("Device: none, transcript loaded from the cache")
        return json.loads(cache_file.read_text(encoding="utf-8"))

    if video_id:
        audio_path, title = download_audio(video_id)
    else:
        audio_path, title = Path(source), Path(source).stem

    segments, duration = transcribe_audio(audio_path, model_size)
    transcript = {
        "title": title,
        "source": source,
        "url": youtube_url(video_id) if video_id else None,
        "language": LANGUAGE,
        "duration": duration,
        "segments": segments,
    }
    save_json(transcript, cache_file)
    return transcript


def format_time(seconds):
    """75.4 -> '01:15' and 3675 -> '1:01:15'"""
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.stdout.reconfigure(encoding="utf-8")  # titles may contain any character

    transcript = get_transcript(*sys.argv[1:3])
    print(f"Title: {transcript['title']}")
    print(f"Duration: {format_time(transcript['duration'])}, {len(transcript['segments'])} segments")
    for segment in transcript["segments"][:8]:
        print(f"[{format_time(segment['start'])}] {segment['text']}")
