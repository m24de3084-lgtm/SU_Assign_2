from __future__ import annotations

import subprocess
from pathlib import Path


def _run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def download_youtube_segment(
    url: str,
    start_time: str,
    duration_sec: int,
    raw_dir: str | Path,
    output_wav: str | Path,
    sample_rate: int,
) -> None:
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    temp_template = raw_dir / "source.%(ext)s"
    temp_download = raw_dir / "source_input"

    _run(
        [
            "yt-dlp",
            "-f",
            "bestaudio",
            "-o",
            str(temp_template),
            url,
        ]
    )

    candidates = sorted(raw_dir.glob("source.*"))
    if not candidates:
        raise FileNotFoundError("yt-dlp finished but no downloaded audio file was found.")

    source_path = candidates[0]
    temp_download = temp_download.with_suffix(source_path.suffix)
    if temp_download.exists():
        temp_download.unlink()
    source_path.rename(temp_download)

    Path(output_wav).parent.mkdir(parents=True, exist_ok=True)
    _run(
        [
            "ffmpeg",
            "-y",
            "-ss",
            start_time,
            "-t",
            str(duration_sec),
            "-i",
            str(temp_download),
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            str(output_wav),
        ]
    )

