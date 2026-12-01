"""Extract one selected video or Bilibili part, retaining the language of each utterance."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from zhconv import convert


def read_segments(raw, duration):
    segments = []
    for line in raw.read_text("utf8", errors="replace").splitlines():
        match = re.fullmatch(r'\{"start":(\d+),"end":(\d+),"text":"(.*)"\}', line.strip())
        if not match:
            continue
        start = int(match[1]) / 1000
        text = convert(match[3].replace('\\"', '"').replace("\ufffd", "").strip(), "zh-cn")
        if start >= duration or not text or not re.search(r"\w", text):
            continue
        if re.fullmatch(r"[\[(（【]\s*(?:字幕[:：].*|音乐|音楽|music|silence|applause)\s*[\])）】]", text, re.I):
            continue
        row = [round(start, 1), text]
        if not segments or segments[-1] != row:
            segments.append(row)
    return sorted(segments, key=lambda row: row[0])


def transcribe(key, work):
    match = re.fullmatch(r"(BV[A-Za-z0-9]{10}|[0-9]{12,24})-p([1-9]\d{0,3})", key)
    if not match:
        raise ValueError("Invalid video")
    video_id, part = match.groups()
    bili = video_id.startswith("BV")
    if not bili and part != "1":
        raise ValueError("Invalid Douyin part")
    source = ("https://www.bilibili.com/video/" + video_id + "/?p=" + part if bili else
              "https://www.douyin.com/video/" + video_id)
    cache = work / "speech-cache"
    cache.mkdir(exist_ok=True)
    result = cache / ("full-" + key + ".json")
    if result.exists():
        return
    skill = Path(os.environ.get("VIDEO_TRANSCRIBE_SKILL", work / "video-transcribe-skill"))
    with tempfile.TemporaryDirectory(dir=work) as directory:
        tmp = Path(directory)
        audio = work / "narration-audio" / (video_id + (".m4a" if bili else ".flac"))
        if part != "1" or not audio.exists():
            audio = tmp / "source.m4a"
            subprocess.run([sys.executable, str(skill / "scripts/download_audio.py"), source,
                            "--cookies", "", "-o", str(audio)], check=True, timeout=600)
        duration = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
                         "format=duration", "-of", "csv=p=0", str(audio)]))
        raw = tmp / "segments.jsonl"
        model = "ggml-small-q5_1.bin" if duration < 390 else "ggml-base.bin"
        dest = raw.relative_to(work).as_posix()
        filters = ("aresample=16000,apad=pad_dur=26,whisper=model=" + model +
                   ":language=auto:queue=25:format=json:destination=" + dest)
        print("transcribing", flush=True)
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(audio), "-vn",
                        "-af", filters, "-f", "null", "-"], cwd=work, check=True,
                       timeout=max(600, duration * 3))
        segments = read_segments(raw, duration) if raw.exists() else []
        record = {"source": source, "duration": round(duration),
                  "method": "Whisper 本机转写", "segments": segments}
        staged = tmp / "record.json"
        staged.write_text(json.dumps(record, ensure_ascii=False), encoding="utf8")
        staged.replace(result)


if __name__ == "__main__":
    transcribe(sys.argv[1], Path(os.environ.get("GUIDE_LOCAL_WORK", Path(__file__).resolve().parents[1] / ".local")))
