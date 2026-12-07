"""Normalize uploads, compose comparison frames and encode browser-compatible files."""

from contextlib import ExitStack
from dataclasses import dataclass
from functools import lru_cache
from fractions import Fraction
from io import BytesIO
import json
import math
from pathlib import Path
import subprocess
from time import monotonic
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from timeline import FPS, Timeline

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
MAX_SECONDS = 30
MAX_PIXELS = 3840 * 2160
MAX_BUFFER_BYTES = 200 * 1024**2


@dataclass(frozen=True)
class Clip:
    path: Path
    fps: float
    frames: int
    width: int
    height: int


@dataclass(frozen=True)
class Layout:
    zoom: float = 1.0
    x: int = 0
    y: int = 0
    date: str = ""
    comment: str = ""


def ffmpeg(*args, timeout=180):
    try:
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *map(str, args)],
                       check=True, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("動画の処理時間が上限を超えました。短い動画か縮小解像度でお試しください。") from exc
    except subprocess.CalledProcessError as exc:
        raise ValueError("FFmpegで動画を処理できませんでした。MP4の形式や解像度を確認してください。") from exc


def ingest(source: Path, path: Path) -> Clip:
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0",
               "-show_entries", "stream=avg_frame_rate,width,height,duration:format=duration",
               "-of", "json", str(source)]
    try:
        metadata = json.loads(subprocess.check_output(command, stderr=subprocess.PIPE, timeout=15))
        stream = metadata["streams"][0]
        duration = float(stream.get("duration") or metadata["format"]["duration"])
        fps = Fraction(stream["avg_frame_rate"])
        width, height = int(stream["width"]), int(stream["height"])
        if not math.isfinite(duration) or duration <= 0 or fps <= 0:
            raise ValueError
    except (KeyError, IndexError, ValueError, ZeroDivisionError, subprocess.SubprocessError) as exc:
        raise ValueError("動画として読み込めませんでした。スマホやカメラで撮影した動画ファイルを選んでください。") from exc
    if duration > MAX_SECONDS or width * height > MAX_PIXELS or max(width, height) > 4096:
        raise ValueError("1本あたり30秒以内、最大約830万画素（4Kまで）の動画を選んでください。")
    fps = min(fps, Fraction(120))
    # Normalize timestamps and bake in camera rotation before exposing frame numbers.
    ffmpeg("-threads", 2, "-i", source, "-map", "0:v:0", "-an", "-t", MAX_SECONDS,
           "-vf", f"fps={fps},pad=ceil(iw/2)*2:ceil(ih/2)*2", "-filter_threads", 2,
           "-c:v", "libx264", "-threads", 2, "-preset", "ultrafast", "-crf", 16,
           "-pix_fmt", "yuv420p", path)
    capture = cv2.VideoCapture(str(path))
    try:
        clip = Clip(path, capture.get(cv2.CAP_PROP_FPS), int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
                    int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if not capture.isOpened() or clip.frames < 10 or clip.fps <= 0:
            raise ValueError("映像を読み込めませんでした。10コマ以上の動画を選んでください。")
        return clip
    finally:
        capture.release()


class Reader:
    def __init__(self, clip: Clip):
        self.capture = cv2.VideoCapture(str(clip.path), cv2.CAP_FFMPEG,
                                        [cv2.CAP_PROP_N_THREADS, 2])
        self.index = -1
        self.current = None

    def __enter__(self):
        if not self.capture.isOpened():
            self.capture.release()
            raise ValueError("動画を開けませんでした。")
        return self

    def __exit__(self, *args):
        self.capture.release()

    def frame(self, index: int) -> np.ndarray:
        if self.index == index:
            return self.current
        if index < self.index or index - self.index > 24:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        else:
            for _ in range(self.index + 1, index):
                if not self.capture.grab():
                    raise ValueError(f"{index + 1}コマ目まで読み込めませんでした。")
        ok, self.current = self.capture.read()
        if not ok:
            raise ValueError(f"{index + 1}コマ目を読み込めませんでした。")
        self.index = index
        return self.current


def panel_size(clips: tuple[Clip, Clip], reduced: bool) -> tuple[int, int]:
    width = max(clip.width for clip in clips)
    height = max(clip.height for clip in clips)
    scale = min(1, 640 / width, 540 / height) if reduced else 1
    return max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2)


def fit(frame: np.ndarray, size: tuple[int, int], layout: Layout) -> np.ndarray:
    width, height = size
    source_h, source_w = frame.shape[:2]
    scale = min(width / source_w, height / source_h) * layout.zoom
    scaled_w, scaled_h = max(1, round(source_w * scale)), max(1, round(source_h * scale))
    x = (width - scaled_w) // 2 + round(abs(width - scaled_w) * layout.x / 200) if scaled_w > width else (width - scaled_w) // 2
    y = (height - scaled_h) // 2 + round(abs(height - scaled_h) * layout.y / 200) if scaled_h > height else (height - scaled_h) // 2
    left, top = max(0, x), max(0, y)
    right, bottom = min(width, x + scaled_w), min(height, y + scaled_h)
    # Render directly into the panel, so zooming a 4K clip does not allocate a larger intermediate frame.
    transform = np.array([[scaled_w / source_w, 0, x - left], [0, scaled_h / source_h, y - top]])
    canvas = np.full((height, width, 3), (23, 19, 16), dtype=np.uint8)
    canvas[top:bottom, left:right] = cv2.warpAffine(
        frame, transform, (right - left, bottom - top), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return canvas


@lru_cache(maxsize=8)
def font(size):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except OSError:
        return ImageFont.load_default(size=size)


def title_strip(size, labels, layouts):
    width, height = size
    text_size = max(10, min(34, width // 20, height // 12))
    label_font = font(text_size)
    strip_height = text_size * 6
    image = Image.new("RGB", (width * 2, strip_height), "#202633")
    draw = ImageDraw.Draw(image)
    draw.line((width, 0, width, strip_height), fill="#101319", width=2)

    for index, (label, layout) in enumerate(zip(labels, layouts)):
        lines = [label + (f"  {layout.date}" if layout.date else "")]
        remaining = layout.comment
        for _ in range(2):
            if not remaining:
                break
            line = ""
            while remaining and label_font.getlength(line + remaining[0]) <= width - text_size:
                line += remaining[0]
                remaining = remaining[1:]
            lines.append(line)
        if remaining:
            line = lines[-1]
            while line and label_font.getlength(line + "…") > width - text_size:
                line = line[:-1]
            lines[-1] = line + "…"
        for row, line in enumerate(lines):
            draw.text((index * width + text_size // 2, text_size // 2 + row * text_size * 1.7),
                      line, font=label_font, fill="#4FD9C2" if row == 0 else "#F0F4F8")
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


class Composer:
    def __init__(self, size, layouts, caption=True):
        self.size = size
        self.layouts = layouts
        # caption=False omits the bottom strip so the two videos fill the whole frame.
        self.strip = (title_strip(size, ("レッスン前", "レッスン後"), layouts) if caption
                      else np.zeros((0, size[0] * 2, 3), dtype=np.uint8))

    def compare(self, frames):
        panels = [fit(frame, self.size, layout) for frame, layout in zip(frames, self.layouts)]
        return np.vstack((np.hstack(panels), self.strip))


def render_mp4(path: Path, clips, composer: Composer, timeline: Timeline):
    width, height = composer.size
    command = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo",
               "-pixel_format", "bgr24", "-video_size", f"{width * 2}x{height + len(composer.strip)}",
               "-framerate", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-preset", "veryfast", "-threads", "2", "-crf", "21", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", "-fs", str(MAX_BUFFER_BYTES), str(path)]
    indexes = [np.clip(np.rint(times * clip.fps).astype(int), 0, clip.frames - 1)
               for times, clip in zip(timeline.seconds, clips)]
    deadline = monotonic() + 180
    with ExitStack() as stack:
        readers = [stack.enter_context(Reader(clip)) for clip in clips]
        with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL) as encoder:
            try:
                for step in zip(*indexes):
                    if monotonic() >= deadline:
                        raise subprocess.TimeoutExpired("ffmpeg", 180)
                    picture = composer.compare([reader.frame(int(index)) for reader, index in zip(readers, step)])
                    encoder.stdin.write(memoryview(picture))
                encoder.stdin.close()
                if encoder.wait(timeout=max(1, deadline - monotonic())):
                    raise ValueError("比較MP4を書き出せませんでした。縮小解像度でお試しください。")
            except (BrokenPipeError, subprocess.TimeoutExpired) as exc:
                raise ValueError("MP4の容量または処理時間の上限に達しました。縮小解像度でお試しください。") from exc
            finally:
                if encoder.poll() is None:
                    encoder.kill()
    metadata = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                "stream=nb_frames", "-of", "csv=p=0", str(path)]
    try:
        encoded_frames = int(subprocess.check_output(metadata, stderr=subprocess.PIPE, timeout=15))
    except (ValueError, subprocess.SubprocessError) as exc:
        raise ValueError("書き出したMP4を読み込めませんでした。") from exc
    if encoded_frames != len(indexes[0]) or path.stat().st_size >= MAX_BUFFER_BYTES:
        raise ValueError("MP4の容量上限に達しました。縮小解像度でお試しください。")


def repeat_mp4(source: Path, path: Path, times: int):
    """Play the same comparison ``times`` times in a row inside one MP4 (no re-encoding)."""
    ffmpeg("-stream_loop", max(0, times - 1), "-i", source, "-c", "copy", "-movflags", "+faststart",
           "-fs", MAX_BUFFER_BYTES, path)
    if path.stat().st_size >= MAX_BUFFER_BYTES:
        raise ValueError("MP4の容量上限に達しました。繰り返し回数を減らすか、縮小解像度でお試しください。")


def render_gif(mp4: Path, gif: Path):
    palette = gif.with_name("palette.png")
    filters = "fps=15"
    ffmpeg("-threads", 2, "-i", mp4, "-filter_threads", 2,
           "-vf", filters + ",palettegen=stats_mode=diff", "-frames:v", 1, "-update", 1, palette)
    ffmpeg("-threads", 2, "-i", mp4, "-i", palette, "-filter_complex_threads", 2,
           "-lavfi", f"[0:v]{filters}[frames];[frames][1:v]paletteuse=diff_mode=rectangle",
           "-loop", 0, "-fs", MAX_BUFFER_BYTES, gif)
    if gif.stat().st_size >= MAX_BUFFER_BYTES:
        raise ValueError("GIFの容量上限に達しました。縮小解像度でお試しください。")


def render_stills(clips, composer, positions):
    output = BytesIO()
    with ExitStack() as stack, ZipFile(output, "w") as archive:
        readers = [stack.enter_context(Reader(clip)) for clip in clips]
        for point, step in enumerate(zip(*positions), start=1):
            image = composer.compare([reader.frame(index) for reader, index in zip(readers, step)])
            ok, png = cv2.imencode(".png", image)
            if not ok:
                raise ValueError(f"P{point}の静止画を書き出せませんでした。")
            if output.tell() + png.nbytes >= MAX_BUFFER_BYTES:
                raise ValueError("静止画の容量上限に達しました。縮小解像度でお試しください。")
            archive.writestr(f"P{point:02}.png", png.tobytes())
    return output.getvalue()
