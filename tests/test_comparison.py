import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from pose import estimate_positions, infer_from_trajectory
from timeline import FPS, MODES, build_timeline
from video import Composer, Layout, Reader, ingest, panel_size, render_gif, render_mp4, render_stills, repeat_mp4


POSITIONS = ([2, 6, 10, 17, 21, 23, 26, 33, 41, 56],
             [3, 10, 16, 22, 25, 34, 42, 49, 53, 61])
RATES = (24.0, 30.0)
BOUNDS = ((0, 59), (0, 65))


def make_video(path, fps, size, frames, channel):
    width, height = size
    # A barcode identifies every source frame independently of its timestamp.
    with subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pixel_format", "bgr24",
         "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "-",
         "-c:v", "libx264", "-threads", "2", "-crf", "12", "-pix_fmt", "yuv420p", str(path)],
        stdin=subprocess.PIPE,
    ) as encoder:
        for index in range(frames):
            picture = np.full((height, width, 3), 20 + index * 3, dtype=np.uint8)
            picture[8:40, 8:40, channel] = 255
            for bit in range(7):
                x = width // 2 + (bit - 3) * 8
                picture[height // 2 - 6:height // 2 + 6, x - 3:x + 4] = 245 if index & (1 << bit) else 8
            encoder.stdin.write(picture.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Could not create fixture")


def read_pair(path, tick, size):
    width, height = size
    capture = cv2.VideoCapture(str(path))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, tick)
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"Could not decode frame {tick}")
        return [sum((int(frame[height // 2, x + round((bit - 3) * zoom * 8), 0]) > 128) << bit
                    for bit in range(7))
                for x, zoom in ((width // 2, 1), (width * 3 // 2, 1.2))]
    finally:
        capture.release()


class SynchronizationTests(unittest.TestCase):
    def test_all_modes_and_speeds(self):
        for mode, anchors in MODES.items():
            for speed in (0.25, 0.5, 0.75, 1.0):
                with self.subTest(mode=mode, speed=speed):
                    timeline = build_timeline(POSITIONS, RATES, BOUNDS, mode, speed)
                    self.assertEqual(tuple(timeline.anchors), anchors)
                    for side, seconds in enumerate(timeline.seconds):
                        self.assertTrue(np.all(np.diff(seconds) >= -1e-9))
                        self.assertAlmostEqual(seconds[0], 0)
                        self.assertAlmostEqual(seconds[-1], BOUNDS[side][1] / RATES[side])
                        for point, tick in timeline.anchors.items():
                            self.assertAlmostEqual(seconds[tick] * RATES[side], POSITIONS[side][point])
                        if mode in ("none", "impact"):
                            moving = np.diff(seconds[1:-1])
                            full = moving[np.isclose(moving, speed / FPS)]
                            self.assertGreater(len(full), len(moving) / 2)

    def test_pause_at_anchor_and_at_unsynced_position(self):
        for mode, point in (("key", 3), ("none", 6)):
            with self.subTest(mode=mode):
                base = build_timeline(POSITIONS, RATES, BOUNDS, mode, 0.75)
                paused = build_timeline(POSITIONS, RATES, BOUNDS, mode, 0.75, (point, 2))
                tick = base.anchors.get(point, np.argmin(abs(base.seconds[0] - POSITIONS[0][point] / RATES[0])))
                for original, frozen in zip(base.seconds, paused.seconds):
                    self.assertEqual(len(frozen), len(original) + 60)
                    np.testing.assert_allclose(frozen[tick:tick + 61], original[tick])
                if mode == "key":
                    self.assertEqual(paused.anchors[6], base.anchors[6] + 60)

    def test_bad_anchors(self):
        with self.assertRaisesRegex(ValueError, "使用範囲"):
            build_timeline(POSITIONS, RATES, ((3, 59), (0, 65)), "all", 1)
        out_of_order = POSITIONS[0].copy()
        out_of_order[3] = 1
        with self.assertRaisesRegex(ValueError, "時間順"):
            build_timeline((out_of_order, POSITIONS[1]), RATES, BOUNDS, "key", 1)

    def test_pose_trajectory_heuristic(self):
        indexes = np.arange(41)
        heights = np.interp(indexes, [0, 5, 14, 22, 31, 40], [0.9, 1, -0.7, 1, -0.5, -0.1])
        wrists = np.column_stack((np.zeros(41), heights, np.zeros(41)))
        for rear in (False, True):
            points = infer_from_trajectory(indexes, wrists, rear)
            self.assertEqual((points[0], points[3], points[6]), (5, 14, 22))
            self.assertEqual(len(points), 10)
            self.assertTrue(np.all(np.diff(points) > 0))

    def test_pose_ignores_movement_before_address(self):
        # Hands hang lower (1.2) while walking in, then settle at address (1.0) before the takeaway.
        times = [0, 10, 20, 30, 40, 52, 64, 80, 96, 110, 130]
        levels = [1.2, 0.9, 1.2, 1.0, 1.0, -0.6, 0.95, -0.7, -0.7, -0.7, -0.7]
        indexes = np.arange(131)
        wrists = np.column_stack((np.zeros(131), np.interp(indexes, times, levels), np.zeros(131)))
        points = infer_from_trajectory(indexes, wrists, False, rate=25)
        self.assertEqual((points[0], points[3], points[6]), (40, 52, 64))
        self.assertTrue(np.all(np.diff(points) > 0))


class ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.directory = Path(cls.temp.name)
        cls.clips = []
        for side, size in enumerate(((160, 120), (120, 160))):
            source = cls.directory / f"input-{side}.mp4"
            make_video(source, int(RATES[side]), size, BOUNDS[side][1] + 1, side)
            cls.clips.append(ingest(source, cls.directory / f"clip-{side}.mp4"))
        cls.clips = tuple(cls.clips)
        cls.size = panel_size(cls.clips, reduced=False)
        cls.composer = Composer(cls.size, (Layout(date="2026-12-06", comment="レッスン前"), Layout(zoom=1.2)))

    def test_full_frame_without_caption(self):
        composer = Composer(self.size, (Layout(), Layout()), caption=False)
        timeline = build_timeline(POSITIONS, RATES, BOUNDS, "key", 1)
        mp4 = self.directory / "no-caption.mp4"
        render_mp4(mp4, self.clips, composer, timeline)
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
                                "stream=width,height", "-of", "csv=p=0", str(mp4)],
                               capture_output=True, text=True, check=True).stdout.strip()
        self.assertEqual(probe, f"{self.size[0] * 2},{self.size[1]}")

    def test_repeat_mp4(self):
        timeline = build_timeline(POSITIONS, RATES, BOUNDS, "key", 1)
        single, repeated = self.directory / "single.mp4", self.directory / "repeated.mp4"
        render_mp4(single, self.clips, self.composer, timeline)
        repeat_mp4(single, repeated, 3)
        count = lambda path: int(subprocess.run(
            ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v", "-show_entries",
             "stream=nb_read_frames", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, check=True).stdout.strip())
        self.assertEqual(count(repeated), count(single) * 3)

    def test_encoded_mp4_gif_and_png(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                timeline = build_timeline(POSITIONS, RATES, BOUNDS, mode, 0.75, (6, 1))
                mp4 = self.directory / f"{mode}.mp4"
                render_mp4(mp4, self.clips, self.composer, timeline)
                command = ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(mp4)]
                stream = json.loads(subprocess.check_output(command))["streams"][0]
                self.assertEqual((stream["codec_name"], stream["pix_fmt"]), ("h264", "yuv420p"))
                self.assertEqual(int(stream["nb_frames"]), len(timeline.seconds[0]))
                ticks = [0, *timeline.anchors.values(), len(timeline.seconds[0]) - 1]
                for tick in ticks:
                    expected = [round(seconds[tick] * rate) for seconds, rate in zip(timeline.seconds, RATES)]
                    self.assertEqual(read_pair(mp4, tick, self.size), expected)
                if mode == "all":
                    impact = timeline.anchors[6]
                    self.assertEqual(read_pair(mp4, impact, self.size), read_pair(mp4, impact + FPS, self.size))
                    gif = self.directory / "swing.gif"
                    render_gif(mp4, gif)
                    with Image.open(gif) as image:
                        self.assertEqual(image.info["loop"], 0)
                        self.assertGreater(image.n_frames, 15)
                        duration = 0
                        for frame in range(image.n_frames):
                            image.seek(frame)
                            duration += image.info["duration"]
                        self.assertAlmostEqual(duration / 1000, len(timeline.seconds[0]) / FPS, delta=0.16)

        with ZipFile(BytesIO(render_stills(self.clips, self.composer, POSITIONS))) as archive:
            self.assertEqual(archive.namelist(), [f"P{point:02}.png" for point in range(1, 11)])
            with Image.open(BytesIO(archive.read("P07.png"))) as image:
                width, height = self.size
                self.assertEqual(image.width, 2 * width)
                self.assertGreater(image.height, height)
                bits = [int(image.getpixel((width // 2 + (bit - 3) * 8, height // 2))[0] > 128)
                        for bit in range(7)]
                self.assertEqual(sum(bit << shift for shift, bit in enumerate(bits)), POSITIONS[0][6])

    def test_frame_seek_and_trim(self):
        with Reader(self.clips[0]) as reader:
            for step in (0, 1, 56, 17, 2):
                self.assertAlmostEqual(float(np.median(reader.frame(step))), 20 + step * 3, delta=4)
        timeline = build_timeline(POSITIONS, RATES, ((2, 56), (3, 61)), "key", 1)
        for side, (first, last) in enumerate(((2, 56), (3, 61))):
            self.assertAlmostEqual(timeline.seconds[side][0] * RATES[side], first)
            self.assertAlmostEqual(timeline.seconds[side][-1] * RATES[side], last)

    def test_model_load_and_no_person_fallback(self):
        with self.assertRaisesRegex(ValueError, "骨格を十分に検出できません"):
            estimate_positions(self.clips[0], BOUNDS[0], False, False)


if __name__ == "__main__":
    unittest.main()
