"""Frame-accurate synchronization on a shared 30 fps output timeline."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator

FPS = 30
KEY_POINTS = (0, 3, 6, 9)
MODES = {
    "none": (),
    "impact": (6,),
    "key": KEY_POINTS,
    "all": tuple(range(10)),
}


@dataclass(frozen=True)
class Timeline:
    seconds: tuple[np.ndarray, np.ndarray]
    anchors: dict[int, int]


def build_timeline(
    positions: tuple[list[int], list[int]],
    rates: tuple[float, float],
    bounds: tuple[tuple[int, int], tuple[int, int]],
    mode: str,
    speed: float,
    pause: tuple[int, int] | None = None,
) -> Timeline:
    points = MODES[mode]
    start, end = (np.array([bound[i] / rate for bound, rate in zip(bounds, rates)]) for i in (0, 1))
    landmarks = np.array([np.array(frames) / rate for frames, rate in zip(positions, rates)])
    match = landmarks[:, points] if points else None
    if match is not None:
        if np.any(match < start[:, None]) or np.any(match > end[:, None]):
            raise ValueError("同期ポイントを動画の使用範囲内に設定してください。")
        if np.any(np.diff(match, axis=1) <= 0):
            raise ValueError("同期ポイントを時間順に、異なるコマに設定してください。")

    anchors = {}
    if len(points) <= 1:
        offsets = np.zeros(2)
        if points:
            lead = match[:, 0] - start
            impact_frame = int(np.ceil(max(lead) * FPS / speed - 1e-9))
            offsets = impact_frame * speed / FPS - lead
            anchors[points[0]] = impact_frame
        else:
            impact_frame = 0
        # In impact-only mode, round the two sides of the anchor independently.
        duration = max(offsets + end - start)
        ticks = np.arange(max(impact_frame, int(np.ceil(duration * FPS / speed - 1e-9))) + 1)
        samples = np.clip(start[:, None] + ticks * speed / FPS - offsets[:, None],
                          start[:, None], end[:, None])
    else:
        before = int(np.ceil(max(match[:, 0] - start) * FPS / speed - 1e-9))
        after = int(np.ceil(max(end - match[:, -1]) * FPS / speed - 1e-9))
        segment_frames = np.maximum(1, np.rint(np.diff(match, axis=1).mean(axis=0) * FPS / speed)).astype(int)
        knots = before + np.r_[0, np.cumsum(segment_frames)]
        anchors = dict(zip(points, knots.tolist()))
        ticks = np.arange(knots[-1] + after + 1)
        samples = np.empty((2, len(ticks)))
        for index in range(2):
            intervals = PchipInterpolator(knots, match[index])
            center = (ticks >= knots[0]) & (ticks <= knots[-1])
            samples[index, center] = intervals(ticks[center])
            # Lead-in and tail use original speed. Shorter sides hold at the trim boundary.
            samples[index, :before] = np.maximum(start[index], match[index, 0] + (ticks[:before] - before) * speed / FPS)
            samples[index, knots[-1] + 1:] = np.minimum(
                end[index], match[index, -1] + (ticks[knots[-1] + 1:] - knots[-1]) * speed / FPS
            )

    if pause is not None:
        position, seconds = pause
        if not start[0] <= landmarks[0, position] <= end[0]:
            raise ValueError("静止するポジションを左動画の使用範囲内に設定してください。")
        frame = anchors.get(position)
        if frame is None:
            frame = int(np.argmin(np.abs(samples[0] - landmarks[0, position])))
        hold = np.repeat(samples[:, frame:frame + 1], FPS * seconds, axis=1)
        samples = np.concatenate((samples[:, :frame + 1], hold, samples[:, frame + 1:]), axis=1)
        anchors = {point: tick + (FPS * seconds if tick > frame else 0)
                   for point, tick in anchors.items()}

    return Timeline((samples[0], samples[1]), anchors)
