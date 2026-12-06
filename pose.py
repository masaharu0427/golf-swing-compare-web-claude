"""Estimate swing landmarks from a single golfer's pose and wrist trajectory."""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from video import Reader


def estimate_positions(clip, bounds, rear, left_handed):
    # The legacy Pose wheel includes the Full model, so analysis needs no model download.
    import mediapipe as mp

    start, end = bounds
    stride = max(1, round(clip.fps / 25))
    indexes = np.arange(start, end + 1, stride)
    if len(indexes) < 20:
        raise ValueError("骨格解析には、スイング全体を含む長めの使用範囲が必要です。")

    lead = 16 if left_handed else 15
    joints = [lead, 11, 12, 23, 24]
    values = np.full((len(indexes), 3), np.nan)
    with Reader(clip) as reader, mp.solutions.pose.Pose(model_complexity=1, enable_segmentation=False) as pose:
        for row, index in enumerate(indexes):
            frame = reader.frame(int(index))
            scale = min(1, 640 / max(frame.shape[:2]))
            if scale < 1:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if result.pose_landmarks is None:
                continue
            landmarks = [result.pose_landmarks.landmark[i] for i in joints]
            if min(point.visibility for point in landmarks) < 0.45:
                continue
            coords = np.array([(p.x * clip.width / clip.height, p.y, p.z * clip.width / clip.height)
                               for p in landmarks])
            shoulder = coords[1:3].mean(axis=0)
            hip = coords[3:5].mean(axis=0)
            torso = max(np.linalg.norm(shoulder[:2] - hip[:2]), 0.03)
            values[row] = (coords[0] - shoulder) / torso

    good = np.flatnonzero(np.isfinite(values[:, 0]))
    if len(good) < len(indexes) * 0.7 or np.max(np.diff(good), initial=0) > max(4, len(indexes) // 10):
        raise ValueError("骨格を十分に検出できませんでした。手動でポジションを設定できます。")
    samples = np.arange(good[0], good[-1] + 1)
    wrists = np.column_stack([np.interp(samples, good, values[good, axis]) for axis in range(3)])
    wrists = gaussian_filter1d(wrists, sigma=1.1, axis=0)
    indexes = indexes[samples]
    return infer_from_trajectory(indexes, wrists, rear)


def infer_from_trajectory(indexes, wrists, rear):
    count = len(indexes)
    height = wrists[:, 1]
    # Address is the relatively low wrist before the first rise above shoulder level.
    peaks = np.flatnonzero((height[1:-1] <= height[:-2]) & (height[1:-1] < height[2:])) + 1
    candidates = peaks[(peaks >= 4) & (peaks < count * 0.8) & (height[peaks] < 0.18)]
    separation = max(1, (count - 10) // 80)
    for top in candidates:
        address = int(np.argmax(height[:top - 2]))
        if height[address] - height[top] < 0.55 or top - address < 4 * separation:
            continue
        # Depth can be noisy in a down-the-line view, so weight vertical alignment more.
        projection = np.array([0.5, 1.5, 0.10]) if rear else np.array([1, 1.2, 0.05])
        distance = np.linalg.norm((wrists - wrists[address]) * projection, axis=1)
        candidates_after = np.flatnonzero(
            (np.arange(count) >= top + 3 * separation)
            & (np.arange(count) < count - 3 * separation)
            & (height >= height[address] - 0.35)
        )
        if not len(candidates_after):
            continue
        impact = int(candidates_after[np.argmin(distance[candidates_after])])
        if distance[impact] > 0.85:
            continue
        finish_candidates = height[impact + 2 * separation:]
        follow_peak = impact + 2 * separation + int(np.argmin(finish_candidates))
        if height[impact] - height[follow_peak] < 0.35:
            continue
        stop = min(count - 1, max(follow_peak, impact + 3 * separation) + separation)
        if stop - impact < 3:
            continue
        anchors = [(address, top, 3), (top, impact, 3), (impact, stop, 3)]
        points = [int(indexes[address])]
        for segment, (begin, end, steps) in enumerate(anchors):
            if segment == 0:
                p3 = min(range(begin + 2, end), key=lambda i: abs(height[i] - 0.1))
                p2 = min(range(begin + 1, p3), key=lambda i: abs(height[i] - 0.55))
                estimates = (p2, p3, end)
            elif segment == 1:
                p5 = min(range(begin + 1, end - 1), key=lambda i: abs(height[i] - 0.1))
                p6 = min(range(p5 + 1, end), key=lambda i: abs(height[i] - 0.55))
                estimates = (p5, p6, end)
            else:
                estimates = tuple(np.rint(np.linspace(begin, end, steps + 1)[1:]).astype(int))
            points.extend(int(indexes[index]) for index in estimates)
        return points
    raise ValueError("トップとインパクトを推定できませんでした。使用範囲を見直すか、手動で設定してください。")
