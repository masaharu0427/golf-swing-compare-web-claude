"""Estimate swing landmarks from a single golfer's pose and hand trajectory.

Two passes: a coarse pass (about 25 samples per second) over the selected range
finds the swing, then a dense pass over every frame of the swing refines all ten
positions so that fast phases such as impact are not quantised to 40 ms steps.
"""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from video import Reader

COARSE_RATE = 25          # samples per second for the first pass
DENSE_MAX_RATE = 120      # cap for the refinement pass
VISIBILITY = 0.45
SHOULDER_LEVEL = 0.18     # hands above this (torso units below the shoulder line) count as "above the shoulders"


def _track(clip, frames, left_handed):
    """Return per-frame hand position relative to the shoulders, in torso lengths (NaN where not found)."""
    import mediapipe as mp  # the legacy Pose wheel ships its model, so no download is needed

    if not hasattr(mp, "solutions"):
        # mediapipe 0.10.30 and later dropped the legacy Pose API; requirements.txt pins 0.10.21.
        raise ImportError(f"mediapipe {getattr(mp, '__version__', '')} には骨格解析の機能がありません。"
                          "requirements.txt の mediapipe==0.10.21 と Python 3.12 で動かしてください。")

    lead, trail = (16, 15) if left_handed else (15, 16)
    values = np.full((len(frames), 3), np.nan)
    aspect = clip.width / clip.height
    with Reader(clip) as reader, mp.solutions.pose.Pose(model_complexity=1, enable_segmentation=False) as pose:
        for row, index in enumerate(frames):
            frame = reader.frame(int(index))
            scale = min(1, 640 / max(frame.shape[:2]))
            if scale < 1:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if result.pose_landmarks is None:
                continue
            marks = result.pose_landmarks.landmark
            body = [marks[i] for i in (11, 12, 23, 24)]
            if min(p.visibility for p in body) < VISIBILITY:
                continue
            # Both hands hold the grip, so use whichever wrists are visible (both when possible).
            # This keeps tracking alive when the lead wrist hides behind the body at the top.
            hands = [marks[i] for i in (lead, trail) if marks[i].visibility >= VISIBILITY]
            if not hands:
                continue
            point = lambda p: np.array((p.x * aspect, p.y, p.z * aspect))
            shoulder = (point(body[0]) + point(body[1])) / 2
            hip = (point(body[2]) + point(body[3])) / 2
            torso = max(np.linalg.norm(shoulder[:2] - hip[:2]), 0.03)
            hand = np.mean([point(p) for p in hands], axis=0)
            values[row] = (hand - shoulder) / torso
    return values


def _fill(frames, values, rate, strict):
    good = np.flatnonzero(np.isfinite(values[:, 0]))
    max_gap = max(4, round(rate * 0.16)) if strict else max(6, round(rate * 0.25))
    if len(good) < max(20, len(frames) * 0.7) or np.max(np.diff(good), initial=0) > max_gap:
        raise ValueError("骨格を十分に検出できませんでした。手動でポジションを設定できます。")
    samples = np.arange(good[0], good[-1] + 1)
    hands = np.column_stack([np.interp(samples, good, values[good, axis]) for axis in range(3)])
    hands = gaussian_filter1d(hands, sigma=max(1.0, 0.035 * rate), axis=0)
    return frames[samples], hands


def estimate_positions(clip, bounds, rear, left_handed):
    start, end = bounds
    stride = max(1, round(clip.fps / COARSE_RATE))
    frames = np.arange(start, end + 1, stride)
    if len(frames) < 20:
        raise ValueError("骨格解析には、スイング全体を含む長めの使用範囲が必要です。")
    rate = clip.fps / stride
    frames, hands = _fill(frames, _track(clip, frames, left_handed), rate, strict=True)
    coarse = infer_from_trajectory(frames, hands, rear, rate)

    # Refine on every frame from just before address to just after the finish.
    dense_stride = max(1, round(clip.fps / DENSE_MAX_RATE))
    margin = round(clip.fps * 0.3)
    first, last = max(start, coarse[0] - margin), min(end, coarse[-1] + margin)
    dense = np.arange(first, last + 1, dense_stride)
    if dense_stride >= stride or len(dense) < 20:
        return coarse
    try:
        dense_rate = clip.fps / dense_stride
        dense, dense_hands = _fill(dense, _track(clip, dense, left_handed), dense_rate, strict=False)
        return infer_from_trajectory(dense, dense_hands, rear, dense_rate)
    except ValueError:
        return coarse


def _first(mask, begin, end):
    """First index in [begin, end) where mask is true, or None."""
    hits = np.flatnonzero(mask[begin:end])
    return begin + int(hits[0]) if len(hits) else None


def infer_from_trajectory(indexes, hands, rear, rate=COARSE_RATE):
    """Return frame numbers of P1..P10 from a hand trajectory.

    ``hands[:, 1]`` is the hand height below the shoulder line in torso lengths
    (positive = lower, image y points down). Address is about +1, the top about -0.5.
    """
    count = len(indexes)
    height = hands[:, 1]
    speed = np.linalg.norm(np.gradient(hands[:, :2], axis=0), axis=1)
    above = height < SHOULDER_LEVEL
    still_run = max(2, round(rate * 0.12))

    search = 1
    while search < count:
        # Backswing: the hands rise above the shoulders, then come back down towards address height.
        rise = _first(above, search, count)
        if rise is None:
            break
        back_down = _first(height > 0.5, rise, count)
        if back_down is None:
            break
        search = back_down + 1
        top = rise + int(np.argmin(height[rise:back_down]))

        # Address: walk back from the rise while the hands keep getting lower, and stop once they
        # have been settled for a moment. P1 is the last settled frame before the takeaway, so
        # walking around and waggles earlier in the clip are ignored.
        best, settled = rise, 0
        for i in range(rise - 1, -1, -1):
            if height[i] > height[best] + 0.02:
                best, settled = i, 0
            elif height[i] < height[best] - 0.04:
                break
            else:
                settled += 1
                if settled >= still_run * 2:
                    break
        address = max(i for i in range(best, rise) if height[i] >= height[best] - 0.02)
        h_address, h_top = height[address], height[top]
        if h_address - h_top < 0.55 or top - address < 4:
            continue

        # Impact: in the downswing window before the hands rise again for the follow-through,
        # the frame where the hands come closest to where they were at address.
        follow_rise = _first(above, back_down, count) or count
        window = np.arange(top + 1, follow_rise)
        window = window[height[window] >= h_address - 0.35]
        if not len(window):
            continue
        weights = np.array([0.5, 1.5, 0.10]) if rear else np.array([1, 1.2, 0.05])
        distance = np.linalg.norm((hands - hands[address]) * weights, axis=1)
        impact = int(window[np.argmin(distance[window])])
        if distance[impact] > 0.85 or impact >= count - 3:
            continue

        # Levels between address and top: P2/P6/P8 (shaft parallel) and P3/P5/P9 (arm parallel).
        level2 = h_top + 0.8 * (h_address - h_top)
        level3 = h_top + 0.35 * (h_address - h_top)
        p3 = _first(height <= level3, address + 1, top) or (address + top) // 2
        p2 = _first(height <= level2, address + 1, p3) or (address + p3) // 2
        p5 = _first(height >= level3, top + 1, impact) or (top + impact) // 2
        p6 = _first(height >= level2, p5 + 1, impact) or (p5 + impact) // 2
        p8 = _first(height <= level2, impact + 1, count)
        p9 = _first(height <= level3, (p8 or impact) + 1, count)
        if p8 is None or p9 is None:
            continue
        # Finish: the hands settle after the follow-through; otherwise their highest point.
        follow_top = p9 + int(np.argmin(height[p9:]))
        slow = speed < 0.08 * np.max(speed[address:p9 + 1])
        p10 = None
        for i in range(p9 + 1, count - still_run + 1):
            if slow[i:i + still_run].all():
                p10 = i
                break
        if p10 is None or p10 > follow_top + still_run * 3:
            p10 = follow_top

        points = [address, p2, p3, top, p5, p6, impact, p8, p9, p10]
        for i in range(1, 10):  # keep strictly increasing order
            points[i] = max(points[i], points[i - 1] + 1)
        if points[-1] >= count:
            continue
        return [int(indexes[i]) for i in points]
    raise ValueError("トップとインパクトを推定できませんでした。使用範囲を見直すか、手動で設定してください。")
