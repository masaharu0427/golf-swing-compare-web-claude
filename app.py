from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
import streamlit as st

from pose import estimate_positions
from timeline import build_timeline
from video import Composer, Layout, Reader, ingest, panel_size, render_gif, render_mp4, render_stills

POINTS = (
    "アドレス", "テークバック（シャフト水平）", "バックスイング（リード腕水平）",
    "トップ", "ダウンスイング（リード腕水平）", "ダウンスイング（シャフト水平）",
    "インパクト", "フォロー（シャフト水平）", "フォロー（リード腕水平）", "フィニッシュ",
)
SYNC_LABELS = {
    "none": "同期なし",
    "impact": "インパクト（P7）のみ",
    "key": "P1・P4・P7・P10",
    "all": "P1〜P10",
}
SIDES = ("レッスン前", "レッスン後")

st.set_page_config(page_title="Golf Swing Compare", page_icon="⛳", layout="wide")
st.markdown(
    """<style>
    .block-container {max-width: 1280px; padding-top: 2.8rem;}
    [data-testid="stImage"] {display: flex; justify-content: center;}
    [data-testid="stImage"] img {max-height: 62vh; object-fit: contain;}
    video[data-testid="stVideo"] {max-height: 70vh;}
    </style>""",
    unsafe_allow_html=True,
)
st.title("Golf Swing Compare")
st.caption("レッスン前後のスイングを、同じポジションで比較。")


def load_clip(side, upload):
    key = f"clip-{side}"
    old = st.session_state.get(key)
    if upload is None:
        st.session_state.pop(key, None)
        return None
    if old is not None and old["id"] == upload.file_id:
        return old
    st.session_state.pop(key, None)
    st.session_state.pop("export", None)
    directory = TemporaryDirectory(prefix="golf-input-")
    base = Path(directory.name)
    source = base / "upload.mp4"
    try:
        source.write_bytes(upload.getbuffer())
        clip = ingest(source, base / "normalized.mp4")
        source.unlink()
    except BaseException:
        directory.cleanup()
        raise
    state = {
        "id": upload.file_id, "directory": directory, "clip": clip,
        "positions": np.rint(np.linspace(0, clip.frames - 1, 10)).astype(int).tolist(),
    }
    st.session_state[key] = state
    return state


with st.expander("動画の取り込み", expanded=True):
    columns = st.columns(2)
    states = []
    for side, column in enumerate(columns):
        with column:
            uploaded = st.file_uploader(f"{SIDES[side]}のMP4", type=["mp4"], key=f"upload-{side}")
            try:
                with st.spinner("動画を読み込み中…"):
                    states.append(load_clip(side, uploaded))
            except (ValueError, OSError, cv2.error) as exc:
                st.error(str(exc))
                states.append(None)
    angle_col, hand_col = st.columns(2)
    rear = angle_col.radio("撮影方向", ["正面", "後方"], horizontal=True) == "後方"
    left_handed = hand_col.radio("打ち方", ["右打ち", "左打ち"], horizontal=True) == "左打ち"

if any(state is None for state in states):
    st.session_state.pop("export", None)
    st.info("レッスン前と後のMP4を選んでください。各動画は30秒・100MBまでです。")
    st.stop()

clips = tuple(state["clip"] for state in states)

with st.expander("トリミング・表示・撮影情報"):
    bounds, layouts = [], []
    caption = st.toggle("動画の下に説明欄（レッスン前・後、撮影日、コメント）を入れる", value=False, key="caption")
    for side, column in enumerate(st.columns(2)):
        clip, state = clips[side], states[side]
        key = f"{side}-{state['id']}"
        with column:
            st.markdown(f"**{SIDES[side]}**")
            first, last = st.slider("使用範囲（コマ）", 1, clip.frames, (1, clip.frames), key=f"trim-{key}")
            bounds.append((first - 1, last - 1))
            zoom = st.slider("拡大縮小", 0.5, 3.0, 1.0, 0.05, key=f"zoom-{key}")
            x = st.slider("横方向の位置", -100, 100, 0, key=f"x-{key}")
            y = st.slider("縦方向の位置", -100, 100, 0, key=f"y-{key}")
            date = st.date_input("撮影日", value=None, key=f"date-{key}", disabled=not caption)
            comment = st.text_input("コメント", max_chars=72, key=f"comment-{key}", disabled=not caption)
            layouts.append(Layout(zoom, x, y, date.isoformat() if date else "", comment))

st.subheader("ポジション調整")
PREVIEW_HEIGHTS = {"小": 300, "中": 420, "大": 600, "幅いっぱい": None}
select_col, size_col = st.columns([5, 1])
with select_col:
    point = st.segmented_control("ポジション", list(range(10)), default=0,
                                 format_func=lambda index: f"P{index + 1}")
if point is None:
    point = 0
preview_height = PREVIEW_HEIGHTS[size_col.selectbox("プレビューの大きさ", list(PREVIEW_HEIGHTS), index=1,
                                                    key="preview-size")]
st.caption(f"P{point + 1}　{POINTS[point]}")
# The preview sits directly above the frame sliders, at a capped height, so both fit on one screen.
preview = st.empty()
columns = st.columns(2)


def slider_key(side, state, point):
    return f"frame-{side}-{state['id']}-{point}"


def save_frame(state, point, widget):
    state["positions"][point] = st.session_state[widget] - 1


def step_frame(state, point, widget, delta):
    frames = state["clip"].frames
    st.session_state[widget] = min(frames, max(1, state["positions"][point] + 1 + delta))
    save_frame(state, point, widget)


for side, column in enumerate(columns):
    state = states[side]
    clip = clips[side]
    widget = slider_key(side, state, point)
    with column:
        st.markdown(f"**{SIDES[side]}**")
        current = state["positions"][point]
        # Seed the slider through Session State only. Passing a default value as well makes
        # Streamlit warn once the step buttons or auto extraction have written to the same key.
        if widget not in st.session_state:
            st.session_state[widget] = current + 1
        st.slider("コマ", 1, clip.frames, key=widget,
                  on_change=save_frame, args=(state, point, widget))
        back, forward, stamp = st.columns([2, 2, 3])
        back.button("‹ 1コマ", key=f"back-{side}", disabled=current == 0,
                    on_click=step_frame, args=(state, point, widget, -1))
        forward.button("1コマ ›", key=f"forward-{side}", disabled=current == clip.frames - 1,
                       on_click=step_frame, args=(state, point, widget, 1))
        stamp.caption(f"{current / clip.fps:.3f} 秒")
        if not bounds[side][0] <= current <= bounds[side][1]:
            st.caption("このポジションは使用範囲の外にあります。")

try:
    images = []
    for state in states:
        with Reader(state["clip"]) as reader:
            images.append(reader.frame(state["positions"][point]))
    image = Composer(panel_size(clips, reduced=True), layouts, caption).compare(images)
    if preview_height is None:
        preview.image(image, channels="BGR", width="stretch")
    else:
        preview_width = round(image.shape[1] * preview_height / image.shape[0])
        preview.image(image, channels="BGR", width=preview_width)
except (ValueError, cv2.error) as exc:
    preview.error(str(exc))

with st.expander("自動抽出"):
    st.caption("骨格から10点を推定します。自動抽出後は、各ポジションをコマ送りで確認して調整してください。")
    for side, column in enumerate(st.columns(2)):
        if column.button(f"{SIDES[side]}を自動抽出", key=f"pose-{side}"):
            try:
                with st.spinner("骨格を解析中…"):
                    state = states[side]
                    state["positions"] = estimate_positions(clips[side], bounds[side], rear, left_handed)
                    for index, frame in enumerate(state["positions"]):
                        st.session_state.pop(slider_key(side, state, index), None)
                st.rerun()
            except (ValueError, OSError, RuntimeError, ImportError, cv2.error) as exc:
                st.error(f"自動抽出できませんでした。{exc}")

st.subheader("同期・書き出し")
with st.expander("同期と出力の設定", expanded=True):
    first, second = st.columns(2)
    mode = first.selectbox("同期ポイント", list(SYNC_LABELS), index=2, format_func=SYNC_LABELS.get)
    speed = second.selectbox("再生速度", [0.25, 0.5, 0.75, 1.0], index=3, format_func=lambda value: f"{value:g}倍")
    reduced = first.radio("出力解像度", ["縮小解像度", "元解像度"], horizontal=True) == "縮小解像度"
    loop = second.toggle("プレビューを繰り返し再生", value=True)
    pause_position = first.selectbox("静止するポジション", [None, *range(10)],
                                     format_func=lambda value: "指定なし" if value is None else f"P{value + 1}")
    hold = second.slider("静止時間（秒）", 1, 5, 2, disabled=pause_position is None)
    include_gif = st.checkbox("GIFも作成")
    st.caption("書き出しは無音です。同期対象外の位置で静止するときは、左動画のポジションを基準にします。")

positions = tuple(state["positions"] for state in states)
pause = None if pause_position is None else (pause_position, hold)
visual_key = (tuple(state["id"] for state in states), tuple(map(tuple, positions)), tuple(layouts), reduced, caption)
video_key = (visual_key, tuple(bounds), mode, speed, pause, include_gif)
export = st.session_state.get("export", {})
if export.get("video_key") != video_key:
    for field in ("video_key", "mp4", "gif"):
        export.pop(field, None)
if export.get("visual_key") != visual_key:
    for field in ("visual_key", "stills"):
        export.pop(field, None)
st.session_state.export = export

video_col, still_col = st.columns(2)
if video_col.button("比較動画を作成", type="primary", width="stretch"):
    try:
        with st.spinner("比較MP4を書き出しています…"), TemporaryDirectory(prefix="golf-export-") as directory:
            base = Path(directory)
            composer = Composer(panel_size(clips, reduced), layouts, caption)
            timeline = build_timeline(positions, tuple(clip.fps for clip in clips), tuple(bounds), mode, speed, pause)
            mp4 = base / "comparison.mp4"
            render_mp4(mp4, clips, composer, timeline)
            export.update(video_key=video_key, mp4=mp4.read_bytes())
            if include_gif:
                gif = base / "comparison.gif"
                render_gif(mp4, gif)
                export["gif"] = gif.read_bytes()
    except (ValueError, OSError, cv2.error) as exc:
        st.error(str(exc))

if still_col.button("P1〜P10の静止画を作成", width="stretch"):
    try:
        with st.spinner("比較静止画を書き出しています…"):
            composer = Composer(panel_size(clips, reduced), layouts, caption)
            export.update(visual_key=visual_key, stills=render_stills(clips, composer, positions))
    except (ValueError, OSError, cv2.error) as exc:
        st.error(str(exc))

if "mp4" in export:
    st.video(export["mp4"], loop=loop, muted=True)
    st.download_button("比較MP4を保存", export["mp4"], "golf-comparison.mp4", "video/mp4", on_click="ignore")
if "gif" in export:
    st.download_button("GIFを保存", export["gif"], "golf-comparison.gif", "image/gif", on_click="ignore")
if "stills" in export:
    st.download_button("全10枚をZIPで保存", export["stills"], "golf-positions.zip", "application/zip", on_click="ignore")
    with ZipFile(BytesIO(export["stills"])) as archive:
        name = f"P{point + 1:02}.png"
        st.download_button(f"P{point + 1}のPNGを保存", archive.read(name), name, "image/png", on_click="ignore")
