from datetime import date
from io import BytesIO
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory, gettempdir
from time import time
from uuid import uuid4
from zipfile import ZipFile

import cv2
import numpy as np
import streamlit as st

from mobile_upload import MobileUpload, mobile_upload
from pose import estimate_positions
from timeline import build_timeline
from video import (Clip, Composer, Layout, Reader, ingest, panel_size, render_gif, render_mp4,
                   render_stills, repeat_mp4)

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
SHORT = ("前", "後")
ZOOM_MIN, ZOOM_MAX = 0.5, 1.5
UPLOAD_METHODS = ("通常（PCなど）", "Android向け（分割送信）", "縮小して送信")
UPLOAD_HELP = (
    "ブラウザ標準の方法で取り込みます。",
    "動画を少しずつ分けて送ります。Androidで「通常」だと取り込めないときに使います。",
    "端末の中で動画を縮小してから分けて送ります。大きな動画も短時間で送れます（初回は準備に時間がかかります）。",
)
SHRINK_MAX_SIDE = 1280
PREVIEW_HEIGHTS = {"小": 300, "中": 420, "大": 600, "幅いっぱい": None}

# Work is kept on the server per browser tab (the ?s= id in the URL), so an accidental
# reload restores the videos, positions and settings instead of starting over.
SESSION_ROOT = Path(gettempdir()) / "golf-swing-compare"
SESSION_DAYS = 3
SAVED_PREFIXES = ("upload-method", "trim-", "zoom-", "x-", "y-", "date-", "comment-", "caption", "preview-size", "point",
                  "rear", "hand", "mode", "speed", "reduced", "loop", "pause", "hold", "gif", "repeat")

st.set_page_config(page_title="Golf Swing Compare", page_icon="⛳", layout="wide")
st.markdown(
    """<style>
    .block-container {max-width: 1280px; padding-top: 2.8rem;}
    [data-testid="stImage"] {display: flex; justify-content: center;}
    [data-testid="stImage"] img {max-height: 62vh; object-fit: contain;}
    video[data-testid="stVideo"] {max-height: 70vh;}
    /* Sliders: thick rounded track and a large round thumb. */
    div[data-baseweb="slider"] > div:first-child > div:first-child {height: 12px !important; border-radius: 6px !important;}
    div[data-baseweb="slider"] div[role="slider"] {
        width: 24px !important; height: 24px !important; border-radius: 50% !important;
        background: #4FD9C2 !important; border: none !important; box-shadow: 0 1px 4px rgba(0,0,0,.45) !important;}
    /* Frame / zoom controls: a rounded panel with square ◀ ▶ buttons and no numbers on the track. */
    [class*="st-key-sbar-"] {
        background: #161b22; border: 1px solid #2a3340; border-radius: 12px; padding: 6px 8px; gap: 0.2rem;}
    [class*="st-key-sbar-"] [data-testid="stSliderThumbValue"],
    [class*="st-key-sbar-"] [data-testid="stSliderTickBar"] {display: none !important;}
    [class*="st-key-sbar-"] [data-testid="stCaptionContainer"] {margin-bottom: -0.4rem;}
    [class*="st-key-nav-"] button {
        min-height: 44px; height: 44px; padding: 0; border-radius: 10px;
        background: #23383b; border: 1px solid #335356; color: #F0F4F8; font-size: 1.15rem;}
    [class*="st-key-nav-"] button:hover {background: #2c4a4d; border-color: #4FD9C2; color: #FFFFFF;}
    [class*="st-key-nav-"] button:disabled {opacity: .35;}
    /* Keep "◀ slider ▶" on one line even on phones, where Streamlit would stack the columns. */
    [class*="st-key-sbar-"] [data-testid="stHorizontalBlock"] {
        flex-wrap: nowrap !important; flex-direction: row !important; align-items: center !important; gap: 0.5rem !important;}
    [class*="st-key-sbar-"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
    [class*="st-key-sbar-"] [data-testid="stHorizontalBlock"] > [data-testid="column"] {
        flex: 1 1 0% !important; width: auto !important; min-width: 0 !important;}
    [class*="st-key-sbar-"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:first-child,
    [class*="st-key-sbar-"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child,
    [class*="st-key-sbar-"] [data-testid="stHorizontalBlock"] > [data-testid="column"]:first-child,
    [class*="st-key-sbar-"] [data-testid="stHorizontalBlock"] > [data-testid="column"]:last-child {
        flex: 0 0 48px !important; width: 48px !important;}
    /* Radio buttons for preview size and video choice: the selected one gets a red centre. */
    [class*="st-key-redradio"] div[role="radiogroup"] label > div:first-child {
        background: transparent !important; border: 2px solid #8a94a6 !important;}
    [class*="st-key-redradio"] div[role="radiogroup"] label > div:first-child > div {background: transparent !important;}
    [class*="st-key-redradio"] div[role="radiogroup"] label:has(input:checked) > div:first-child {
        border-color: #E5484D !important;}
    [class*="st-key-redradio"] div[role="radiogroup"] label:has(input:checked) > div:first-child > div {
        background: #E5484D !important; width: 10px !important; height: 10px !important; border-radius: 50% !important;}
    [class*="st-key-redradio"] div[role="radiogroup"] {gap: 0.4rem 1.2rem;}
    @media (max-width: 640px) {
        [class*="st-key-sbar-"] {padding: 4px 6px;}
        [class*="st-key-nav-"] button {min-height: 40px; height: 40px;}
    }
    </style>""",
    unsafe_allow_html=True,
)
st.title("Golf Swing Compare")
st.caption("レッスン前後のスイングを、同じポジションで比較。")


def session_dir() -> Path:
    sid = st.query_params.get("s", "")
    if not re.fullmatch(r"[0-9a-f]{16}", sid):
        sid = uuid4().hex[:16]
        st.query_params["s"] = sid
        if SESSION_ROOT.exists():  # tidy up work older than a few days
            for old in SESSION_ROOT.iterdir():
                if old.is_dir() and time() - old.stat().st_mtime > SESSION_DAYS * 86400:
                    shutil.rmtree(old, ignore_errors=True)
    path = SESSION_ROOT / sid
    path.mkdir(parents=True, exist_ok=True)
    return path


SESSION = session_dir()


def seed(key, value):
    """Give a widget its first value through Session State, so restored values never clash with defaults."""
    if key not in st.session_state:
        st.session_state[key] = value
    return key


def restore_settings():
    if st.session_state.get("_restored"):
        return
    st.session_state["_restored"] = True
    try:
        saved = json.loads((SESSION / "settings.json").read_text())
    except (OSError, ValueError):
        return
    for key, value in saved.items():
        if not key.startswith(SAVED_PREFIXES):
            continue
        if key.startswith("date-") and value:
            value = date.fromisoformat(value)
        elif key.startswith("trim-"):
            value = tuple(value)
        st.session_state[key] = value


def save_session(states):
    settings = {}
    for key, value in st.session_state.items():
        if isinstance(key, str) and key.startswith(SAVED_PREFIXES):
            settings[key] = value.isoformat() if isinstance(value, date) else value
    try:
        (SESSION / "settings.json").write_text(json.dumps(settings, ensure_ascii=False, default=list))
        for side, state in enumerate(states):
            meta = SESSION / f"clip-{side}" / "meta.json"
            if meta.parent.exists():
                data = json.loads(meta.read_text())
                data["positions"] = [int(value) for value in state["positions"]]
                meta.write_text(json.dumps(data, ensure_ascii=False))
        SESSION.touch()
    except (OSError, ValueError, TypeError):
        pass  # saving is a convenience; the app keeps working without it


def saved_clip(side):
    meta = SESSION / f"clip-{side}" / "meta.json"
    try:
        data = json.loads(meta.read_text())
        path = meta.parent / "normalized.mp4"
        if not path.exists():
            return None
        clip = Clip(path, data["fps"], data["frames"], data["width"], data["height"])
        return {"id": data["id"], "name": data.get("name", ""), "clip": clip,
                "positions": data["positions"], "restored": True}
    except (OSError, ValueError, KeyError):
        return None


def load_clip(side, upload, removable=True):
    key = f"clip-{side}"
    folder = SESSION / key
    old = st.session_state.get(key)
    if upload is None:
        if removable and st.session_state.get(f"had-upload-{side}"):
            # The person removed the file from the uploader: forget it here and on disk.
            st.session_state.pop(f"had-upload-{side}", None)
            st.session_state.pop(key, None)
            shutil.rmtree(folder, ignore_errors=True)
            return None
        if old is None:
            old = saved_clip(side)
            if old is not None:
                st.session_state[key] = old
        return old
    st.session_state[f"had-upload-{side}"] = True
    if old is not None and old["id"] == upload.file_id:
        return old
    st.session_state.pop(key, None)
    st.session_state.pop("export", None)
    shutil.rmtree(folder, ignore_errors=True)
    with TemporaryDirectory(prefix="golf-input-") as directory:
        suffix = Path(upload.name or "").suffix.lower()
        source = Path(directory) / ("upload" + (suffix if re.fullmatch(r"\.[a-z0-9]{1,5}", suffix) else ".mp4"))
        source.write_bytes(upload.getbuffer())
        folder.mkdir(parents=True)
        try:
            clip = ingest(source, folder / "normalized.mp4")
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
    state = {
        "id": upload.file_id, "name": upload.name, "clip": clip,
        "positions": np.rint(np.linspace(0, clip.frames - 1, 10)).astype(int).tolist(),
    }
    (folder / "meta.json").write_text(json.dumps({
        "id": state["id"], "name": state["name"], "fps": clip.fps, "frames": clip.frames,
        "width": clip.width, "height": clip.height, "positions": state["positions"],
    }, ensure_ascii=False))
    st.session_state[key] = state
    return state


def forget_clip(side):
    for method in range(1, len(UPLOAD_METHODS)):
        st.session_state.pop(f"transfer-{side}-{method}", None)
    st.session_state.pop(f"clip-{side}", None)
    st.session_state.pop("export", None)
    shutil.rmtree(SESSION / f"clip-{side}", ignore_errors=True)


restore_settings()

@st.fragment
def mobile_box(side, method):
    """The phone upload box; while pieces arrive, only this box reruns."""
    transfer = st.session_state.setdefault(f"transfer-{side}-{method}", {})
    mobile_upload("video", transfer, f"mobile-{side}-{method}",
                  max_side=SHRINK_MAX_SIDE if method == 2 else None,
                  after_send="。このあと自動で読み込みます。", fragment=True)


def phone_upload(side, method):
    mobile_box(side, method)
    transfer = st.session_state.get(f"transfer-{side}-{method}", {})
    if transfer.get("complete") and not transfer.get("error"):
        return MobileUpload(transfer)
    return None


with st.expander("動画の取り込み", expanded=True):
    agent = st.context.headers.get("User-Agent", "") if hasattr(st, "context") else ""
    default_method = UPLOAD_METHODS[1] if re.search("Android", agent, re.I) else UPLOAD_METHODS[0]
    with st.container(key="redradio-upload"):
        method_name = st.radio("動画の取り込み方法", UPLOAD_METHODS, horizontal=True,
                               key=seed("upload-method", default_method))
    method = UPLOAD_METHODS.index(method_name)
    st.caption(UPLOAD_HELP[method])
    columns = st.columns(2)
    states = []
    for side, column in enumerate(columns):
        with column:
            if method == 0:
                # No extension filter: on Android an extension-only filter often hides the gallery and
                # Photos, and files from there may arrive without ".mp4". ingest() checks the content.
                uploaded = st.file_uploader(f"{SIDES[side]}の動画", key=f"upload-{side}",
                                            help="MP4・MOVなど、スマホで撮影した動画を選べます（30秒・200MBまで）。"
                                                 "選んでもファイル名が出ないときは「Android向け（分割送信）」を使ってください。")
            else:
                st.markdown(f"**{SIDES[side]}の動画**")
                uploaded = phone_upload(side, method)
            try:
                with st.spinner("動画を読み込み中…"):
                    state = load_clip(side, uploaded, removable=method == 0)
                if method and state is not None and uploaded is not None and state["id"] == uploaded.file_id:
                    # The video is converted and saved; drop the received bytes to free memory.
                    st.session_state[f"transfer-{side}-{method}"]["data"] = bytearray()
            except (ValueError, OSError, cv2.error) as exc:
                st.error(str(exc))
                state = None
            if state is not None and uploaded is None:
                info, remove = st.columns([4, 1], vertical_alignment="center")
                info.caption(f"前回の動画を復元しました：{state['name'] or SIDES[side]}")
                remove.button("外す", key=f"forget-{side}", on_click=forget_clip, args=(side,))
            states.append(state)
    angle_col, hand_col = st.columns(2)
    rear = angle_col.radio("撮影方向", ["正面", "後方"], horizontal=True, key="rear") == "後方"
    left_handed = hand_col.radio("打ち方", ["右打ち", "左打ち"], horizontal=True, key="hand") == "左打ち"

if any(state is None for state in states):
    st.session_state.pop("export", None)
    st.info("レッスン前と後の動画を選んでください。MP4・MOVなど、各動画は30秒・200MBまでです。")
    st.stop()

clips = tuple(state["clip"] for state in states)
keys = [f"{side}-{state['id']}" for side, state in enumerate(states)]

with st.expander("トリミング・撮影情報"):
    bounds, dates, comments = [], [], []
    caption = st.toggle("動画の下に説明欄（レッスン前・後、撮影日、コメント）を入れる", key="caption")
    for side, column in enumerate(st.columns(2)):
        clip, key = clips[side], keys[side]
        with column:
            st.markdown(f"**{SIDES[side]}**")
            first, last = st.slider("使用範囲（コマ）", 1, clip.frames, key=seed(f"trim-{key}", (1, clip.frames)))
            bounds.append((first - 1, last - 1))
            picked = st.date_input("撮影日", value=None, key=f"date-{key}", disabled=not caption)
            dates.append(picked.isoformat() if picked else "")
            comments.append(st.text_input("コメント", max_chars=72, key=f"comment-{key}", disabled=not caption))

st.subheader("ポジション調整")
with st.container(key="redradio-size"):
    preview_height = PREVIEW_HEIGHTS[st.radio("プレビューの大きさ", list(PREVIEW_HEIGHTS), horizontal=True,
                                              key=seed("preview-size", "中"))]
point = st.segmented_control("ポジション", list(range(10)), key=seed("point", 0),
                             format_func=lambda index: f"P{index + 1}")
if point is None:
    point = 0
st.caption(f"P{point + 1}　{POINTS[point]}")


def slider_key(side, state, point):
    return f"frame-{side}-{state['id']}-{point}"


def save_frame(state, point, widget):
    state["positions"][point] = st.session_state[widget] - 1


def step_frame(state, point, widget, delta):
    frames = state["clip"].frames
    st.session_state[widget] = min(frames, max(1, state["positions"][point] + 1 + delta))
    save_frame(state, point, widget)


# Frame controls sit right above the preview, one compact panel per video side by side,
# so the preview and the sliders are on screen together while adjusting.
for side, column in enumerate(st.columns(2)):
    state, clip = states[side], clips[side]
    widget = slider_key(side, state, point)
    current = state["positions"][point]
    seed(widget, current + 1)
    with column, st.container(key=f"sbar-frame-{side}"):
        st.caption(f"**{SIDES[side]}**　{current + 1} / {clip.frames} コマ　{current / clip.fps:.3f}秒"
                   + ("　⚠ 使用範囲の外" if not bounds[side][0] <= current <= bounds[side][1] else ""))
        back, slider, forward = st.columns([1, 6, 1], vertical_alignment="center", gap="small")
        back.button("◀", key=f"nav-back-{side}", help="1コマ戻る", disabled=current == 0, width="stretch",
                    on_click=step_frame, args=(state, point, widget, -1))
        slider.slider("コマ", 1, clip.frames, key=widget, label_visibility="collapsed",
                      on_change=save_frame, args=(state, point, widget))
        forward.button("▶", key=f"nav-forward-{side}", help="1コマ進む", disabled=current == clip.frames - 1,
                       width="stretch", on_click=step_frame, args=(state, point, widget, 1))

preview = st.empty()

# Zoom and position values live in plain Session State keys (zoom-…, x-…, y-…); each slider
# widget ("w-" + key) is a view of that value. Only one video's sliders are shown at a time,
# and Streamlit forgets the state of widgets that are not drawn, so the value is kept outside.
def nudge(key, delta, low, high):
    value = round(min(high, max(low, st.session_state[key] + delta)), 2)
    st.session_state[key] = value
    st.session_state[f"w-{key}"] = value


def keep_value(key):
    st.session_state[key] = st.session_state[f"w-{key}"]


def stepped_slider(column, label, key, low, high, step, unit=""):
    """Same look as the frame control: ◀ slider ▶ with the current value in the label."""
    value = st.session_state[key]
    st.session_state[f"w-{key}"] = value
    with column, st.container(key=f"sbar-{key}"):
        st.caption(f"{label}　{value:g}{unit}")
        back, middle, forward = st.columns([1, 5, 1], vertical_alignment="center", gap="small")
        back.button("◀", key=f"nav-{key}-back", disabled=value <= low, width="stretch",
                    on_click=nudge, args=(key, -step, low, high))
        middle.slider(label, low, high, step=step, key=f"w-{key}", label_visibility="collapsed",
                      on_change=keep_value, args=(key,))
        forward.button("▶", key=f"nav-{key}-forward", disabled=value >= high, width="stretch",
                       on_click=nudge, args=(key, step, low, high))


# Size and position of each person. Choose which video to adjust; its three controls are shown.
layouts = []
for side in range(2):
    key = keys[side]
    zoom_key = seed(f"zoom-{key}", 1.0)
    # Keep values saved under the older 0.5-3.0 range inside the current range.
    st.session_state[zoom_key] = min(ZOOM_MAX, max(ZOOM_MIN, float(st.session_state[zoom_key])))
    seed(f"x-{key}", 0)
    seed(f"y-{key}", 0)

with st.container(key="redradio-zoomside"):
    zoom_side = SIDES.index(st.radio("拡大・位置を調整する動画", SIDES, horizontal=True,
                                     key=seed("zoom-side", SIDES[0])))
key = keys[zoom_side]
zoom_col, x_col, y_col = st.columns(3)
stepped_slider(zoom_col, "拡大", f"zoom-{key}", ZOOM_MIN, ZOOM_MAX, 0.01, "倍")
stepped_slider(x_col, "左右", f"x-{key}", -100, 100, 1)
stepped_slider(y_col, "上下", f"y-{key}", -100, 100, 1)
for side in range(2):
    key = keys[side]
    layouts.append(Layout(st.session_state[f"zoom-{key}"], st.session_state[f"x-{key}"],
                          st.session_state[f"y-{key}"], dates[side], comments[side]))
st.caption("左右・上下は、拡大して動画が枠より大きくなったときに表示する位置を動かします。")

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
                save_session(states)
                st.rerun()
            except (ValueError, OSError, RuntimeError, ImportError, cv2.error) as exc:
                st.error(f"自動抽出できませんでした。{exc}")

st.subheader("同期・書き出し")
with st.expander("同期と出力の設定", expanded=True):
    first, second = st.columns(2)
    mode = first.selectbox("同期ポイント", list(SYNC_LABELS), format_func=SYNC_LABELS.get, key=seed("mode", "key"))
    speed = second.selectbox("再生速度", [0.25, 0.5, 0.75, 1.0], format_func=lambda value: f"{value:g}倍",
                             key=seed("speed", 1.0))
    reduced = first.radio("出力解像度", ["縮小解像度", "元解像度"], horizontal=True, key="reduced") == "縮小解像度"
    repeat = second.selectbox("動画の繰り返し回数", [1, 2, 3, 4, 5], format_func=lambda value: f"{value}回",
                              key=seed("repeat", 1),
                              help="書き出すMP4の中で、スイングを何回続けて再生するかを決めます。")
    pause_position = first.selectbox("静止するポジション", [None, *range(10)], key="pause",
                                     format_func=lambda value: "指定なし" if value is None else f"P{value + 1}")
    hold = second.slider("静止時間（秒）", 1, 5, key=seed("hold", 2), disabled=pause_position is None,
                         help="「静止するポジション」を選ぶと変更できます。")
    loop = first.toggle("画面のプレビューを繰り返し再生", key=seed("loop", True))
    include_gif = second.checkbox("GIFも作成", key="gif")
    st.caption("書き出しは無音です。同期対象外の位置で静止するときは、左動画のポジションを基準にします。")

positions = tuple(state["positions"] for state in states)
pause = None if pause_position is None else (pause_position, hold)
visual_key = (tuple(state["id"] for state in states), tuple(map(tuple, positions)), tuple(layouts), reduced, caption)
video_key = (visual_key, tuple(bounds), mode, speed, pause, include_gif, repeat)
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
            if include_gif:
                gif = base / "comparison.gif"
                render_gif(mp4, gif)
                export["gif"] = gif.read_bytes()
            if repeat > 1:
                repeated = base / "repeated.mp4"
                repeat_mp4(mp4, repeated, repeat)
                mp4 = repeated
            export.update(video_key=video_key, mp4=mp4.read_bytes())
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

save_session(states)
