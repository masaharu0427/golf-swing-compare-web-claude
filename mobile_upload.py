"""Upload a video from a phone without Streamlit's file uploader.

On some Android phones Chrome never hands the chosen file to st.file_uploader. This small
component uses a plain file input inside its own frame and sends the file to the app in
256 KB pieces through the component channel, waiting for each piece to be acknowledged.
Optionally the video is shrunk in the browser first (ffmpeg.wasm), so less data is sent.

Adapted from the same author's golf-swing-analyzer app, where this method is in use.
"""

import base64
import hashlib
import json
from pathlib import Path
import re
import tempfile

import streamlit as st
from streamlit.components.v1 import declare_component
from streamlit.errors import StreamlitAPIException

# Shrunk videos keep up to 120 fps so slow-motion swings stay frame-accurate.
VIDEO_FPS_FILTER = "fps='min(source_fps,120)':start_time=0"


MOBILE_UPLOAD_HTML = r"""<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>
body{margin:0;font-family:Arial,'Yu Gothic',sans-serif;color:#eff7f6}*{box-sizing:border-box}.box{padding:12px;background:#172a30;border:1px solid #41616a;border-radius:8px}button{font:inherit;padding:12px;border:1px solid #41616a;border-radius:6px;background:#223a42;color:#eff7f6;cursor:pointer;margin:4px 4px 4px 0}button:disabled{opacity:.45;cursor:default}#send{background:#68e5bd;color:#102821}#name{margin:10px 0;overflow-wrap:anywhere;font-weight:bold}#status{font-size:14px;line-height:1.6;white-space:pre-wrap}progress{width:100%;height:18px;accent-color:#68e5bd}small{display:block;margin:8px 0;color:#bfd2d4;line-height:1.6}
</style><div class="box" id="root"><button id="choose">① ファイルから__MEDIA__を選ぶ</button><button id="gallery">__GALLERY__</button><input type="file" id="files" hidden><input type="file" id="videos" accept="__ACCEPT__" hidden><div id="name">__MEDIA__はまだ選ばれていません</div><button id="send" disabled>② __MEDIA__を送信</button><progress id="progress" value="0" max="100"></progress><div id="status" role="status">端末内に保存した__MEDIA__を選んでください（__LIMIT__MBまで）</div><small>__MEDIA__名が出たら「② __MEDIA__を送信」を押してください__AFTER_SEND__</small></div><script>
const $=id=>document.getElementById(id);let file=null,busy=false,args={},pending=null,picker=false;
__COMPRESS_JS__
function post(type,extra={}){window.parent.postMessage({isStreamlitMessage:true,type,...extra},'*');}
function height(){post('streamlit:setFrameHeight',{height:Math.ceil($('root').getBoundingClientRect().height)+8});}
function status(t){$('status').textContent=t;height();}
function controls(){for(const id of ['choose','gallery','files','videos'])$(id).disabled=busy;$('send').disabled=busy||!file;}
for(const [button,input] of [['choose','files'],['gallery','videos']]){$(button).onclick=()=>{picker=true;$(input).value='';$(input).click();};$(input).onchange=()=>{picker=false;const f=$(input).files[0];if(!f)return;file=f;$('name').textContent=f.name+'（'+(f.size/1048576).toFixed(1)+' MB）';$('progress').value=0;if(!f.size||f.size>__LIMIT__*1048576){file=null;status('空の__MEDIA__、または__LIMIT__MBを超える__MEDIA__です。別の__MEDIA__を選んでください。');}else status('__MEDIA__を選択しました。「② __MEDIA__を送信」を押してください。');controls();height();};}
window.addEventListener('focus',()=>{if(picker)setTimeout(()=>{if(picker){picker=false;status('__MEDIA__名がまだ返っていません。「① ファイルから__MEDIA__を選ぶ」で端末内の__MEDIA__を選んでください。');}},2000);});
function send(value,expected){return new Promise((resolve,reject)=>{let attempts=0;const transmit=()=>{post('streamlit:setComponentValue',{dataType:'json',value});};const timer=setInterval(()=>{if(++attempts>=3){clearInterval(timer);pending=null;reject(Error('応答がありません。アプリを開き直してから、もう一度送信してください。'));}else{status('接続を確認して再送しています…');transmit();}},15000);pending={id:value.id,expected,resolve:()=>{clearInterval(timer);pending=null;resolve();},reject:e=>{clearInterval(timer);pending=null;reject(Error(e));}};transmit();});}
function read(slice){return new Promise((resolve,reject)=>{const r=new FileReader();r.onload=()=>resolve(String(r.result).split(',')[1]);r.onerror=()=>reject(Error('この__MEDIA__を端末から読み出せません。端末内へ保存した__MEDIA__で試してください。'));r.readAsDataURL(slice);});}
$('send').onclick=async()=>{if(!file||busy)return;let chosen=file;const id=Date.now().toString(36)+'-'+Math.random().toString(36).slice(2);busy=true;controls();try{let originalHash=null;__BEFORE_UPLOAD__
status('送信を開始しています…');await send({kind:'begin',id,name:chosen.name,size:chosen.size,original_sha256:originalHash},0);let seq=0;for(let offset=0;offset<chosen.size;offset+=262144){const end=Math.min(chosen.size,offset+262144),data=await read(chosen.slice(offset,end));status('__MEDIA__を送信中… '+Math.floor(offset/chosen.size*100)+'%');await send({kind:'chunk',id,seq,data},seq+1);seq++;$('progress').value=Math.round(end/chosen.size*100);}status('受信完了__AFTER_SEND__');}catch(e){status(e.message);}finally{busy=false;controls();}};
window.addEventListener('message',e=>{if(e.source!==window.parent||e.data.type!=='streamlit:render')return;args=e.data.args||{};if(pending&&args.transfer_id===pending.id){if(args.error)pending.reject(args.error);else if(args.next_seq>=pending.expected)pending.resolve();}if(!file&&args.complete){$('name').textContent='受信済み：'+args.name;$('progress').value=100;status('受信完了__AFTER_SEND__');}height();});
new ResizeObserver(height).observe($('root'));post('streamlit:componentReady',{apiVersion:1});height();
</script></html>"""


COMPRESS_VIDEO_JS = """
let prepared = null;
function compressVideo(source, maxSide) {
    const workerCode = `
        self.onmessage = async ({data: {bytes, maxSide}}) => {
            try {
                const hash = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)),
                    byte => byte.toString(16).padStart(2, '0')).join('');
                const core = 'https://cdn.jsdelivr.net/npm/@ffmpeg/core@0.12.10/dist/umd/ffmpeg-core';
                importScripts(core + '.js');
                const wasmURL = core + '.wasm';
                const ffmpeg = await createFFmpegCore({
                    mainScriptUrlOrBlob: core + '.js#' + btoa(JSON.stringify({wasmURL})),
                });
                ffmpeg.FS.writeFile('input', new Uint8Array(bytes));
                const scale = "scale=w='min(" + maxSide + ",iw)':h='min(" + maxSide +
                    ",ih)':force_original_aspect_ratio=decrease:force_divisible_by=2";
                ffmpeg.setProgress(({progress}) => postMessage({progress}));
                const result = ffmpeg.exec('-loglevel', 'error', '-i', 'input', '-map', '0:v:0',
                    '-vf', scale + "," + __FPS_FILTER__, '-an', '-t', '30', '-c:v', 'libx264',
                    '-preset', 'ultrafast', '-crf', '25', '-pix_fmt', 'yuv420p',
                    '-movflags', '+faststart', '-threads', '1', 'output.mp4');
                if (result !== 0) throw new Error('変換に失敗しました。');
                const output = ffmpeg.FS.readFile('output.mp4');
                postMessage({output, hash}, [output.buffer]);
            } catch (error) {
                postMessage({error: String(error)});
            }
        };
    `;
    return new Promise(async (resolve, reject) => {
        let worker, url, timeout;
        function finish(callback, value) {
            clearTimeout(timeout);
            if (worker) worker.terminate();
            if (url) URL.revokeObjectURL(url);
            callback(value);
        }
        try {
            url = URL.createObjectURL(new Blob([workerCode], {type: 'text/javascript'}));
            worker = new Worker(url);
            timeout = setTimeout(() => finish(reject, Error('縮小に時間がかかっています。')), 180000);
            worker.onerror = () => finish(reject, Error('端末での縮小を開始できませんでした。'));
            worker.onmessage = ({data}) => {
                if (data.error) finish(reject, Error('端末で動画を縮小できませんでした。'));
                else if (data.output) finish(resolve, data);
                else if (Number.isFinite(data.progress)) {
                    status('端末で動画を縮小中… ' + Math.round(Math.max(0, Math.min(1, data.progress)) * 100) + '%');
                }
            };
            const bytes = await source.arrayBuffer();
            worker.postMessage({bytes, maxSide}, [bytes]);
        } catch (error) {
            finish(reject, error);
        }
    });
}
"""

COMPRESS_BEFORE_UPLOAD = r"""
const maxSide = args.max_side;
if (!prepared || prepared.source !== file || prepared.maxSide !== maxSide) {
    status('端末で動画を縮小しています… 初回は変換機能の読み込みに時間がかかります。');
    try {
        const {output, hash} = await compressVideo(file, maxSide);
        prepared = {source: file, maxSide, output, hash};
    } catch (error) {
        throw Error(error.message + ' 「通常」または「Android向け（分割送信）」をお試しください。');
    }
}
if (prepared.output.byteLength >= file.size) {
    throw Error('この動画はすでに軽いため、縮小版のほうが小さくなりませんでした。「通常」または「Android向け（分割送信）」をお選びください。');
}
chosen = new File([prepared.output], file.name.replace(/\.[^.]+$/, '') + '.mp4', {type: 'video/mp4'});
originalHash = prepared.hash;
$('name').textContent = file.name + '（' + (file.size / 1048576).toFixed(1) + ' MB → ' +
    (chosen.size / 1048576).toFixed(1) + ' MB）';
"""


def accept_mobile_upload(state: dict, event, size_limit_mb: int) -> bool:
    if not isinstance(event,dict):return False
    transfer_id=event.get("id")
    if not isinstance(transfer_id,str) or not re.fullmatch(r"[A-Za-z0-9-]{1,80}",transfer_id):return False
    kind=event.get("kind")
    if kind=="begin":
        if state.get("id")==transfer_id:return False
        size=event.get("size");name=event.get("name")
        if not isinstance(size,int) or isinstance(size,bool) or not 0<size<=size_limit_mb*1024*1024:return False
        if not isinstance(name,str) or not 0<len(name)<=512:return False
        original_hash = event.get("original_sha256")
        if original_hash is not None and (
            not isinstance(original_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", original_hash)
        ):
            return False
        state.clear();state.update(id=transfer_id,name=name,size=size,data=bytearray(),next_seq=0,complete=False,error=None,
                                   original_sha256=original_hash)
        return True
    if kind!="chunk" or state.get("id")!=transfer_id or state.get("error"):return False
    seq=event.get("seq")
    if not isinstance(seq,int) or isinstance(seq,bool) or seq!=state.get("next_seq"):return False
    encoded=event.get("data")
    try:
        if not isinstance(encoded,str) or len(encoded)>349528:raise ValueError("送信データのサイズが不正です。")
        chunk=base64.b64decode(encoded,validate=True)
        expected=min(262144,state["size"]-len(state["data"]))
        if not expected or len(chunk)!=expected:raise ValueError("ファイルの一部を受信できませんでした。もう一度ファイルを選んで送信してください。")
        state["data"].extend(chunk);state["next_seq"]+=1
        state["complete"]=len(state["data"])==state["size"]
    except (ValueError,TypeError) as exc:state["error"]=str(exc)
    return True


class MobileUpload:
    def __init__(self, state: dict):
        self.name = state["name"]
        self.size = state["size"]
        self.file_id = state["id"]
        self.data = state["data"]
        self.original_sha256 = state.get("original_sha256")

    def getbuffer(self):
        return memoryview(self.data)


def mobile_upload(kind: str, state: dict, key: str, *, max_side: int | None = None,
                  after_send: str | None = None, fragment: bool = False) -> MobileUpload | None:
    image = kind == "image"
    limit = 15 if image else 200
    media = "画像" if image else "動画"
    send_hint = after_send or ("。下に読み取り結果が表示されます。" if image
                               else "。下の「動画を読み込んで解析」を押してください。")
    compress = max_side is not None
    html = (MOBILE_UPLOAD_HTML.replace("__MEDIA__", media)
            .replace("__LIMIT__", str(limit))
            .replace("__GALLERY__", "写真から選ぶ" if image else "写真・動画から選ぶ")
            .replace("__ACCEPT__", "image/*" if image else "video/*")
            .replace("__AFTER_SEND__", send_hint)
            .replace("__COMPRESS_JS__", COMPRESS_VIDEO_JS.replace("__FPS_FILTER__", json.dumps(VIDEO_FPS_FILTER)) if compress else "")
            .replace("__BEFORE_UPLOAD__", COMPRESS_BEFORE_UPLOAD if compress else ""))
    if compress:
        html = html.replace("② 動画を送信", "② 縮小して送信")
    folder = Path(tempfile.gettempdir()) / ("golf_mobile_upload_" + hashlib.sha256(html.encode()).hexdigest()[:16])
    folder.mkdir(exist_ok=True)
    index = folder / "index.html"
    if not index.exists():
        index.write_text(html, encoding="utf-8")
    # Streamlit registers a single asset directory per component name.
    component = declare_component(f"golf_mobile_upload_{kind}_{folder.name.rsplit('_', 1)[-1]}", path=str(folder))
    event = component(
        transfer_id=state.get("id"), next_seq=state.get("next_seq", -1),
        complete=state.get("complete", False), error=state.get("error"),
        name=state.get("name", ""), max_side=max_side, key=key, default=None,
    )
    if accept_mobile_upload(state, event, limit):
        if fragment and not state.get("complete") and not state.get("error"):
            # Inside st.fragment, redraw only the upload box for each piece; the whole page
            # reruns once the last piece has arrived.
            try:
                st.rerun(scope="fragment")
            except StreamlitAPIException:
                pass
        st.rerun()
    if state.get("error"):
        st.error(state["error"])
    return MobileUpload(state) if state.get("complete") and not state.get("error") else None
