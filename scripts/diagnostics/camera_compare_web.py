#!/usr/bin/env python3
"""Read-only wrist/top comparison in a browser, accessed through an SSH tunnel.

Uses raw, same-resolution frames. Never opens a robot, serial port or policy.
"""
import argparse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import secrets
import sys
import threading
import time
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
KEYS = ("wrist", "top")


class FrameUnavailable(RuntimeError):
    pass


class FrameStore:
    def __init__(self, shape, clock=time.monotonic):
        self.shape, self.clock = tuple(shape), clock
        self.lock = threading.Lock()
        self.frame = None
        self.updated_at = 0.0
        self.sequence = 0
        self.error = "Waiting for camera"

    def publish(self, frame):
        if frame.shape != self.shape or frame.dtype != np.uint8:
            raise ValueError(f"Camera mode {frame.shape}/{frame.dtype}; expected {self.shape}/uint8. No resizing applied.")
        with self.lock:
            self.frame = frame.copy()
            self.updated_at = self.clock()
            self.sequence += 1
            self.error = ""

    def fail(self, message):
        with self.lock:
            self.error = str(message)

    def latest(self, max_age=2.0):
        with self.lock:
            age = self.clock() - self.updated_at
            if self.error or self.frame is None or age > max_age:
                raise FrameUnavailable(self.error or f"Camera frame expired ({age:.1f}s)")
            return self.frame.copy(), {"age_s": age, "sequence": self.sequence}


class CaptureWorker(threading.Thread):
    def __init__(self, key, source, store):
        super().__init__(name=f"camera-{key}", daemon=True)
        self.key, self.source, self.store = key, source, store
        self.stop_event = threading.Event()

    def run(self):
        backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
        cap = cv2.VideoCapture()
        try:
            if not cap.open(self.source, backend):
                raise FrameUnavailable(f"Cannot open {self.key}: {self.source}. Close other camera readers.")
            height, width = self.store.shape[:2]
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, 30)
            warmup = 10
            while not self.stop_event.is_set():
                okay, frame = cap.read()
                if not okay or frame is None:
                    raise FrameUnavailable(f"{self.key}: camera read failed")
                if warmup:
                    warmup -= 1
                    continue
                self.store.publish(frame)
        except Exception as exc:
            self.store.fail(exc)
            print(f"{self.key}: {exc}", file=sys.stderr, flush=True)
        finally:
            cap.release()


def load_references(dataset, episode, frame_index):
    """Decode the actual episode offset, not frame zero of a merged video."""
    import av
    import pyarrow.parquet as pq

    dataset = Path(dataset)
    rows = [row for path in sorted((dataset / "meta/episodes").rglob("*.parquet"))
            for row in pq.read_table(path).to_pylist() if row["episode_index"] == episode]
    if len(rows) != 1 or not 0 <= frame_index < rows[0]["length"]:
        raise ValueError("Reference episode/frame does not exist")
    meta = rows[0]
    records = []
    for path in sorted((dataset / "data").rglob("*.parquet")):
        records.extend(pq.read_table(path, filters=[("episode_index", "=", episode),
                       ("frame_index", "=", frame_index)]).to_pylist())
    if len(records) != 1:
        raise ValueError("Missing or ambiguous reference state")
    row, references = records[0], {}
    for key in KEYS:
        prefix = f"videos/observation.images.{key}"
        path = dataset / (f"{prefix}/chunk-{meta[prefix + '/chunk_index']:03d}/"
                          f"file-{meta[prefix + '/file_index']:03d}.mp4")
        timestamp = meta[prefix + "/from_timestamp"] + row["timestamp"]
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            container.seek(int(timestamp / float(stream.time_base)), stream=stream, backward=True)
            best, error = None, float("inf")
            for decoded in container.decode(video=0):
                stamp = float(decoded.pts * decoded.time_base)
                if abs(stamp - timestamp) < error:
                    best, error = decoded, abs(stamp - timestamp)
                if stamp >= timestamp:
                    break
            if best is None or error > .05:
                raise ValueError(f"Cannot decode reference {key} at {timestamp:.3f}s")
            references[key] = best.to_ndarray(format="bgr24")
    return references, {"dataset": str(dataset.resolve()), "episode": episode,
                        "frame": frame_index, "state": row["observation.state"]}


def save_snapshot(references, stores, output, alpha, reference_info):
    alpha = float(alpha)
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("Alpha must be between 0 and 1")
    frames = {key: stores[key].latest() for key in KEYS}
    now = datetime.now(ZoneInfo("Asia/Tokyo"))
    folder = Path(output) / (now.strftime("%Y%m%d_%H%M%S_%f") + "_" + secrets.token_hex(3))
    folder.mkdir(parents=True)
    for key in KEYS:
        current, info = frames[key]
        overlay = cv2.addWeighted(references[key], 1 - alpha, current, alpha, 0)
        for name, image in [("reference", references[key]), ("current", current), ("overlay", overlay)]:
            if not cv2.imwrite(str(folder / f"{key}_{name}.png"), image):
                raise OSError("Could not save snapshot")
    manifest = {"captured_at": now.isoformat(), "alpha_current": alpha,
                "reference": reference_info, "frames": {key: frames[key][1] for key in KEYS},
                "note": "Unwarped reference/current images; cameras not hardware-synchronized."}
    (folder / "snapshot.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return folder.resolve()


PAGE = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SO-101 双相机对照</title><style>
*{box-sizing:border-box}body{margin:0;background:#101722;color:#e7edf5;font:15px system-ui,sans-serif}
header{padding:18px 22px;background:#172232;position:sticky;top:0;z-index:2}h1{font-size:21px;margin:0 0 10px}
button,input{vertical-align:middle}button{background:#59c5ad;color:#09251f;border:0;border-radius:6px;padding:9px 15px;cursor:pointer}
input{width:180px}#message{margin-left:12px;color:#b8cbdd}main{padding:16px 22px}.row{margin-bottom:22px}
.panels{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}.panel{background:#172232;border-radius:8px;overflow:hidden}
.panel b{display:block;padding:9px 12px;font-size:14px}.panel img,.panel canvas{display:block;width:100%;height:auto}
.status{font-size:13px;color:#8fe2ba;margin:6px 0}.bad{color:#ff9c9c}.note{line-height:1.6;color:#b8cbdd;font-size:13px}
code{color:#d5e6fb}#state{margin:8px 0}@media(max-width:700px){main{padding:10px}.panels{gap:4px}.panel b{font-size:11px;padding:6px}}
</style><header><h1>SO-101 双相机对照 · 只读相机</h1>
实时画面比例 <input id="alpha" type="range" min="0" max="100" value="50"> <span id="percent">50%</span>
<button id="save">保存两路快照</button><span id="message"></span>
<div class="note" id="reference"></div><div class="note" id="state"></div></header>
<main><div class="note">Top：对照黄色标记、固定外框等多个参照物，避开机械臂和抽屉活动部分。<br>
Wrist：相机随机械臂运动；先用遥操作恢复接近参考关节姿态，再判断安装视角是否一致。叠加图不做旋转、裁切或透视校正。</div>
<div id="rows"></div></main><script>
const config=__CONFIG__; const alpha=document.querySelector('#alpha'); const items={};
document.querySelector('#reference').textContent=`训练参考：episode ${config.reference.episode} / frame ${config.reference.frame}；显示约 5 FPS，采集目标 30 FPS。`;
document.querySelector('#state').textContent='参考状态 [pan, lift, elbow, wrist_flex, wrist_roll, gripper]：'+config.reference.state.map(v=>v.toFixed(2)).join(', ');
function draw(key){const x=items[key];if(!x.ready||!x.ref.complete)return;const c=x.canvas.getContext('2d');c.globalAlpha=1;c.clearRect(0,0,x.canvas.width,x.canvas.height);c.drawImage(x.ref,0,0);c.globalAlpha=Number(alpha.value)/100;c.drawImage(x.live,0,0);c.globalAlpha=1;}
for(const key of ['wrist','top']){
 const row=document.createElement('section');row.className='row';
 row.innerHTML=`<h2>${key==='top'?'Top · 顶部':'Wrist · 腕部'}</h2><div class="status">等待相机…</div><div class="panels"><div class="panel"><b>训练参考</b><img class="ref"></div><div class="panel"><b>实时原始画面</b><img class="live"></div><div class="panel"><b>原始叠加图</b><canvas></canvas></div></div>`;
 document.querySelector('#rows').append(row);const x={ref:row.querySelector('.ref'),live:row.querySelector('.live'),canvas:row.querySelector('canvas'),status:row.querySelector('.status'),ready:false};items[key]=x;
 x.canvas.width=config.shapes[key][1];x.canvas.height=config.shapes[key][0];x.ref.src=`/reference/${key}.png`;x.ref.onload=()=>draw(key);
 async function update(){let url;try{const response=await fetch(`/frame/${key}.jpg`,{cache:'no-store'});if(!response.ok)throw Error(await response.text());url=URL.createObjectURL(await response.blob());await new Promise((resolve,reject)=>{x.live.onload=resolve;x.live.onerror=reject;x.live.src=url});x.ready=true;x.live.style.opacity=1;x.status.className='status';x.status.textContent=`实时 · 第 ${response.headers.get('X-Sequence')} 帧 · 服务端帧龄 ${Number(response.headers.get('X-Frame-Age')).toFixed(2)} 秒`;draw(key);}catch(error){x.ready=false;x.live.style.opacity=.15;x.canvas.getContext('2d').clearRect(0,0,x.canvas.width,x.canvas.height);x.status.className='status bad';x.status.textContent='画面不可用 / 已过期：'+error.message;}finally{if(url)URL.revokeObjectURL(url);setTimeout(update,200);}}
 update();
}
alpha.oninput=()=>{document.querySelector('#percent').textContent=alpha.value+'%';Object.keys(items).forEach(draw)};
document.querySelector('#save').onclick=async()=>{const m=document.querySelector('#message');m.textContent='保存中…';try{const r=await fetch('/snapshot',{method:'POST',headers:{'Content-Type':'application/json','X-Session-Token':config.token},body:JSON.stringify({alpha:Number(alpha.value)/100})});const data=await r.json();if(!r.ok)throw Error(data.error);m.textContent='已保存到服务器：'+data.path;}catch(error){m.textContent='保存失败：'+error.message;}};
</script></html>'''


class ComparisonApp:
    def __init__(self, references, stores, output, reference_info):
        self.references, self.stores = references, stores
        self.output, self.reference_info = Path(output), reference_info
        self.token = secrets.token_urlsafe(24)


def create_server(app, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, code, content, kind="application/json", extra=None):
            if isinstance(content, dict):
                content = json.dumps(content).encode()
            self.send_response(code)
            for key, value in {"Content-Type": kind, "Content-Length": str(len(content)),
                               "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                               **(extra or {})}.items():
                self.send_header(key, value)
            self.end_headers()
            try:
                self.wfile.write(content)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/":
                config = {"reference": app.reference_info, "token": app.token,
                          "shapes": {key: list(app.references[key].shape) for key in KEYS}}
                html = PAGE.replace("__CONFIG__", json.dumps(config).replace("<", "\\u003c"))
                return self.send(200, html.encode(), "text/html; charset=utf-8")
            for key in KEYS:
                if path == f"/reference/{key}.png":
                    okay, buffer = cv2.imencode(".png", app.references[key])
                    return self.send(200, buffer.tobytes(), "image/png")
                if path == f"/frame/{key}.jpg":
                    try:
                        frame, info = app.stores[key].latest()
                        okay, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                        if not okay:
                            raise FrameUnavailable("JPEG encoding failed")
                        return self.send(200, buffer.tobytes(), "image/jpeg",
                                         {"X-Frame-Age": str(info["age_s"]), "X-Sequence": str(info["sequence"])})
                    except FrameUnavailable as exc:
                        return self.send(503, {"error": str(exc)})
            self.send(404, {"error": "Unknown route"})

        def do_POST(self):
            if urlsplit(self.path).path != "/snapshot":
                return self.send(404, {"error": "Unknown route"})
            if not secrets.compare_digest(self.headers.get("X-Session-Token", ""), app.token):
                return self.send(403, {"error": "Invalid page session"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1024:
                    raise ValueError("Invalid request length")
                data = json.loads(self.rfile.read(length))
                folder = save_snapshot(app.references, app.stores, app.output,
                                       data["alpha"], app.reference_info)
                self.send(200, {"path": str(folder)})
            except FrameUnavailable as exc:
                self.send(503, {"error": str(exc)})
            except (ValueError, KeyError, TypeError) as exc:
                self.send(400, {"error": str(exc)})
            except OSError as exc:
                self.send(500, {"error": str(exc)})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "outputs/datasets/so101_drawer_edge_grasp_50ep_clean_v2_20260930")
    parser.add_argument("--episode", type=int, default=20)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--wrist", default="/dev/video0")
    parser.add_argument("--top", default="/dev/video2")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/camera_alignment/dual_live")
    parser.add_argument("--check", action="store_true", help="Capture and save one fresh pair, then release cameras and exit")
    args = parser.parse_args(argv)
    if args.wrist == args.top or not 0 <= args.port <= 65535:
        parser.error("Use two different cameras and a valid port")
    references, reference_info = load_references(args.dataset, args.episode, args.frame)
    stores = {key: FrameStore(references[key].shape) for key in KEYS}
    workers = [CaptureWorker(key, int(source) if source.isdigit() else source, stores[key])
               for key, source in [("wrist", args.wrist), ("top", args.top)]]
    server = None
    try:
        for worker in workers:
            worker.start()
        deadline = time.monotonic() + 12
        while True:
            try:
                for store in stores.values():
                    store.latest()
                break
            except FrameUnavailable:
                if time.monotonic() > deadline:
                    raise FrameUnavailable("Camera startup failed: " + "; ".join(s.error for s in stores.values()))
                time.sleep(.1)
        if args.check:
            print(save_snapshot(references, stores, args.output, .5, reference_info), flush=True)
            return
        app = ComparisonApp(references, stores, args.output, reference_info)
        server = create_server(app, args.port)
        print(f"Open through SSH tunnel: http://127.0.0.1:{server.server_address[1]}", flush=True)
        print(f"Reference episode={args.episode}, frame={args.frame}; state={reference_info['state']}", flush=True)
        print("Only cameras are opened. Ctrl+C stops and releases both cameras.", flush=True)
        server.serve_forever(poll_interval=.2)
    finally:
        if server:
            server.server_close()
        for worker in workers:
            worker.stop_event.set()
        for worker in workers:
            if worker.ident:
                worker.join(timeout=2)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped; cameras released.")
    except (ValueError, RuntimeError, OSError, cv2.error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
