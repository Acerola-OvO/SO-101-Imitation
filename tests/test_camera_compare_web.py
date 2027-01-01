import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, ProxyHandler, build_opener

import cv2
import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/diagnostics/camera_compare_web.py"


class CameraCompareTests(unittest.TestCase):
    def setUp(self):
        if not SCRIPT.exists():
            self.fail("Dual-camera comparison behavior is not implemented yet")
        spec = importlib.util.spec_from_file_location("camera_compare_web", SCRIPT)
        self.tool = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = self.tool
        spec.loader.exec_module(self.tool)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.now = [10.0]
        self.refs = {key: np.full((24, 32, 3), 20, np.uint8) for key in ("wrist", "top")}
        self.stores = {key: self.tool.FrameStore(image.shape, clock=lambda: self.now[0])
                       for key, image in self.refs.items()}
        for store in self.stores.values():
            store.publish(np.full((24, 32, 3), 100, np.uint8))

    def test_wrong_camera_resolution_is_rejected_without_resizing(self):
        with self.assertRaises(ValueError):
            self.stores["top"].publish(np.zeros((48, 64, 3), np.uint8))
        image, info = self.stores["top"].latest()
        self.assertEqual(image.shape, (24, 32, 3))
        self.assertEqual(info["sequence"], 1)

    def test_stale_or_failed_camera_does_not_serve_last_frame_as_live(self):
        self.now[0] = 13.0
        with self.assertRaises(self.tool.FrameUnavailable):
            self.stores["top"].latest()
        self.stores["top"].publish(np.zeros((24, 32, 3), np.uint8))
        self.stores["top"].fail("USB disconnected")
        with self.assertRaises(self.tool.FrameUnavailable):
            self.stores["top"].latest()

    def test_snapshot_saves_raw_references_current_images_and_blended_overlay(self):
        folder = self.tool.save_snapshot(self.refs, self.stores, self.root, .25, {"episode": 20})
        image = cv2.imread(str(folder / "top_overlay.png"))
        np.testing.assert_array_equal(image, np.full((24, 32, 3), 40, np.uint8))
        np.testing.assert_array_equal(cv2.imread(str(folder / "wrist_current.png")),
                                      np.full((24, 32, 3), 100, np.uint8))
        manifest = json.loads((folder / "snapshot.json").read_text())
        self.assertEqual(manifest["reference"]["episode"], 20)
        self.assertEqual(len(list(folder.glob("*.png"))), 6)

    def test_snapshot_rejects_stale_pair_and_invalid_alpha_before_writing(self):
        self.now[0] = 13.0
        self.stores["top"].publish(np.zeros((24, 32, 3), np.uint8))
        with self.assertRaises(self.tool.FrameUnavailable):
            self.tool.save_snapshot(self.refs, self.stores, self.root, .5, {})
        self.assertEqual(list(self.root.iterdir()), [])
        for alpha in [float("nan"), -1, 2]:
            with self.assertRaises(ValueError):
                self.tool.save_snapshot(self.refs, self.stores, self.root, alpha, {})

    def test_http_serves_frames_and_denies_snapshot_without_session_token(self):
        app = self.tool.ComparisonApp(self.refs, self.stores, self.root, {"episode": 20})
        server = self.tool.create_server(app, 0)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_address[1]}"
        opener = build_opener(ProxyHandler({}))
        with opener.open(base + "/frame/top.jpg", timeout=5) as response:
            self.assertEqual(response.headers["Content-Type"], "image/jpeg")
            image = cv2.imdecode(np.frombuffer(response.read(), np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(image.shape, (24, 32, 3))
        body = json.dumps({"alpha": .5}).encode()
        request = Request(base + "/snapshot", data=body, headers={"Content-Type": "application/json"})
        with self.assertRaises(HTTPError) as denied:
            opener.open(request, timeout=5)
        self.assertEqual(denied.exception.code, 403)
        request.add_header("X-Session-Token", app.token)
        with opener.open(request, timeout=5) as response:
            folder = Path(json.load(response)["path"])
        self.assertTrue((folder / "top_current.png").exists())
        self.stores["top"].fail("Disconnected")
        with self.assertRaises(HTTPError) as unavailable:
            opener.open(base + "/frame/top.jpg", timeout=5)
        self.assertEqual(unavailable.exception.code, 503)

    def test_reference_uses_episode_video_offset_and_selected_frame(self):
        import av
        import pyarrow as pa
        import pyarrow.parquet as pq
        root = self.root / "dataset"
        (root / "meta/episodes/chunk-000").mkdir(parents=True)
        (root / "data/chunk-000").mkdir(parents=True)
        record = {"episode_index": 5, "length": 2}
        for key, color in [("top", (0, 180, 0)), ("wrist", (180, 0, 0))]:
            prefix = f"videos/observation.images.{key}"
            path = root / prefix / "chunk-000/file-000.mp4"
            path.parent.mkdir(parents=True)
            with av.open(str(path), "w") as container:
                stream = container.add_stream("mpeg4", rate=3)
                stream.width, stream.height, stream.pix_fmt = 32, 24, "yuv420p"
                for i in range(12):
                    image = np.zeros((24, 32, 3), np.uint8)
                    if i == 10:
                        image[:] = color
                    frame = av.VideoFrame.from_ndarray(image, format="rgb24")
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
            record.update({prefix + "/chunk_index": 0, prefix + "/file_index": 0,
                           prefix + "/from_timestamp": 3.0})
        pq.write_table(pa.Table.from_pylist([record]), root / "meta/episodes/chunk-000/file-000.parquet")
        pq.write_table(pa.Table.from_pylist([{"episode_index": 5, "frame_index": 1,
                       "timestamp": 1 / 3, "observation.state": [1., 2., 3., 4., 5., 6.]}]),
                       root / "data/chunk-000/file-000.parquet")
        refs, info = self.tool.load_references(root, 5, 1)
        self.assertEqual(info["state"], [1., 2., 3., 4., 5., 6.])
        self.assertGreater(refs["top"][:, :, 1].mean(), 150)
        self.assertGreater(refs["wrist"][:, :, 2].mean(), 150)
        self.assertLess(refs["top"][:, :, 0].mean(), 20)


if __name__ == "__main__":
    unittest.main()
