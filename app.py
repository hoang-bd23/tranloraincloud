"""
LoRA Dataset Manager - Flask Backend
Interactive image selection & captioning tool for LoRA training preparation.
"""
from __future__ import annotations

import io
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from queue import Empty, Queue
from typing import Dict, List, Optional

from flask import Flask, jsonify, render_template, request, send_file
from PIL import Image

# ---------------------------------------------------------------------------
# App config
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
TRAIN_SCRIPT = ROOT / "train_lora.py"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
THUMBNAIL_SIZE = (200, 200)
DEFAULT_DATA_DIR = str(Path(r"f:\A Personal PJ\trainlora\data"))

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Global state for training process
# ---------------------------------------------------------------------------
train_state: Dict = {
    "process": None,
    "log_lines": [],
    "log_queue": Queue(),
    "status": "idle",       # idle | training | stopping | finished | error
    "exit_code": None,
    "command": "",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def scan_images(data_dir: str) -> List[dict]:
    """Scan a directory recursively for images and return metadata."""
    p = Path(data_dir)
    if not p.exists():
        return []
    results = []
    for path in sorted(p.rglob("*")):
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            caption_path = path.with_suffix(".txt")
            has_caption = caption_path.exists() and caption_path.read_text(encoding="utf-8", errors="replace").strip() != ""
            try:
                size = path.stat().st_size
            except OSError:
                size = 0
            results.append({
                "path": str(path),
                "name": path.name,
                "size": size,
                "has_caption": has_caption,
                "relative": str(path.relative_to(p)),
            })
    return results


def make_thumbnail(image_path: str, max_size: tuple = THUMBNAIL_SIZE) -> io.BytesIO:
    """Create a thumbnail of an image in memory."""
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        img.thumbnail(max_size, Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        buf.seek(0)
        return buf


def drain_output(process: subprocess.Popen, log_queue: Queue) -> None:
    """Read stdout from process and push lines into queue."""
    assert process.stdout is not None
    for line in process.stdout:
        cleaned = line.rstrip()
        log_queue.put(cleaned)
    process.stdout.close()


# ---------------------------------------------------------------------------
# Routes - Pages
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html", default_data_dir=DEFAULT_DATA_DIR)


# ---------------------------------------------------------------------------
# Routes - API
# ---------------------------------------------------------------------------
@app.route("/api/scan")
def api_scan():
    """Scan a directory for images."""
    data_dir = request.args.get("dir", DEFAULT_DATA_DIR)
    images = scan_images(data_dir)
    total_size = sum(img["size"] for img in images)
    return jsonify({
        "dir": data_dir,
        "count": len(images),
        "total_size": total_size,
        "images": images,
    })


@app.route("/api/image")
def api_image():
    """Serve a full-size image."""
    path = request.args.get("path", "")
    if not path or not Path(path).exists():
        return "Not found", 404
    return send_file(path, mimetype="image/png")


@app.route("/api/thumbnail")
def api_thumbnail():
    """Serve a thumbnail of an image."""
    path = request.args.get("path", "")
    if not path or not Path(path).exists():
        return "Not found", 404
    try:
        buf = make_thumbnail(path)
        return send_file(buf, mimetype="image/jpeg")
    except Exception as e:
        return str(e), 500


@app.route("/api/caption", methods=["GET"])
def api_get_caption():
    """Read caption for an image."""
    path = request.args.get("path", "")
    if not path:
        return jsonify({"caption": ""})
    caption_path = Path(path).with_suffix(".txt")
    if caption_path.exists():
        text = caption_path.read_text(encoding="utf-8", errors="replace").strip()
        return jsonify({"caption": text, "path": str(caption_path)})
    return jsonify({"caption": "", "path": str(caption_path)})


@app.route("/api/caption", methods=["POST"])
def api_save_caption():
    """Save caption for an image."""
    data = request.get_json(force=True)
    image_path = data.get("path", "")
    caption = data.get("caption", "")
    if not image_path:
        return jsonify({"error": "No image path"}), 400
    caption_path = Path(image_path).with_suffix(".txt")
    caption_path.write_text(caption, encoding="utf-8")
    return jsonify({"ok": True, "path": str(caption_path)})


@app.route("/api/caption/batch", methods=["POST"])
def api_batch_caption():
    """Save the same caption for multiple images."""
    data = request.get_json(force=True)
    paths = data.get("paths", [])
    caption = data.get("caption", "")
    saved = 0
    for p in paths:
        try:
            caption_path = Path(p).with_suffix(".txt")
            caption_path.write_text(caption, encoding="utf-8")
            saved += 1
        except Exception:
            pass
    return jsonify({"ok": True, "saved": saved})


@app.route("/api/export", methods=["POST"])
def api_export():
    """Export selected images (+captions) to an output directory."""
    data = request.get_json(force=True)
    paths = data.get("paths", [])
    output_dir = data.get("output_dir", str(ROOT / "dataset_export"))
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    exported = 0
    for p in paths:
        src = Path(p)
        if not src.exists():
            continue
        dst = out / src.name
        shutil.copy2(src, dst)
        # Also copy caption if exists
        caption_src = src.with_suffix(".txt")
        if caption_src.exists():
            shutil.copy2(caption_src, out / caption_src.name)
        exported += 1
    return jsonify({"ok": True, "exported": exported, "output_dir": str(out)})


@app.route("/api/train/start", methods=["POST"])
def api_train_start():
    """Start the training process."""
    if train_state["process"] is not None and train_state["process"].poll() is None:
        return jsonify({"error": "Training already running"}), 400

    data = request.get_json(force=True)
    command = [sys.executable, str(TRAIN_SCRIPT)]
    # Build command from params
    params = data.get("params", {})
    for key, val in params.items():
        if isinstance(val, bool):
            if val:
                command.append(f"--{key}")
            else:
                if key in ("random_flip", "gradient_checkpointing", "cache_latents", "cache_latents_fp16", "save_safetensors"):
                    command.append(f"--no_{key}")
        else:
            command.extend([f"--{key}", str(val)])

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    try:
        process = subprocess.Popen(
            command,
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True,
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    train_state["process"] = process
    train_state["status"] = "training"
    train_state["exit_code"] = None
    train_state["log_lines"] = []
    train_state["log_queue"] = Queue()
    train_state["command"] = " ".join(command)

    t = threading.Thread(target=drain_output, args=(process, train_state["log_queue"]), daemon=True)
    t.start()

    return jsonify({"ok": True, "command": train_state["command"]})


@app.route("/api/train/stop", methods=["POST"])
def api_train_stop():
    """Stop the training process."""
    process = train_state["process"]
    if process is not None and process.poll() is None:
        process.terminate()
        train_state["status"] = "stopping"
        return jsonify({"ok": True})
    return jsonify({"error": "No training process running"}), 400


@app.route("/api/train/status")
def api_train_status():
    """Get training status and recent logs."""
    # Drain queued lines
    try:
        while True:
            line = train_state["log_queue"].get_nowait()
            train_state["log_lines"].append(line)
    except Empty:
        pass

    process = train_state["process"]
    if process is not None:
        exit_code = process.poll()
        if exit_code is not None:
            train_state["exit_code"] = exit_code
            train_state["status"] = "finished" if exit_code == 0 else "error"
            train_state["process"] = None

    # Return last N lines
    last_n = int(request.args.get("lines", 200))
    return jsonify({
        "status": train_state["status"],
        "exit_code": train_state["exit_code"],
        "command": train_state["command"],
        "log_lines": train_state["log_lines"][-last_n:],
        "total_lines": len(train_state["log_lines"]),
    })


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 50)
    print("  LoRA Dataset Manager")
    print("  http://localhost:5000")
    print("=" * 50)
    app.run(host="0.0.0.0", port=5000, debug=False)
