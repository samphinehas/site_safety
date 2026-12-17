# Real-time PPE and safety compliance detection

Detects helmets, safety vests and masks on construction or factory video, tracks each
person across frames with ByteTrack, raises an alert when someone is missing required
gear, and serves a dashboard with live video, violation counts and recorded clips.

## How it works

1. **Detection + tracking** – YOLOv8 with the built-in ByteTrack tracker gives every person a stable ID.
2. **Association** – each PPE box is matched to a person by position (helmet and mask in the head band, vest in the torso band). Explicit "NO-Hardhat" style classes count as evidence of a violation; items that are simply not detected are treated as unknown, which keeps occlusion from causing false alarms.
3. **Debounce** – a violation is raised only after `min_frames` consecutive frames of evidence, once per person and item per `cooldown_s`.
4. **Alert** – stored in SQLite, logged, and optionally POSTed to a webhook. A clip (3 s before, 4 s after) and a snapshot are saved.
5. **Dashboard** – FastAPI serves an MJPEG live feed, counters, an hourly chart and a clip viewer.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Install `ffmpeg` if you want clips re-encoded to H.264 so every browser can play them.

## Train

Download a PPE dataset in YOLOv8 format (for example the Construction Site Safety set on
Roboflow or Kaggle), edit `data.yaml` so `path` and the class names match it, then:

```bash
python train.py --data data.yaml --epochs 100
```
Weights are copied to `weights/ppe_best.pt`. If your class names differ, update the
`classes` section of `config.yaml`.

## Evaluate

```bash
python evaluate.py --data data.yaml --video sample.mp4
```
Writes `results/metrics.json` with mAP@0.5, mAP@0.5:0.95, per-class AP and FPS with tracking
on your hardware. Quote these measured numbers in your write-up.

## Run

```bash
python -m app.server --source path/to/video.mp4          # file
python -m app.server --source rtsp://user:pass@host/stream  # IP camera
python -m app.server --source 0                          # webcam
```
Open http://127.0.0.1:8000.

## Configuration highlights (`config.yaml`)

| Key | Purpose |
| --- | --- |
| `required_ppe` | Which items are mandatory (`helmet`, `vest`, `mask`) |
| `compliance.min_frames` | Frames of evidence before alerting |
| `compliance.cooldown_s` | Seconds between repeat alerts for the same person and item |
| `model.half` / `model.imgsz` | Speed versus accuracy trade-offs |
| `alerts.webhook_url` | Endpoint for JSON alert payloads |

## API

`GET /api/status` · `GET /api/stats` · `GET /api/violations` · `GET /stream.mjpg` · `GET /clips/<file>`

## Tests

```bash
python -m pytest tests
```
