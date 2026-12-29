# Construct

**Turn a phone video of a room into a 3D model you can explore in the browser**

Walk around a room with your phone, upload the clip, and Construct works out the
depth of the scene and where the camera was in each frame
([Depth Anything 3](https://github.com/ByteDance-Seed/depth-anything-3)), then
fuses everything into one coloured 3D point cloud.

## At a glance

| | |
|---|---|
| **2.5 MB video → 5.8 million 3D points** | one short clip, using only 19 frames |
| **1 in 15 frames used** | a 30 FPS video is sampled at 2 FPS |
| **60% of points filtered out** | the least reliable depth readings are dropped (11.8M → 4.7M points on the same scan) |
| **96% smaller in the browser** | 127 MB full scan → 5.4 MB preview (4.7M → 200K points) |
| **1 command to run everything** | web app and AI pipeline in a single Docker image |

Measured on this project's own test scans: 9 completed runs across 3 different videos.

## How it works

```mermaid
flowchart LR
    V[Phone video] --> F[Pick frames<br/>2 per second]
    F --> D[Depth Anything 3<br/>depth + camera position]
    D --> C[Drop unreliable points<br/>fuse into 3D cloud]
    C --> P[200K-point preview]
    P --> B[3D viewer<br/>in the browser]
```

| Stage | Script | What it does | Status |
|-------|--------|--------------|--------|
| 1. Scan | `backend/step1_extract_and_process.py` | video → depth, camera poses, full 3D cloud and browser preview | Working |
| 2. Clean-up | `backend/step2_reconstruction.py` | downsamples and removes outliers | Runs, but doesn't save its result yet; mesh and floor plan are switched off |
| 3. Path planning | `backend/step3_path_planning.py` | A* route through a space | Demo on sample data; not connected to the web app |
| Blueprint | `backend/blueprint.py` | standalone: scan → mesh → 2D blueprint image | Run separately |

The model gives *relative* depth, so shapes and proportions are recovered but
distances are not in real-world metres.

## Built with

- **AI / 3D:** Python, PyTorch, Depth Anything 3 (`DA3-LARGE-1.1`), Open3D, OpenCV
- **Web:** Next.js 16, React 19, Three.js
- **Deployment:** Docker with NVIDIA GPU support

## Quick start (Docker)

Needs an NVIDIA GPU and nvidia-container-toolkit.

```bash
HF_TOKEN=<your huggingface token> docker compose up --build
```

Open <http://localhost:3000/upload> and upload a video. The request stays open until
the whole scan finishes, so longer videos can take a while.

Scans are saved in `data/`. Backend edits apply without a rebuild; frontend edits
need one.

## Run locally

Backend:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r backend/requirements.txt
```

`requirements.txt` pins CUDA 13.0 builds of PyTorch. Install a matching build if your
driver differs.

Web app:

```bash
cd frontend
npm install
npm run dev
```

Or run the pipeline directly (PowerShell):

```powershell
python backend/step1_extract_and_process.py <video.mp4> data/scan_001
$env:CONSTRUCT_OUTPUT_DIR = "data/scan_001"; python backend/step2_reconstruction.py
python backend/step3_path_planning.py <save_dir>
```

| Env var | Default | Effect |
|---------|---------|--------|
| `HF_TOKEN` | — | Hugging Face token for downloading the model |
| `CONSTRUCT_OUTPUT_DIR` | hardcoded path | scan folder used by step 2 |
| `CONSTRUCT_SHOW_VIZ` | `1` | `0` turns off step 2's pop-up 3D windows (needed without a display) |
| `PYTHON_BIN` | `.venv/Scripts/python.exe` | Python used by the web app |

**Filming tip:** move around the room slowly. Turning on the spot or using a tripod
doesn't give the model enough to work with.

## project layout 


```
backend/     Python pipeline
frontend/    Next.js app, API routes, 3D viewer
data/        scans and uploads (not in git)
assets/      input videos
docs/        technology notes
output/      path planning results
```
