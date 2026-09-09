# Construct

Generate an indoor 3D model from a video walkthrough.



Point a phone camera around a room, upload the clip, and the pipeline recovers
per-frame depth + camera poses ([Depth Anything 3](https://github.com/ByteDance-Seed/depth-anything-3)),
fuses them into a point cloud, and reconstructs the space.

## Pipeline

```mermaid
flowchart TD
    V[video.mp4] -->|upload| API["/api/process-video<br/>(Next.js)"]
    V -->|CLI| S1
    API --> S1

    subgraph S1 ["Step 1 — extract & process"]
        F[frames @ 2 FPS] --> DA3[Depth Anything 3<br/>depth + camera poses]
        DA3 --> RAW[pointcloud/raw_cloud.ply<br/>transforms.json]
    end

    subgraph S2 ["Step 2 — reconstruction"]
        DS[voxel downsample<br/>+ outlier removal] --> MESH[mesh/mesh_for_viewer.ply]
        DS -.WIP.-> POI[Poisson mesh<br/>floor plan]
    end

    subgraph S3 ["Step 3 — path planning"]
        PLAN[navigable path] --> OVER[path overlaid<br/>on blueprint]
    end

    RAW --> DS
    MESH --> PLAN
    RAW --> PLAN
```

| Step | Script | In → Out |
|------|--------|----------|
| 1 | `backend/step1_extract_and_process.py` | video → frames @2 FPS → DA3 depth + poses → `transforms.json`, `depth/`, `images/`, `pointcloud/raw_cloud.ply` + `preview_cloud.ply` (subsampled, for the browser) |
| 2 | `backend/step2_reconstruction.py` | raw cloud → voxel downsample + outlier removal → `mesh/mesh_for_viewer.ply` |
| 3 | `backend/step3_path_planning.py` | cloud + poses → navigable path, overlaid on the blueprint |
| — | `backend/blueprint.py` | standalone: fuse scan → Poisson mesh → 2D blueprint render |

Step 2's Poisson mesh, duplicate-structure removal, and floor-plan slice are
written but currently commented out in `main()`.

GPU is used where it helps: PyTorch/CUDA for DA3, CuPy for the distance math in
DBSCAN. Everything falls back to CPU if CUDA is missing.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r backend/requirements.txt
```

`backend/requirements.txt` pins CUDA 13.0 torch wheels — install a matching torch build if
your driver differs. DA3 is installed from git as an editable dep (`depth-anything-3/`).

`.env`:

```
HF_TOKEN=<your huggingface token>   # to pull depth-anything/DA3NESTED-GIANT-LARGE
```

| Env var | Default | Effect |
|---------|---------|--------|
| `HF_TOKEN` | — | pulls the DA3 weights (~6.3 GB) |
| `CONSTRUCT_OUTPUT_DIR` | hardcoded path | scan dir step 2 reads and writes |
| `CONSTRUCT_SHOW_VIZ` | `1` | `0` skips step 2's blocking Open3D windows (required headless) |
| `PYTHON_BIN` | `.venv/Scripts/python.exe` | interpreter the upload route spawns |

## Run

CLI:

```bash
python backend/step1_extract_and_process.py <video.mp4> data/scan_001
CONSTRUCT_OUTPUT_DIR=data/scan_001 python backend/step2_reconstruction.py
python backend/step3_path_planning.py [save_dir]
```

Both scripts fall back to hardcoded `DEFAULT_*` paths at the top of the file
when no args are passed — edit those, or pass args.

Web UI (Next.js):

```bash
cd frontend
npm install
npm run dev
```

Upload at `/upload`. `POST /api/process-video` saves the clip to `data/uploads/`,
creates `data/scan_<timestamp>/`, then spawns steps 1 and 2 with `PYTHON_BIN`
(`.venv/Scripts/python.exe` by default). It responds only when the whole pipeline
finishes — expect a long request on real videos.

The response carries a `scanId`; the page then renders the cloud in-browser with
Three.js, streamed from `GET /api/scan/<scanId>/cloud` (the subsampled
`preview_cloud.ply`, not the ~48 MB raw one).

Docker:

```bash
HF_TOKEN=<token> docker compose up --build
```

One image runs both halves, because the upload route spawns Python directly on a
shared filesystem. It needs an NVIDIA GPU via nvidia-container-toolkit; weights
live in a named volume, and `data/`, `assets/`, `backend/` are bind-mounted so
backend edits don't need a rebuild. Frontend changes still do.

## Layout

```
backend/     Python pipeline steps + requirements.txt
frontend/    Next.js app, upload + cloud API routes, Three.js viewer
data/        scans, uploads (gitignored)
assets/      input videos
docs/        tech stack notes
output/      path JSON, animations
Dockerfile, docker-compose.yml
```
That's it I guess. Hope ur manchine can handle it 

