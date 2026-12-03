# CorridorSense

CorridorSense is a local computer-vision workstation for auditing street photos. It estimates current and cleared road width, compares clearance with emergency vehicle width thresholds, highlights cracks and potholes, and writes a plain-language batch report.

[Course report source](report.tex) · [Detector validation log](evaluation/india_validation.csv)

## Run the app

Install **Python 3.12** and **Node.js 22**. The launch commands below are for Apple Silicon macOS 15 or newer and Linux. Run them from the root of the cloned repository:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
npm --prefix frontend ci
npm --prefix frontend run build
./run_workstation.sh
```

On Windows PowerShell, run `py -3.12 -m venv .venv` and `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`, followed by the same two npm commands. Launch with `.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000`.

Open [the workstation](http://127.0.0.1:8000). Select **Run Demo** to audit the bundled RDD2022 gallery or upload one **JPG, PNG, or WebP** street photo for a quicker first check. Adding photos to `demo_images/` overrides the bundled gallery locally. The first audit downloads SegFormer, Depth Anything V2, and Qwen from Hugging Face. The app caches them locally for subsequent runs. Both YOLO checkpoints are included and no API key or training is required. Inference runs on CPU or on Apple Silicon with MPS when available. Processing the full gallery can take longer than processing one photo.

After a successful first audit, you can run offline on macOS or Linux with `HF_HUB_OFFLINE=1 ./run_workstation.sh`.

## Share a temporary live demo

After completing the local setup, install `cloudflared` on macOS with `brew install cloudflared`. Start the workstation with `CORRIDORSENSE_PUBLIC_DEMO=1 ./run_workstation.sh` to use the bundled RDD2022 photos. In a second terminal, run:

```sh
cloudflared tunnel --url http://127.0.0.1:8000 --allowed-mail reviewer@example.com
```

Replace `reviewer@example.com` with the reviewer's address. Share the printed `trycloudflare.com` URL for the demo session. It changes when the tunnel restarts and works while the workstation and tunnel are running. [Cloudflare Quick Tunnel documentation](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)

## Inputs and outputs

| Input or view | What it does |
| --- | --- |
| Photo upload | Accepts one or more street-level images. Forward-facing photos with visible road edges work best. |
| Field of view | Uses the photo's 35 mm-equivalent focal length when available. The slider sets the fallback. |
| Report | Shows estimated current and cleared width, clearance flags, a 0–100 surface condition score, and prioritized findings. |
| CV Inspector | Shows the image overlay, top-down grid, and detected obstacles and damage. |

The cleared width simulates removal of all detected obstacles. The main ambulance width threshold is 2.10 m. Width estimates have no tape-measured reference, and the surface score is an internal proxy.

## Project layout

- `frontend/` contains the React and TypeScript interface.
- `backend/main.py` serves the app and the photo-audit API.
- `src/geometric_cv.py` handles obstacle and road segmentation, depth projection, and surface scoring.
- `src/triage_agent.py` and `src/slm_reporter.py` turn the CV outputs into structured findings and prose.
- `models/` contains the two YOLO checkpoints. `sample_images/` contains the bundled RDD2022 gallery, and `demo_images/` is an optional, Git-ignored local override.
- `evaluation/india_validation.csv` contains the per-epoch validation log for the damage detector.

## Detector results

The bundled YOLOv8n damage detector was fine-tuned for 25 epochs on a random subset of 1,200 RDD2022 India training photos. These are final-epoch results on a random subset of 300 India validation images.

| Precision | Recall | mAP@50 | mAP@50–95 |
| ---: | ---: | ---: | ---: |
| 0.495 | 0.165 | 0.183 | 0.075 |

The held-out India test split was never evaluated. Five transverse-crack boxes appeared in validation. The demo gallery is for qualitative review and does not contribute to these scores.

Data source: [RDD2022 paper by Arya et al.](https://arxiv.org/abs/2209.08538) and the [RDD2022 YOLO export](https://huggingface.co/datasets/dronefreak/RDD2022). See [Ultralytics licensing](https://www.ultralytics.com/license) for the YOLO model terms.
