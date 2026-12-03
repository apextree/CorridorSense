# CorridorSense

On a narrow Kathmandu street, a row of parked motorcycles can determine whether an ambulance fits. CorridorSense estimates the open width from a street photo, then estimates it again with detected obstacles removed. A street that clears the 2.10 m threshold in the second estimate may be a candidate for parking enforcement. A street that stays narrow may need a different access plan.

The app can review a batch of photos, mark visible cracks and potholes, and show the top-down view behind each width estimate. A reviewer can see what drove the result and decide which streets to inspect in person.

## How to run the app

1. Install **Python 3.12** and **Node.js 22**.
2. Download the repository as a ZIP and extract it. Open a terminal in the folder that contains `requirements.txt`.
3. Run the commands for your operating system.

### Apple Silicon Mac (macOS 15 or later) and Linux

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
npm --prefix frontend ci
npm --prefix frontend run build
./run_workstation.sh
```

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
npm --prefix frontend ci
npm --prefix frontend run build
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### Open the app

Go to **[http://127.0.0.1:8000](http://127.0.0.1:8000)**. Click **Run Demo** to use the included photos, or click **Upload Photos** to use your own JPG, PNG, or WebP files.

The first audit needs internet access to download model files. Keep the terminal open while using the app. Press **Ctrl+C** in the terminal to stop it.

## What the app shows

- **Report** shows estimated road width, ambulance clearance, and a surface condition score.
- **CV Inspector** shows detected obstacles, road damage, and a top-down view.

## Project files

- [Course report](report.tex)
- [Detector validation log](evaluation/india_validation.csv)
- [Sample photo sources](sample_images/README.md)
- [YOLO model licensing](https://www.ultralytics.com/license)
