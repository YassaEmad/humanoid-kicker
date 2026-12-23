# Manual test-set labeler (from scratch)

Local browser tool for labeling the 162 held-out test images by hand.

- **No model predictions and no old boxes are loaded or shown.** The tool only serves the 162 test images and reads/saves your manual labels.
- Holds out test images only from `reports/test_files.txt`; images are read-only from `data/images_all/`.
- Your manual labels are written to `data/test_manual/`:
  - `labels/<stem>.txt` — YOLO format `0 cx cy w h` (normalized), one line per ball
  - `state.json` — per-image boxes + done flag (used to resume)

## Start

Double-click `start_test_labeler.bat` **or** from the project root:

    .venv\Scripts\python.exe tools\test_labeler\label_server.py

Then open http://127.0.0.1:8765/ (opens automatically). Stop with Ctrl+C in the terminal.

## Controls

- **Draw box:** drag on an empty part of the image.
- **Select / move:** click a box; drag inside it to move.
- **Resize:** select a box, drag one of the yellow handles.
- **Delete box:** select it, press `Delete` or `Backspace` (or the Delete box button).
- **Pan:** right-drag, middle-drag, or hold `Space` and drag.
- **Zoom:** mouse wheel (zooms at cursor); `+` / `-`; `0` or Fit.
- **Undo / Redo:** `Ctrl+Z` / `Ctrl+Y` (per image).
- **Previous / Next:** `←` / `→` (or `A` / `D`).
- **Done & Next:** `Enter` or green button — marks the image done and jumps to the next unfinished image.
- **Mark not done:** unmarks a done image.

Every edit saves automatically (sequential queue; status shown top right). Sidebar shows progress and per-image box counts.

## Label rules

- One class: **ball** (class id 0).
- One tight box per ball around the visible ball only.
- Label a ball if at least ~50% is visible; skip tiny/ambiguous balls (<~15 px after resizing) and never label non-balls.
- Touching/overlapping balls get separate boxes, one per ball.

## Files

- `label_server.py` — stdlib HTTP server (uses project venv only to launch; no ML imports).
- `index.html`, `style.css`, `app.js` — UI (no external/CDN dependencies).
- `start_test_labeler.bat` — Windows launcher.
