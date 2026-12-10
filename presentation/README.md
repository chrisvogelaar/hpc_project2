# WI4049TU Oral Presentation (Marp)

Slides for the 15-minute final project presentation (**12 minutes talk + 3 minutes Q&A**), built with [Marp](https://marp.app/).

## Files
- `slides.md` — 12 main slides (paced ~55–60 s/slide with inline speaker notes) + 3 Q&A backup slides (`B1`–`B3`).
- `assets/` — High-DPI PNG plots and architecture diagrams rendered for Chromium/Marp compatibility.
- `generate_slide_assets.py` — Regenerates all PNG figures in `assets/` from the benchmark data and existing diagram scripts.

## Preview & Export to PDF

### Option 1: VS Code (Marp for VS Code extension)
1. Install the **Marp for VS Code** extension (`marp-team.marp-vscode`).
2. Open `presentation/slides.md` and click the Marp preview icon (top-right).
3. Click the Marp icon &rarr; **Export Slide Deck...** &rarr; choose **PDF** (required for Brightspace upload).

### Option 2: Command Line (`marp-cli`)
From the repository root:
```bash
npx @marp-team/marp-cli presentation/slides.md --pdf --allow-local-files -o presentation/WI4049TU_LBM_Slides.pdf
```
To regenerate the PNG figures first:
```bash
python presentation/generate_slide_assets.py
```
