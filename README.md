---
title: Ocular Scan Companion
emoji: 👁️
colorFrom: teal
colorTo: gray
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
---

# Ocular Scan Companion

Gradio app for asking the open-source **MedGemma** VLM about glaucoma data: OCT B-scan,
RNFLT map, 52-point visual field (TD values) and demographics.
Research aid only; not a diagnostic device.

## 1. One-time Hugging Face setup
1. Open https://huggingface.co/google/medgemma-4b-it and accept the license (gated model).
2. Create a read token: Settings > Access Tokens. Make sure it belongs to the account that accepted the license.

## 2. Run locally
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export HF_TOKEN=hf_xxx                                # Windows PowerShell: $env:HF_TOKEN="hf_xxx"
python app.py                                         # open http://localhost:7860
```
- First question triggers the model download (~8 GB) and load.
- Needs a GPU with ~10 GB+ VRAM for `medgemma-4b-it` (bf16). CPU works but is very slow.
- Low VRAM, NVIDIA only: `pip install bitsandbytes` then `USE_4BIT=1 python app.py`.
- Preview the UI without a model: `MEDGEMMA_MOCK=1 python app.py`.
- Different checkpoint: `MEDGEMMA_MODEL_ID=google/medgemma-27b-it` (needs a large GPU).

## 3. Put the code on GitHub
```bash
git init && git add . && git commit -m "Ocular Scan Companion"
git branch -M main
git remote add origin https://github.com/<you>/ocular-scan-companion.git
git push -u origin main
```
Never commit your token. GitHub Pages cannot run this app (it has a Python/GPU backend).

## 4. Host it (recommended: Hugging Face Spaces)
1. huggingface.co > New Space > SDK **Gradio**, hardware **GPU** (L4 or A10G; T4 may be tight).
2. Space > Settings > Variables and secrets > add secret `HF_TOKEN`.
3. Push these files to the Space repo (`git remote add space https://huggingface.co/spaces/<you>/<space>` then `git push space main`), or link the GitHub repo.
4. Set the Space to **Private** while testing with any clinical data.

## Visual field formats
- One row, columns `TD_1 ... TD_52` (see `vf_template.csv`)
- One column named `td` with 52 rows
- Any text with 52 numbers (also pasteable)

Order: 24-2 pattern, blind-spot points excluded, row by row top to bottom, left to right as displayed for a right eye.
Different order? Edit `VF_ROWS_OD` in `app.py`.
