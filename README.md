# Ocular Scan Companion

A Gradio web app for asking Google's open-source **MedGemma** vision-language model about
glaucoma data: optic nerve OCT B-scan, RNFLT map, 52-point visual field (total deviation) and demographics.

> **Research aid only.** Not a diagnostic device, not clinically validated. Use de-identified data.

<!-- HOW TO ADD YOUR SCREENSHOT:
     1. Run the app and load a sample patient (Example workflow tab > "Load this patient into the workspace"),
        then ask a question so an answer is visible in the chat.
     2. Take a screenshot of the Workspace tab (browser window, no personal info or tokens visible).
     3. Save it as docs/screenshot.png (overwrite the placeholder), commit, and push.
-->
![Ocular Scan Companion: Workspace tab with scans, visual field grid and a MedGemma answer](docs/screenshot.png)

## Features
- **Workspace:** collapsible sections for imaging (RNFLT, B-scan), visual field, and patient background, next to a streaming chat with quick-question buttons.
- **Visual field:** upload a CSV or paste 52 values; a color-coded grid is drawn and sent to the model with the numbers.
- **Example workflow:** two sample patients comparing zero-shot, STaR and VC-STaR reasoning, with automated-judge scores (GPT-4o, 1-5 rubric; not ophthalmologist-graded).
- **Export:** optional patient info, then one ZIP with images, VF CSV and grid, patient JSON and the conversation.

## Tech stack

<p>
<img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" height="26">
<img src="https://img.shields.io/badge/Gradio-F97316?style=for-the-badge&logoColor=white" height="26">
<img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" height="26">
<img src="https://img.shields.io/badge/Hugging%20Face%20Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" height="26">
<img src="https://img.shields.io/badge/MedGemma-4285F4?style=for-the-badge&logo=google&logoColor=white" height="26">
<img src="https://img.shields.io/badge/bitsandbytes-76B900?style=for-the-badge&logo=nvidia&logoColor=white" height="26">
<img src="https://img.shields.io/badge/Google%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" height="26">
<img src="https://img.shields.io/badge/Hugging%20Face%20Spaces-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" height="26">
</p>

The interface is built with Gradio and streams answers from MedGemma-4B-it (loaded with Transformers and PyTorch, with optional 4-bit quantization via bitsandbytes). It runs on a Colab T4 GPU, locally, or on a Hugging Face Space.

## Repository contents
| File | Purpose |
|---|---|
| `app.py` | the whole application |
| `examples.json`, `examples/` | sample patients and images |
| `vf_template.csv` | visual field CSV template |
| `requirements.txt` | Python dependencies |
| `Ocular_VLM_Web_App_fixed.ipynb` | Colab notebook used to run it on a GPU (add it if you want it in the repo) |

## 1. One-time Hugging Face setup
1. Open https://huggingface.co/google/medgemma-4b-it and accept the license (gated model).
2. Create a read token under Settings > Access Tokens, on the same account that accepted the license.

## 2. Run on Google Colab (easiest)
1. Runtime > Change runtime type > **T4 GPU**.
2. Colab Secrets (key icon): add `HF_TOKEN` (notebook access on). Optional: `APP_PASSWORD` to protect the public link (username `clinician`).
3. Run the notebook top to bottom and open the `gradio.live` link printed by the last cell.
4. The first question loads the model (a few minutes). Share links expire after about a week.

## 3. Run locally
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export HF_TOKEN=hf_xxx                                # Windows PowerShell: $env:HF_TOKEN="hf_xxx"
python app.py                                         # open http://localhost:7860
```

### Settings (environment variables)
| Variable | Effect |
|---|---|
| `HF_TOKEN` | Hugging Face token with access to MedGemma |
| `MEDGEMMA_MODEL_ID` | checkpoint to load (default `google/medgemma-4b-it`) |
| `USE_4BIT=1` | 4-bit loading to save memory (needs `bitsandbytes`, NVIDIA GPU; slower per token) |
| `DTYPE=fp16` or `bf16` | numeric precision (default bf16; fp16 can give empty answers with Gemma-family models) |
| `MEDGEMMA_MOCK=1` | preview the interface with no model or GPU |
| `SHARE=1` | create a public `gradio.live` link |
| `APP_PASSWORD`, `APP_USER` | password-protect the app (user defaults to `clinician`) |
| `PORT` | server port (default 7860) |

### Performance notes
- The model needs about 9 GB of GPU memory in 16-bit; CPU works but is very slow.
- On a Colab T4 (bf16 is emulated), an answer can take minutes. Shorter answers (lower the length slider), 16-bit instead of 4-bit, and a faster GPU (L4/A100) all help.

## 4. Visual field formats
- One row with columns `TD_1 ... TD_52` (see `vf_template.csv`)
- One column named `td` with 52 rows
- Any text containing 52 numbers (also pasteable)

Order: 24-2 pattern, blind-spot points excluded, row by row top to bottom, left to right as displayed for a right eye (the eye selector mirrors it for a left eye).
Different order? Edit `VF_ROWS_OD` in `app.py`.

## 5. Publishing
- **GitHub** holds the code. Never commit a token. GitHub Pages cannot run this app.
- **Hugging Face Spaces:** New Space > SDK Gradio > GPU hardware (L4 or A10G recommended); add `HF_TOKEN` as a secret; keep it **Private** while using any clinical data.

## Limitations
- Answers can be wrong, incomplete or overconfident; a clinician must verify everything.
- Sample scores in the Example tab come from an automated LLM judge, not expert review.
- Not tested on real patient populations.

## Credits
Model: [MedGemma](https://huggingface.co/google/medgemma-4b-it) by Google (subject to its terms of use).
Example outputs and judge methodology: from the supplied research PDF (add author/lab credit here).
