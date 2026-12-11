"""
Ocular Scan Companion: a Gradio front end for the open-source MedGemma VLM.

Run locally:   python app.py
Test the UI without a GPU / model download:   MEDGEMMA_MOCK=1 python app.py
"""
import datetime
import html
import io
import json
import os
import re
import tempfile
import threading
import time
import zipfile
from pathlib import Path

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
MODEL_ID = os.getenv("MEDGEMMA_MODEL_ID", "google/medgemma-4b-it")
HF_TOKEN = os.getenv("HF_TOKEN")  # needs access to the gated MedGemma repo
MOCK = os.getenv("MEDGEMMA_MOCK") == "1"
USE_4BIT = os.getenv("USE_4BIT") == "1"  # needs bitsandbytes + NVIDIA GPU

EXAMPLES = json.loads((BASE_DIR / "examples.json").read_text())

SYSTEM_PROMPT = (
    "You are an assistant supporting ophthalmologists and vision researchers who study "
    "glaucoma. You may receive an optic-nerve-head OCT B-scan, a retinal nerve fiber layer "
    "thickness (RNFLT) map, a visual field total-deviation (TD) plot, and demographics. "
    "Ground every statement in the data provided, say clearly when something is not visible "
    "or not supplied, never invent measurements, and keep answers concise and structured. "
    "You are a research aid, not a diagnostic device; defer final judgement to the clinician."
)

SEX_CHOICES = ["Female", "Male", "Unknown"]
RACE_CHOICES = [
    "American Indian or Alaska Native",
    "Asian",
    "Black or African American",
    "Native Hawaiian or Other Pacific Islander",
    "White",
    "More than one race",
    "Unknown / not reported",
]
ETHNICITY_CHOICES = ["Hispanic or Latino", "Non-Hispanic", "Unknown"]

QUICK_PROMPTS = [
    "Summarize the key findings across all the data I provided.",
    "Is there evidence of glaucomatous progression? Explain your reasoning.",
    "Which visual field regions look most affected, and do they match the RNFLT map?",
    "What additional data would strengthen this assessment?",
]

# ----------------------------------------------------------------------------
# Visual field handling (24-2 pattern, 52 points, blind-spot points excluded)
# ----------------------------------------------------------------------------
# Row-major, top to bottom, left to right, AS DISPLAYED FOR A RIGHT EYE.
# Edit this table if your export uses a different ordering.
_ROW8 = [-21, -15, -9, -3, 3, 9, 15, 21]
_ROW_BS = [-27, -21, -9, -3, 3, 9, 15, 21]  # -15 is the blind spot in OD
VF_ROWS_OD = [
    (21, [-9, -3, 3, 9]),
    (15, [-15, -9, -3, 3, 9, 15]),
    (9, _ROW8),
    (3, _ROW_BS),
    (-3, _ROW_BS),
    (-9, _ROW8),
    (-15, [-15, -9, -3, 3, 9, 15]),
    (-21, [-9, -3, 3, 9]),
]
assert sum(len(x) for _, x in VF_ROWS_OD) == 52


def vf_positions(eye: str):
    """(x, y) for each of the 52 values, in the order the values are supplied."""
    pts = []
    for y, xs in VF_ROWS_OD:
        xs = xs if eye.startswith("Right") else [-x for x in reversed(xs)]
        pts.extend((x, y) for x in xs)
    return pts


def extract_td(text: str):
    """Pull 52 TD values out of CSV / pasted text. Raises ValueError with a clear message."""
    import pandas as pd

    text = (text or "").strip()
    if not text:
        return None
    values = None
    try:
        df = pd.read_csv(io.StringIO(text), sep=None, engine="python")
        cols = [c for c in df.columns if re.match(r"^(td|vf|tdv)[ _-]?\d+$", str(c).strip(), re.I)]
        if len(cols) >= 52:  # wide layout: TD_1 ... TD_52 in one row
            values = df[cols[:52]].iloc[0].astype(float).tolist()
        else:  # long layout: a column called td / value
            for c in df.columns:
                if str(c).strip().lower() in {"td", "td_value", "value", "deviation", "total_deviation"}:
                    col = pd.to_numeric(df[c], errors="coerce").dropna()
                    if len(col) >= 52:
                        values = col.iloc[:52].tolist()
                        break
    except Exception:
        pass
    if values is None:  # fallback: any numbers in the text (header line dropped if it has letters)
        lines = text.splitlines()
        if lines and re.search(r"[A-Za-z]", lines[0]):
            lines = lines[1:]
        nums = re.findall(r"-?\d+(?:\.\d+)?", "\n".join(lines))
        values = [float(n) for n in nums[:52]] if len(nums) >= 52 else None
    if values is None or len(values) != 52:
        raise ValueError(
            "Could not find 52 total-deviation values. Use one row with columns TD_1…TD_52, "
            "one column named 'td' with 52 rows, or paste 52 numbers."
        )
    return values


def read_vf(file_path, pasted):
    """File takes priority over pasted text. Returns list[float] or None."""
    text = ""
    if file_path:
        text = Path(file_path).read_text(errors="ignore")
    elif pasted:
        text = pasted
    return extract_td(text)


def render_vf_grid(values, eye):
    fig, ax = plt.subplots(figsize=(5.2, 4.8), dpi=140)
    cmap = plt.get_cmap("RdYlBu")
    for v, (x, y) in zip(values, vf_positions(eye)):
        color = cmap(np.clip((v + 30) / 32, 0, 1))
        ax.add_patch(plt.Circle((x, y), 2.6, color=color, ec="#14232B", lw=0.6))
        ax.text(x, y, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color="#14232B")
    ax.axhline(0, color="#9aa7ab", lw=0.5, zorder=0)
    ax.axvline(0, color="#9aa7ab", lw=0.5, zorder=0)
    ax.set_xlim(-31, 31)
    ax.set_ylim(-25, 25)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"Total deviation (dB), {eye.lower()}", fontsize=10, color="#14232B")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def preview_vf(file_path, pasted, eye):
    try:
        vals = read_vf(file_path, pasted)
    except ValueError as e:
        return None, f"⚠️ {e}"
    if vals is None:
        return None, "No visual field loaded yet."
    mean = sum(vals) / 52
    return render_vf_grid(vals, eye), f"Loaded 52 values · mean {mean:.2f} dB · min {min(vals):.2f} dB"


# ----------------------------------------------------------------------------
# Patient context -> prompt text
# ----------------------------------------------------------------------------
def build_context(age, sex, race, eth, notes, vf_vals, eye, has_rnflt, has_bscan):
    lines = ["Patient data supplied by the clinician:"]
    demo = []
    if age not in (None, ""):
        demo.append(f"age {age}")
    for label, v in (("sex", sex), ("race", race), ("ethnicity", eth)):
        if v:
            demo.append(f"{label} {v}")
    lines.append("- Demographics: " + (", ".join(demo) if demo else "not provided"))
    lines.append("- RNFLT map image: " + ("attached" if has_rnflt else "not provided"))
    lines.append("- Central OCT B-scan image: " + ("attached" if has_bscan else "not provided"))
    if vf_vals:
        lines.append(
            f"- Visual field ({eye}): 52 total-deviation values in dB, row-major as displayed: "
            + ", ".join(f"{v:g}" for v in vf_vals)
            + ". A plot of these values is also attached."
        )
    else:
        lines.append("- Visual field TD values: not provided")
    if notes and notes.strip():
        lines.append(f"- Clinician notes: {notes.strip()}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
_model = _processor = None
_lock = threading.Lock()


def pick_dtype():
    """bf16 on Ampere+ GPUs, fp16 on older ones (e.g. Colab T4). Override with DTYPE=bf16|fp16."""
    import torch

    forced = os.getenv("DTYPE", "").lower()
    if forced in ("fp16", "float16"):
        return torch.float16
    if forced in ("bf16", "bfloat16"):
        return torch.bfloat16
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8:
        return torch.float16
    return torch.bfloat16


def load_model():
    global _model, _processor
    with _lock:
        if _model is None:
            from transformers import AutoModelForImageTextToText, AutoProcessor

            dtype = pick_dtype()
            kwargs = {"device_map": "auto", "token": HF_TOKEN, "dtype": dtype}
            if USE_4BIT:
                from transformers import BitsAndBytesConfig

                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=dtype,
                    # keep the image encoder at full precision
                    llm_int8_skip_modules=["vision_tower", "multi_modal_projector", "lm_head"],
                )
            _model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, **kwargs)
            _processor = AutoProcessor.from_pretrained(MODEL_ID, token=HF_TOKEN)
    return _model, _processor


def generate_stream(messages, max_new_tokens):
    if MOCK:
        text = (
            "**(Mock mode: no model is loaded.)** I received your question and the attached data. "
            "Set `MEDGEMMA_MOCK=0` and provide an `HF_TOKEN` with access to MedGemma to get real answers."
        )
        out = ""
        for w in text.split(" "):
            out += w + " "
            time.sleep(0.03)
            yield out
        return

    from threading import Thread

    from transformers import TextIteratorStreamer

    model, processor = load_model()
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    ).to(model.device, dtype=model.dtype)
    streamer = TextIteratorStreamer(processor.tokenizer, skip_prompt=True, skip_special_tokens=True)
    errors = []

    def _run():
        try:
            model.generate(**inputs, streamer=streamer, max_new_tokens=int(max_new_tokens), do_sample=False)
        except Exception as exc:  # otherwise the streamer would just end with empty output
            errors.append(exc)
            streamer.end()

    Thread(target=_run, daemon=True).start()
    out = ""
    for piece in streamer:
        out += piece
        yield out
    if errors:
        raise errors[0]
    if not out.strip():
        yield "(The model returned an empty answer. If this repeats on a T4, try DTYPE=bf16 or QUANT=none.)"


def build_messages(history, user_msg, ctx_text, attachments):
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]}]
    turns = [(m["role"], str(m["content"])) for m in history] + [("user", user_msg)]
    first_user = True
    for role, content in turns:
        if role == "user" and first_user:
            parts = [{"type": "text", "text": ctx_text}]
            for label, img in attachments:
                parts += [{"type": "text", "text": label}, {"type": "image", "image": img}]
            parts.append({"type": "text", "text": "Clinician question: " + content})
            first_user = False
        else:
            parts = [{"type": "text", "text": content}]
        msgs.append({"role": role, "content": parts})
    return msgs


def chat(message, history, rnflt, bscan, vf_file, vf_text, eye, age, sex, race, eth, notes, max_tokens):
    message = (message or "").strip()
    history = history or []
    if not message:
        yield history, ""
        return
    try:
        vf_vals = read_vf(vf_file, vf_text)
    except ValueError as e:
        gr.Warning(str(e) + " Continuing without the visual field.")
        vf_vals = None

    attachments = []
    if rnflt is not None:
        attachments.append(("RNFLT map:", rnflt.convert("RGB")))
    if bscan is not None:
        attachments.append(("Central OCT B-scan:", bscan.convert("RGB")))
    if vf_vals:
        attachments.append(("Visual field total-deviation plot:", render_vf_grid(vf_vals, eye)))

    ctx = build_context(age, sex, race, eth, notes, vf_vals, eye, rnflt is not None, bscan is not None)
    msgs = build_messages(history, message, ctx, attachments)

    history = history + [{"role": "user", "content": message}, {"role": "assistant", "content": "…"}]
    yield history, ""
    try:
        for partial in generate_stream(msgs, max_tokens):
            history[-1]["content"] = partial
            yield history, ""
    except Exception as e:  # surface model/auth errors in the chat instead of crashing
        history[-1]["content"] = (
            f"⚠️ Could not run the model: `{e}`\n\nCheck that `HF_TOKEN` is set and that you have "
            f"accepted the MedGemma license on Hugging Face."
        )
        yield history, ""


# ----------------------------------------------------------------------------
# Example workflow tab
# ----------------------------------------------------------------------------
def _patient(pid):
    for p in EXAMPLES["patients"]:
        if p["id"] == pid:
            return p
    return EXAMPLES["patients"][0]


def render_example(pid):
    p = _patient(pid)
    e = html.escape
    metrics = list(p["techniques"][0]["scores"].keys())
    head = "".join(f"<th>{e(t['name'])}</th>" for t in p["techniques"])
    rows = "".join(
        f"<tr><td>{e(m)}</td>" + "".join(f"<td>{t['scores'][m]}</td>" for t in p["techniques"]) + "</tr>"
        for m in metrics
    )
    cards = "".join(
        f"<div class='tcard'><h4>{e(t['name'])}</h4><p>{e(t['text'])}</p>"
        f"<p class='pred'>Final prediction: <b>{e(t['prediction'])}</b></p></div>"
        for t in p["techniques"]
    )
    return f"""
    <div class='ex'>
      <p class='lede'>{e(EXAMPLES['intro'])}</p>
      <dl class='facts'>
        <dt>Demographics</dt><dd>Age {p['age']}, {e(p['sex'])}, {e(p['race'])}, {e(p['ethnicity'])}</dd>
        <dt>Visual field summary</dt><dd>{e(p['vf_summary'])}</dd>
        <dt>Ground truth outcome</dt><dd><b>{e(p['ground_truth'])}</b></dd>
      </dl>
      <div class='tgrid'>{cards}</div>
      <h4>Automated judge scores (1-5; unsupported claims is a count, lower is better)</h4>
      <table class='scores'><thead><tr><th></th>{head}</tr></thead><tbody>{rows}</tbody></table>
    </div>"""


def example_images(pid):
    p = _patient(pid)
    return Image.open(BASE_DIR / p["rnflt"]), Image.open(BASE_DIR / p["bscan"])


def load_example_into_workspace(pid):
    p = _patient(pid)
    rn, bs = example_images(pid)
    note = f"Visual field summary only (no 52-value export in sample): {p['vf_summary']}."
    return (
        rn, bs, None, "", p["age"], p["sex"], p["race"], p["ethnicity"], note,
        [],  # clear chat
        gr.Tabs(selected="workspace"),
    )


# ----------------------------------------------------------------------------
# Export
# ----------------------------------------------------------------------------
EXPORT_OPTIONS = [
    "Patient info (JSON)",
    "Images (PNG)",
    "Visual field values (CSV)",
    "Visual field grid (PNG)",
    "Conversation (Markdown)",
]


def _png_bytes(img):
    b = io.BytesIO()
    img.convert("RGB").save(b, format="PNG")
    return b.getvalue()


def export_bundle(
    pid, visit, clin_eye, clin_notes, include,
    rnflt, bscan, vf_file, vf_text, eye, age, sex, race, eth, notes, history,
):
    try:
        vf_vals = read_vf(vf_file, vf_text)
    except ValueError as e:
        gr.Warning(str(e) + " The visual field was left out of the export.")
        vf_vals = None

    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", (pid or "").strip()) or "unlabeled"
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(tempfile.mkdtemp(), f"ocular_case_{safe}_{stamp}.zip")
    info = {
        "patient_id": pid or None,
        "visit_date": visit or None,
        "eye_examined": clin_eye or None,
        "clinician_notes": clin_notes or None,
        "demographics": {"age": age, "sex": sex, "race": race, "ethnicity": eth},
        "workspace_notes": notes or None,
        "visual_field_eye_layout": eye,
        "exported_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "model": MODEL_ID,
    }
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        if "Patient info (JSON)" in include:
            z.writestr("patient_info.json", json.dumps(info, indent=2))
        if "Images (PNG)" in include:
            if rnflt is not None:
                z.writestr("rnflt_map.png", _png_bytes(rnflt))
            if bscan is not None:
                z.writestr("oct_bscan.png", _png_bytes(bscan))
        if vf_vals and "Visual field values (CSV)" in include:
            hdr = ",".join(f"TD_{i}" for i in range(1, 53))
            z.writestr("visual_field_td.csv", hdr + "\n" + ",".join(f"{v:g}" for v in vf_vals) + "\n")
        if vf_vals and "Visual field grid (PNG)" in include:
            z.writestr("visual_field_grid.png", _png_bytes(render_vf_grid(vf_vals, eye)))
        if "Conversation (Markdown)" in include:
            md = [f"# Conversation, patient {pid or 'unlabeled'}", ""]
            for m in history or []:
                who = "Clinician" if m["role"] == "user" else "MedGemma"
                md += [f"**{who}:** {m['content']}", ""]
            md.append("_Research aid output; not a diagnosis._")
            z.writestr("conversation.md", "\n".join(md))
    return gr.File(value=path, visible=True), "Bundle ready. Use the download link below to save it."


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
CSS = """
.gradio-container {max-width: 1280px !important; margin: auto;}
#hero {padding: 28px 8px 8px;}
#hero h1 {font-family: 'Source Serif 4', Georgia, serif; font-size: 2.3rem; margin: 0; color: #14232B; letter-spacing: -0.01em;}
#hero p {margin: 6px 0 0; color: #4b5c63; max-width: 70ch;}
#notice {background: #FBF1DC; border-left: 4px solid #C77D1A; padding: 10px 14px; border-radius: 4px; color: #5a3d0b; font-size: 0.92rem;}
.ex .lede {max-width: 78ch; color: #4b5c63;}
.ex .facts {display: grid; grid-template-columns: 11rem 1fr; gap: 4px 12px; margin: 12px 0 18px;}
.ex .facts dt {font-weight: 600; color: #14232B;} .ex .facts dd {margin: 0;}
.ex .tgrid {display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; margin-bottom: 18px;}
.ex .tcard {border: 1px solid #cfd8d6; border-radius: 6px; padding: 4px 16px 12px; background: var(--background-fill-primary);}
.ex .tcard h4 {font-family: 'Source Serif 4', Georgia, serif; font-size: 1.05rem; color: #0F6B6B;}
.ex .pred {font-size: 0.9rem; border-top: 1px dashed #cfd8d6; padding-top: 8px;}
.ex .scores {border-collapse: collapse; width: 100%; max-width: 760px;}
.ex .scores th, .ex .scores td {border-bottom: 1px solid #dbe3e1; padding: 6px 10px; text-align: left;}
.ex .scores td:not(:first-child), .ex .scores th:not(:first-child) {text-align: center;}
"""

theme = gr.themes.Base(
    primary_hue=gr.themes.colors.teal,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("IBM Plex Sans"), "system-ui", "sans-serif"],
).set(body_background_fill="#F3F6F5", block_radius="6px")

patient_ids = [p["id"] for p in EXAMPLES["patients"]]
patient_labels = [(p["title"], p["id"]) for p in EXAMPLES["patients"]]

with gr.Blocks(title="Ocular Scan Companion", theme=theme, css=CSS) as demo:
    gr.HTML(
        "<div id='hero'><h1>Ocular Scan Companion</h1>"
        "<p>Upload OCT, RNFLT, visual field and background data, then ask MedGemma about it "
        "in plain language.</p></div>"
    )
    gr.HTML(
        "<div id='notice'>Research tool. Outputs are not a diagnosis and do not replace clinical "
        "judgement. Use de-identified data unless your institution approves otherwise.</div>"
    )

    with gr.Tabs() as tabs:
        # ------------------------------------------------------------------ Workspace
        with gr.Tab("Workspace", id="workspace"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, min_width=340):
                    with gr.Accordion("Imaging", open=True):
                        rnflt = gr.Image(label="RNFLT map", type="pil", sources=["upload"], height=220)
                        bscan = gr.Image(label="Optic nerve head OCT B-scan", type="pil", sources=["upload"], height=220)
                    with gr.Accordion("Visual field (52 TD values)", open=False):
                        eye = gr.Radio(["Right eye (OD)", "Left eye (OS)"], value="Right eye (OD)", label="Eye layout")
                        vf_file = gr.File(label="CSV or TXT with 52 values", file_types=[".csv", ".txt", ".tsv"], type="filepath")
                        gr.DownloadButton("Download CSV template", value=str(BASE_DIR / "vf_template.csv"), size="sm")
                        vf_text = gr.Textbox(label="…or paste 52 values", lines=2, placeholder="-1.2, 0.5, -3.1, …")
                        vf_status = gr.Markdown("No visual field loaded yet.")
                        vf_plot = gr.Image(label="Visual field grid", interactive=False, height=260)
                    with gr.Accordion("Patient background", open=False):
                        age = gr.Number(label="Age", precision=1, minimum=0, maximum=120)
                        sex = gr.Dropdown(SEX_CHOICES, label="Sex", value=None)
                        race = gr.Dropdown(RACE_CHOICES, label="Race", value=None)
                        eth = gr.Dropdown(ETHNICITY_CHOICES, label="Ethnicity", value=None)
                        notes = gr.Textbox(label="Clinical notes (optional)", lines=3)
                    with gr.Accordion("Model settings", open=False):
                        max_tokens = gr.Slider(128, 1500, value=600, step=64, label="Max response length (tokens)")

                with gr.Column(scale=7):
                    chatbot = gr.Chatbot(type="messages", height=520, label="MedGemma", show_copy_button=True)
                    with gr.Row():
                        msg = gr.Textbox(
                            show_label=False, scale=6, lines=1, max_lines=6,
                            placeholder="Ask about the scans, the visual field, or the combination…",
                        )
                        send = gr.Button("Send", variant="primary", scale=1)
                    with gr.Row():
                        clear = gr.Button("Clear chat", size="sm")
                    gr.Markdown("**Quick questions**")
                    with gr.Row():
                        for q in QUICK_PROMPTS:
                            gr.Button(q, size="sm").click(lambda q=q: q, None, msg)

        # ------------------------------------------------------------------ Example
        with gr.Tab("Example workflow", id="example"):
            ex_pick = gr.Dropdown(patient_labels, value=patient_ids[0], label="Sample patient")
            with gr.Row():
                ex_rn = gr.Image(label="RNFLT map", interactive=False, height=300)
                ex_bs = gr.Image(label="Central B-scan", interactive=False, height=300)
            ex_html = gr.HTML()
            ex_load = gr.Button("Load this patient into the workspace", variant="primary")

        # ------------------------------------------------------------------ Export
        with gr.Tab("Export", id="export"):
            gr.Markdown(
                "Save the current case to your device as a ZIP. Optional fields below are "
                "added to `patient_info.json`; leave them empty if you prefer."
            )
            with gr.Accordion("Optional patient info", open=True):
                with gr.Row():
                    x_pid = gr.Textbox(label="Patient / case ID", placeholder="e.g. data_0325")
                    x_visit = gr.Textbox(label="Visit date", placeholder="YYYY-MM-DD")
                    x_eye = gr.Dropdown(["Right eye (OD)", "Left eye (OS)", "Both"], label="Eye examined", value=None)
                x_notes = gr.Textbox(label="Clinician notes", lines=3)
            x_inc = gr.CheckboxGroup(EXPORT_OPTIONS, value=EXPORT_OPTIONS, label="Include in file")
            x_btn = gr.Button("Create export file", variant="primary")
            x_status = gr.Markdown()
            x_file = gr.File(label="Your file", visible=False)

        # ------------------------------------------------------------------ About
        with gr.Tab("About"):
            gr.Markdown(
                f"""
**Model:** `{MODEL_ID}` (open weights from Hugging Face, loaded on first question).
**Visual field layout:** 24-2 pattern, 52 points (blind-spot points excluded), values read
row by row from top to bottom, left to right as displayed. Switch the eye layout to mirror it.
If your files use another order, edit `VF_ROWS_OD` in `app.py`.
**Accepted VF files:** one row with columns `TD_1…TD_52`, or one column named `td` with 52 rows,
or any text containing 52 numbers.
"""
            )

    # ---------------------------------------------------------------- wiring
    vf_inputs = [vf_file, vf_text, eye]
    for c in (vf_file, vf_text, eye):
        c.change(preview_vf, vf_inputs, [vf_plot, vf_status])

    ws_inputs = [rnflt, bscan, vf_file, vf_text, eye, age, sex, race, eth, notes]
    chat_in = [msg, chatbot] + ws_inputs + [max_tokens]
    msg.submit(chat, chat_in, [chatbot, msg])
    send.click(chat, chat_in, [chatbot, msg])
    clear.click(lambda: [], None, chatbot)

    def _show_example(pid):
        rn, bs = example_images(pid)
        return rn, bs, render_example(pid)

    ex_pick.change(_show_example, ex_pick, [ex_rn, ex_bs, ex_html])
    demo.load(_show_example, ex_pick, [ex_rn, ex_bs, ex_html])
    ex_load.click(
        load_example_into_workspace, ex_pick,
        [rnflt, bscan, vf_file, vf_text, age, sex, race, eth, notes, chatbot, tabs],
    )

    x_btn.click(
        export_bundle,
        [x_pid, x_visit, x_eye, x_notes, x_inc] + ws_inputs + [chatbot],
        [x_file, x_status],
    )

demo.queue()

if __name__ == "__main__":
    password = os.getenv("APP_PASSWORD")
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", 7860)),
        share=os.getenv("SHARE") == "1",
        auth=(os.getenv("APP_USER", "clinician"), password) if password else None,
    )
