import html
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

st.set_page_config(page_title="OceanTrace AI", page_icon="🌊", layout="centered")

# ---------- Theme (white background, red accents) ----------
CSS = """
<style>
.stApp { background:#ffffff; color:#1f2937; }
.block-container { max-width: 900px; padding-top: 1.5rem; }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }

.hero { background:linear-gradient(135deg,#b91c1c,#ef4444); border-radius:16px;
        padding:20px 24px; margin-bottom:16px; }
.hero h2 { margin:0; color:#fff; font-size:1.3rem; }
.hero p  { margin:6px 0 0; color:#fee2e2; font-size:.82rem; }

.grid { display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin-bottom:18px; }
.stat { background:#fff5f5; border:1px solid #fecaca; border-radius:12px; padding:12px 14px; }
.stat .l { font-size:.68rem; color:#6b7280; }
.stat .v { font-size:1.5rem; font-weight:700; color:#b91c1c; margin-top:2px; }

.type { font-size:.95rem; font-weight:700; color:#111827; margin:22px 0 10px; }
.badge { display:inline-block; font-size:.7rem; font-weight:700; padding:3px 10px;
         border-radius:999px; margin-bottom:8px; }
.b-pol   { background:#fee2e2; color:#b91c1c; border:1px solid #fca5a5; }
.b-clean { background:#dcfce7; color:#166534; border:1px solid #86efac; }

.ro { font-size:.85rem; font-weight:700; color:#111827; margin:4px 0 6px; }
.rl { margin:0; padding-left:20px; }
.rl li { font-size:.82rem; margin:7px 0; color:#1f2937; }
.rl li span { display:block; font-size:.72rem; color:#6b7280; }

.overall { background:#fff5f5; border-left:4px solid #ef4444; border-radius:8px;
           padding:10px 14px; font-size:.82rem; margin-top:10px; }
.overall.clean { background:#f0fdf4; border-left-color:#22c55e; }
.note { font-size:.68rem; color:#6b7280; margin-top:18px; }
[data-testid="stFileUploader"] section { background:#fff5f5; border:1px dashed #f87171; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ---------- Knowledge base (matched against detector class names) ----------
KB = [
    (("plastic", "bottle", "bag", "cup", "wrapper", "container"),
     "Single-use plastic from shorelines, tourism and urban runoff",
     "Ingestion by fish and turtles; microplastic build-up",
     "Organise reef and shoreline cleanups; cut single-use plastic upstream"),
    (("net", "rope", "fishing", "line", "trap"),
     "Abandoned or lost fishing gear (ghost gear)",
     "Entanglement of turtles, fish and marine mammals",
     "Remove gear with trained divers; promote gear-marking schemes"),
    (("can", "metal", "tin", "barrel", "drum"),
     "Dumped household or industrial metal waste",
     "Chemical leaching and seabed habitat damage",
     "Recover and recycle; check for hazardous contents first"),
    (("glass",),
     "Discarded glass bottles and debris",
     "Injury risk to wildlife and divers",
     "Manual removal during dives; support deposit-return schemes"),
    (("tire", "tyre", "rubber"),
     "Dumped tyres and vehicle waste",
     "Toxic leachate and habitat disturbance",
     "Coordinate heavy-item recovery with coastal authorities"),
    (("cloth", "textile", "fabric", "shoe"),
     "Textile waste entering through drainage or dumping",
     "Synthetic fibre release and entanglement",
     "Remove debris; support textile recycling campaigns"),
]
GENERIC = (
    "Land-based runoff, tourism waste or lost fishing gear",
    "Ingestion, entanglement and injury to fish, turtles and corals",
    "Plan a supervised cleanup and log the location for follow-up",
)
HABITAT = "Debris can smother coral and seabed habitat and release microplastics over time"

POLLUTED_PROMPTS = [
    "an underwater photo with plastic bottles and trash on the seabed",
    "an underwater photo with a discarded fishing net and garbage",
    "a polluted ocean floor covered with debris",
]
CLEAN_PROMPTS = [
    "a clear underwater coral reef with colorful fish",
    "a clean underwater scene with healthy corals",
    "clean blue ocean water with marine life",
]


def kb_lookup(name):
    n = name.lower()
    for keys, src, risk, act in KB:
        if any(k in n for k in keys):
            return src, risk, act
    return GENERIC


# ---------- Hugging Face / AI models ----------
@st.cache_resource(show_spinner="Loading scene classifier from Hugging Face...")
def load_clip(model_id):
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(model_id).eval()
    return model, CLIPProcessor.from_pretrained(model_id)


def pollution_score(clip, image):
    """Probability (0-1) that the underwater scene contains pollution."""
    import torch

    model, proc = clip
    texts = POLLUTED_PROMPTS + CLEAN_PROMPTS
    inputs = proc(text=texts, images=image, return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = model(**inputs).logits_per_image[0]
    probs = logits.softmax(dim=0)
    return float(probs[: len(POLLUTED_PROMPTS)].sum())


@st.cache_resource(show_spinner="Loading detector...")
def load_yolo(repo="", fname="", weights_bytes=None):
    from ultralytics import YOLO

    if weights_bytes:
        with open("uploaded_weights.pt", "wb") as f:
            f.write(weights_bytes)
        return YOLO("uploaded_weights.pt")
    from huggingface_hub import hf_hub_download

    return YOLO(hf_hub_download(repo_id=repo, filename=fname))


def run_detector(model, image, conf, iou):
    res = model.predict(np.array(image), conf=conf, iou=iou, verbose=False)[0]
    annotated = cv2.cvtColor(res.plot(), cv2.COLOR_BGR2RGB)
    rows = [{"class": res.names[int(b.cls[0])], "confidence": float(b.conf[0])} for b in res.boxes]
    return annotated, pd.DataFrame(rows, columns=["class", "confidence"])


# ---------- Report builder ----------
def build_report(polluted, df, p_poll):
    if polluted:
        kb = [kb_lookup(c) for c in df["class"].unique()] or [GENERIC]
        join = lambda i: "; ".join(dict.fromkeys(k[i] for k in kb))
        if not df.empty:
            counts = df["class"].value_counts()
            found = ", ".join(f"{n} {c.replace('_', ' ')}" for c, n in counts.items())
            first = f"{found} (avg {df['confidence'].mean():.0%})"
        else:
            first = f"Scene classifier flags visible pollution ({p_poll:.0%})"
        items = [
            ("Marine debris detected", first),
            ("Possible pollution sources", join(0)),
            ("Risks to marine animals", join(1)),
            ("Habitat impact", HABITAT),
            ("Cleanup recommendations", join(2)),
        ]
        overall = "Visible marine debris identified. Further inspection and cleanup are recommended."
    else:
        conf = f"Confidence {1 - p_poll:.0%}" if p_poll is not None else ""
        items = [
            ("No target debris detected", conf),
            ("Visually clear underwater scene", ""),
            ("Marine habitat observations", "No visible waste; habitat appears undisturbed"),
            ("Environmental protection recommendations", "Avoid littering and anchoring on coral"),
            ("Continue regular monitoring", ""),
        ]
        overall = "No target pollution identified. Continue regular monitoring."
    return items, overall


def stretch(fn, *args, **kw):
    """Full-width widgets that work on old and new Streamlit versions."""
    try:
        return fn(*args, width="stretch", **kw)
    except Exception:
        return fn(*args, use_container_width=True, **kw)


# ---------- Sidebar ----------
with st.sidebar:
    st.header("Settings")
    use_clip = st.checkbox("Scene classifier (Hugging Face CLIP)", value=True)
    clip_id = st.text_input("CLIP model ID", "openai/clip-vit-base-patch32")
    sensitivity = st.slider("Pollution threshold", 0.2, 0.9, 0.5, 0.05,
                            help="Scene is flagged as polluted above this score")
    st.markdown("---")
    st.subheader("Object detector (optional)")
    weights = st.file_uploader("Custom YOLO weights (.pt)", type=["pt"])
    hf_repo = st.text_input("Hugging Face repo ID")
    hf_file = st.text_input("Weights filename (e.g. best.pt)")
    conf = st.slider("Detection confidence", 0.05, 0.95, 0.25, 0.05)
    iou = st.slider("IoU threshold", 0.1, 0.95, 0.45, 0.05)

use_detector = bool(weights) or bool(hf_repo and hf_file)

# ---------- Header ----------
st.markdown(
    '<div class="hero"><h2>🌊 OceanTrace AI</h2>'
    "<p>Marine Pollution Detection &amp; Intelligence</p></div>",
    unsafe_allow_html=True,
)

files = st.file_uploader(
    "Upload underwater images",
    type=["jpg", "jpeg", "png", "webp", "bmp"],
    accept_multiple_files=True,
)

if not files:
    st.info("Upload one or more underwater images to generate pollution reports.")
    st.stop()

if not use_clip and not use_detector:
    st.error("Turn on the scene classifier or add detector weights in the sidebar.")
    st.stop()

clip = load_clip(clip_id) if use_clip else None
yolo = load_yolo(hf_repo, hf_file, weights.getvalue() if weights else None) if use_detector else None

# ---------- Analyse ----------
results = []
with st.spinner("Analysing images..."):
    for f in files:
        img = Image.open(f).convert("RGB")
        annotated, df = img, pd.DataFrame(columns=["class", "confidence"])
        if yolo is not None:
            annotated, df = run_detector(yolo, img, conf, iou)
        p_poll = pollution_score(clip, img) if clip is not None else None
        polluted = len(df) > 0 or (p_poll is not None and p_poll >= sensitivity)
        items, overall = build_report(polluted, df, p_poll)
        results.append(
            {"name": f.name, "image": annotated, "polluted": polluted,
             "df": df, "items": items, "overall": overall}
        )

# ---------- Summary tiles ----------
n_pol = sum(r["polluted"] for r in results)
n_obj = sum(len(r["df"]) for r in results)
TILES = (
    '<div class="grid">'
    f'<div class="stat"><div class="l">Images analysed</div><div class="v">{len(results)}</div></div>'
    f'<div class="stat"><div class="l">Pollution detected</div><div class="v">{n_pol}</div></div>'
    f'<div class="stat"><div class="l">Clean scenes</div><div class="v">{len(results) - n_pol}</div></div>'
    f'<div class="stat"><div class="l">Objects detected</div><div class="v">{n_obj}</div></div>'
    "</div>"
)
st.markdown(TILES, unsafe_allow_html=True)

# ---------- Report cards ----------
text_parts = [f"OceanTrace AI Report - {datetime.now():%d %b %Y %H:%M}"]
for i, r in enumerate(results, 1):
    kind = "Polluted underwater image" if r["polluted"] else "Clean underwater image"
    st.markdown(f'<div class="type">Image {i}: {kind} <small>({html.escape(r["name"])})</small></div>',
                unsafe_allow_html=True)
    left, right = st.columns([5, 6], gap="large")
    with left:
        stretch(st.image, r["image"])
    with right:
        badge = (
            '<span class="badge b-pol">Pollution detected</span>'
            if r["polluted"]
            else '<span class="badge b-clean">No target pollution detected</span>'
        )
        lis = "".join(
            f"<li><b>{html.escape(t)}</b>" + (f"<span>{html.escape(d)}</span>" if d else "") + "</li>"
            for t, d in r["items"]
        )
        st.markdown(f'{badge}<div class="ro">Report output</div><ul class="rl">{lis}</ul>',
                    unsafe_allow_html=True)
    cls = "overall" if r["polluted"] else "overall clean"
    st.markdown(f'<div class="{cls}"><b>Overall assessment:</b> {html.escape(r["overall"])}</div>',
                unsafe_allow_html=True)
    text_parts.append(
        f"\nImage {i}: {r['name']} - {kind}\n"
        + "\n".join(f"- {t}: {d}" if d else f"- {t}" for t, d in r["items"])
        + f"\nOverall assessment: {r['overall']}"
    )

stretch(st.download_button, "Download report (.txt)", "\n".join(text_parts).encode(),
        "oceantrace_report.txt")

st.markdown(
    '<div class="note">AI-generated estimate. Verify findings manually before taking action.</div>',
    unsafe_allow_html=True,
)




 

   

     



