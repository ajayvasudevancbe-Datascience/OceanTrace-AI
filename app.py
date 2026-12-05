import io
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="OceanTrace AI", page_icon="🌊", layout="centered")

# ---------- Theme (matches the OceanTrace dashboard) ----------
st.markdown(
    """
    <style>
    .stApp { background: #05090b; color: #e5eef0; }
    .block-container { max-width: 480px; padding-top: 1.5rem; }
    header[data-testid="stHeader"] { background: transparent; }
    #MainMenu, footer { visibility: hidden; }

    .hero { background: linear-gradient(135deg,#0b3a4f,#0c4a63); border: 1px solid #14566f;
            border-radius: 14px; padding: 16px 18px; margin-bottom: 12px; }
    .hero-top { display:flex; justify-content:space-between; align-items:center; }
    .hero h2 { margin:0; font-size:1.05rem; color:#fff; }
    .hero p  { margin:10px 0 0; font-size:.72rem; color:#9fd3e6; }

    .badge { font-size:.62rem; padding:2px 8px; border-radius:6px; font-weight:600; }
    .b-green  { background:#0d3b24; color:#3ddc84; border:1px solid #14633b; }
    .b-orange { background:#3b1a0b; color:#ff8a3d; border:1px solid #7a3510; }

    .grid { display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-bottom:6px; }
    .stat { background:#08141a; border:1px solid #0f2630; border-radius:10px; padding:12px 14px; }
    .stat .l { font-size:.65rem; color:#8aa4ad; }
    .stat .v { font-size:1.45rem; font-weight:700; color:#fff; margin-top:4px; }

    .h { font-size:.8rem; font-weight:700; margin:16px 0 8px; color:#f1f7f8; }

    .card { background:#071217; border:1px solid #17313c; border-radius:12px; padding:12px; }
    .card .t { font-size:.82rem; font-weight:700; margin:10px 0 4px; }
    .card .s { font-size:.62rem; color:#8aa4ad; margin-bottom:8px; }

    .row { display:flex; justify-content:space-between; align-items:center;
           padding:9px 2px; font-size:.78rem; border-bottom:1px solid #0f2027; }
    .row small { color:#7f9aa3; margin-left:6px; }

    .report { background:#071217; border:1px solid #0f2630; border-radius:12px;
              padding:14px 16px; margin-top:10px; }
    .report h4 { margin:0 0 8px; font-size:.82rem; }
    .report ul { margin:0; padding-left:20px; }
    .report li { font-size:.76rem; margin:8px 0; }
    .report li span { display:block; font-size:.68rem; color:#8aa4ad; font-weight:400; }
    .note { font-size:.64rem; color:#8aa4ad; margin-top:14px; }
    [data-testid="stFileUploader"] section { background:#071217; border:1px dashed #1c4252; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Pollution knowledge base ----------
KB = [
    (("plastic", "bottle", "bag", "cup", "wrapper", "container"),
     "Single-use plastic waste from shorelines, tourism and urban runoff",
     "Microplastic formation, ingestion by marine life, coral smothering",
     "Organise shoreline and reef cleanups; reduce single-use plastic upstream"),
    (("net", "rope", "fishing", "line", "trap"),
     "Abandoned, lost or discarded fishing gear (ghost gear)",
     "Entanglement of turtles, fish and mammals; continued ghost fishing",
     "Safely remove gear with trained divers; promote gear-marking schemes"),
    (("can", "metal", "tin", "barrel", "drum"),
     "Dumped household or industrial metal waste",
     "Chemical leaching and habitat damage on the seabed",
     "Recover and recycle; inspect for hazardous contents before removal"),
    (("glass",),
     "Discarded glass bottles and debris",
     "Injury risk to wildlife and divers; long-lasting seabed debris",
     "Manual removal during dives; strengthen deposit-return programmes"),
    (("tire", "tyre", "rubber"),
     "Dumped tyres and vehicle waste",
     "Toxic leachate and habitat disturbance",
     "Coordinate heavy-item recovery with port or coastal authorities"),
    (("cloth", "textile", "fabric", "shoe"),
     "Textile and clothing waste entering via drainage or dumping",
     "Synthetic fibre release and entanglement",
     "Remove debris; support textile recycling and waste-management campaigns"),
]
DEFAULT_KB = ("Unclassified debris of unknown origin",
              "Possible habitat disturbance and harm to marine life",
              "Verify manually and log the location for follow-up")


def lookup(name: str):
    n = name.lower()
    for keys, src, risk, act in KB:
        if any(k in n for k in keys):
            return src, risk, act
    return DEFAULT_KB


# ---------- Model ----------
@st.cache_resource(show_spinner="Loading model...")
def load_model(name, repo="", fname="", weights_bytes=None):
    if weights_bytes:
        with open("uploaded_weights.pt", "wb") as f:
            f.write(weights_bytes)
        return YOLO("uploaded_weights.pt")
    if repo and fname:
        from huggingface_hub import hf_hub_download
        return YOLO(hf_hub_download(repo_id=repo, filename=fname))
    return YOLO(name)


def detect(model, image, conf, iou):
    res = model.predict(np.array(image.convert("RGB")), conf=conf, iou=iou, verbose=False)[0]
    annotated = cv2.cvtColor(res.plot(), cv2.COLOR_BGR2RGB)
    rows = [{"class": res.names[int(b.cls[0])], "confidence": float(b.conf[0])} for b in res.boxes]
    return annotated, pd.DataFrame(rows, columns=["class", "confidence"])


# ---------- Session stats ----------
S = st.session_state
S.setdefault("images", 0)
S.setdefault("objects", 0)
S.setdefault("classes", set())
S.setdefault("conf_sum", 0.0)
S.setdefault("last_key", None)

with st.sidebar:
    st.header("⚙️ Settings")
    weights = st.file_uploader("Custom weights (.pt)", type=["pt"])
    model_name = st.text_input("Model name / path", "yolov8n.pt")
    with st.expander("Load from Hugging Face"):
        hf_repo = st.text_input("Repo ID")
        hf_file = st.text_input("Filename")
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    iou = st.slider("IoU threshold", 0.1, 0.95, 0.45, 0.05)
    if st.button("Reset statistics"):
        S.images, S.objects, S.classes, S.conf_sum, S.last_key = 0, 0, set(), 0.0, None
        st.rerun()

# ---------- Header ----------
st.markdown(
    """<div class="hero">
      <div class="hero-top"><h2>🌊 OceanTrace AI</h2><span class="badge b-green">AI Dashboard</span></div>
      <p>Marine Pollution Detection &amp; Intelligence</p></div>""",
    unsafe_allow_html=True,
)

# ---------- Upload + inference ----------
st.markdown('<div class="h">Image Analysis</div>', unsafe_allow_html=True)
upload = st.file_uploader("Upload underwater image", type=["jpg", "jpeg", "png", "webp", "bmp"],
                          label_visibility="collapsed")

annotated, df = None, pd.DataFrame(columns=["class", "confidence"])
if upload:
    image = Image.open(upload)
    model = load_model(model_name, hf_repo, hf_file, weights.getvalue() if weights else None)
    with st.spinner("Analysing image..."):
        annotated, df = detect(model, image, conf, iou)
    key = (upload.name, upload.size, conf, iou)
    if key != S.last_key:  # count each analysis once, not on every rerun
        S.last_key = key
        S.images += 1
        S.objects += len(df)
        S.classes |= set(df["class"])
        S.conf_sum += float(df["confidence"].sum())

avg_conf = f"{S.conf_sum / S.objects:.0%}" if S.objects else "–"

# ---------- Stat tiles ----------
st.markdown(
    f"""<div class="grid">
    <div class="stat"><div class="l">Images Analyzed</div><div class="v">{S.images}</div></div>
    <div class="stat"><div class="l">Objects Detected</div><div class="v">{S.objects}</div></div>
    <div class="stat"><div class="l">Pollution Categories</div><div class="v">{len(S.classes)}</div></div>
    <div class="stat"><div class="l">Average Confidence</div><div class="v">{avg_conf}</div></div></div>""",
    unsafe_allow_html=True,
)

# ---------- Image card ----------
with st.container(border=True):
    if annotated is not None:
        st.image(annotated, use_container_width=True)
        badge = '<span class="badge b-green">Live result</span>'
    else:
        st.info("Upload an underwater image to start the analysis.")
        badge = '<span class="badge b-green">Example preview only</span>'
    st.markdown(
        f"""<div class="t" style="font-weight:700;font-size:.82rem">Upload underwater image</div>
        <div class="s" style="font-size:.62rem;color:#8aa4ad;margin:4px 0 8px">
        AI detection · Bounding boxes · Object classification</div>{badge}""",
        unsafe_allow_html=True,
    )

# ---------- Detection & Report ----------
st.markdown('<div class="h">Detection &amp; Report</div>', unsafe_allow_html=True)
if df.empty:
    st.markdown('<div class="row"><span>No pollution objects detected</span></div>', unsafe_allow_html=True)
else:
    summary = (df.groupby("class")["confidence"].agg(["count", "mean"])
                 .sort_values("count", ascending=False).reset_index())
    rows = "".join(
        f'<div class="row"><span>{r["class"].replace("_", " ").title()}'
        f'<small>×{int(r["count"])} · {r["mean"]:.0%}</small></span>'
        f'<span class="badge b-orange">Detected</span></div>'
        for _, r in summary.iterrows()
    )
    st.markdown(rows, unsafe_allow_html=True)

# ---------- Environmental Intelligence Report ----------
if df.empty:
    items = [("Detected object summary", "Nothing detected at the current confidence threshold."),
             ("Possible pollution sources", "Not available."),
             ("Environmental risks", "Not available."),
             ("Recommended actions", "Lower the threshold or try a clearer image.")]
    report_txt = "No pollution detected."
else:
    names = [n.replace("_", " ") for n in summary["class"]]
    objs = "; ".join(f'{int(r["count"])} {r["class"].replace("_", " ")}' for _, r in summary.iterrows())
    kb = [lookup(n) for n in summary["class"]]
    items = [
        ("Detected object summary", f"{len(df)} object(s) across {len(names)} categories: {objs}."),
        ("Possible pollution sources", " | ".join(dict.fromkeys(k[0] for k in kb))),
        ("Environmental risks", " | ".join(dict.fromkeys(k[1] for k in kb))),
        ("Recommended actions", " | ".join(dict.fromkeys(k[2] for k in kb))),
    ]
    report_txt = "\n\n".join(f"{t}\n{d}" for t, d in items)

lis = "".join(f"<li><b>{t}</b><span>{d}</span></li>" for t, d in items)
st.markdown(
    f'<div class="report"><h4>Environmental Intelligence Report</h4><ul>{lis}</ul></div>',
    unsafe_allow_html=True,
)

# ---------- Downloads ----------
if annotated is not None:
    c1, c2 = st.columns(2)
    full = f"OceanTrace AI Report - {datetime.now():%d %b %Y %H:%M}\n\n{report_txt}"
    c1.download_button("⬇️ Report (.txt)", full.encode(), "oceantrace_report.txt", use_container_width=True)
    buf = io.BytesIO()
    Image.fromarray(annotated).save(buf, format="PNG")
    c2.download_button("⬇️ Image (.png)", buf.getvalue(), "oceantrace_annotated.png", use_container_width=True)

st.markdown(
    '<div class="note">Figures reflect model results for images analysed in this session.</div>',
    unsafe_allow_html=True,
)



        )

 

   

     



