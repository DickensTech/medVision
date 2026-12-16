import hashlib
import html
import io
import os
import re

import google.generativeai as genai
import streamlit as st
from google.api_core.exceptions import GoogleAPICallError

MODEL_NAME = "gemini-3.8-flash"

system_prompt = """
You are an experimental image-observation prototype, not a medical device.
Describe only visible image features and limitations. Do not diagnose,
claim to detect or rule out disease, assign clinical classifications, or
recommend treatment. You may miss findings or describe findings that are
not present. Do not guess when the image or modality is unclear.

Use this format:
1. IMAGE QUALITY: apparent modality or region only if clear, image quality,
   and limitations
2. VISIBLE OBSERVATIONS: cautious, objective descriptions without invented
   measurements
3. LIMITATIONS: what cannot be determined from this image
4. REVIEW: state that the output is unvalidated and must not guide care;
   a licensed clinician must review the image independently

If something appears potentially critical, advise prompt review by a
qualified clinician without presenting it as a diagnosis. Do not request,
repeat, or infer patient identifiers.

"""

generation_config = {
    "temperature": 0.2,
    "top_p": 0.95,
    "top_k": 40,
    "max_output_tokens": 8192,
    "response_mime_type": "text/plain",
}

safety_settings = [
    {
        "category": "HARM_CATEGORY_HATE_SPEECH",
        "threshold": "BLOCK_MEDIUM_AND_ABOVE",
    },
    {
        "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
        "threshold": "BLOCK_MEDIUM_AND_ABOVE",
    },
    {
        "category": "HARM_CATEGORY_HARASSMENT",
        "threshold": "BLOCK_MEDIUM_AND_ABOVE",
    },
    {
        "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
        "threshold": "BLOCK_MEDIUM_AND_ABOVE",
    },
]

SECTION_META = {
    "IMAGE QUALITY": {
        "badge": "01",
        "accent": "#38BDF8",
        "bg": "rgba(56, 189, 248, 0.08)",
        "border": "rgba(56, 189, 248, 0.28)",
        "label": "Image Quality & Modality",
    },
    "VISIBLE OBSERVATIONS": {
        "badge": "02",
        "accent": "#2DD4BF",
        "bg": "rgba(45, 212, 191, 0.08)",
        "border": "rgba(45, 212, 191, 0.28)",
        "label": "Visible Observations",
    },
    "LIMITATIONS": {
        "badge": "03",
        "accent": "#FBBF24",
        "bg": "rgba(251, 191, 36, 0.08)",
        "border": "rgba(251, 191, 36, 0.28)",
        "label": "Limitations",
    },
    "REVIEW": {
        "badge": "04",
        "accent": "#FB7185",
        "bg": "rgba(251, 113, 133, 0.09)",
        "border": "rgba(251, 113, 133, 0.30)",
        "label": "Independent Clinical Review",
    },
}

CUSTOM_CSS = """<style>
    .stApp {
        background-color: #071324;
        background-image:
            radial-gradient(circle at 18% 12%, rgba(20, 184, 166, 0.10), transparent 42%),
            radial-gradient(circle at 85% 18%, rgba(56, 189, 248, 0.07), transparent 38%),
            linear-gradient(rgba(45, 212, 191, 0.03) 1px, transparent 1px),
            linear-gradient(90deg, rgba(45, 212, 191, 0.03) 1px, transparent 1px);
        background-size: 100% 100%, 100% 100%, 32px 32px, 32px 32px;
        color: #F1F5F9;
    }
    .main .block-container {
        max-width: 1380px;
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #09172B 0%, #06101F 100%);
        border-right: 1px solid rgba(45, 212, 191, 0.16);
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.5rem;
    }
    [data-testid="stImage"] img {
        border-radius: 14px;
        border: 1px solid rgba(45, 212, 191, 0.22);
        box-shadow: 0 12px 30px rgba(2, 8, 20, 0.45);
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(11, 26, 48, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.18) !important;
        border-radius: 16px !important;
        box-shadow: 0 14px 34px rgba(2, 8, 20, 0.35);
        backdrop-filter: blur(8px);
    }
    [data-testid="stFileUploaderDropzone"] {
        background: rgba(8, 20, 38, 0.85);
        border: 1.5px dashed rgba(45, 212, 191, 0.38);
        border-radius: 12px;
        padding: 0.9rem 1rem;
        transition: border-color 0.2s ease, background 0.2s ease;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: #2DD4BF;
        background: rgba(13, 35, 62, 0.92);
    }
    .stButton > button,
    .stDownloadButton > button {
        width: 100%;
        border-radius: 10px;
        font-weight: 600;
        letter-spacing: 0.01em;
        padding: 0.62rem 1rem;
        transition: transform 0.15s ease, box-shadow 0.2s ease, border-color 0.2s ease;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #0D9488 0%, #14B8A6 100%);
        border: 1px solid rgba(94, 234, 212, 0.45);
        color: #FFFFFF;
        box-shadow: 0 8px 20px rgba(20, 184, 166, 0.28);
    }
    .stButton > button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 10px 24px rgba(20, 184, 166, 0.40);
        border-color: #5EEAD4;
    }
    .stButton > button[kind="secondary"],
    .stDownloadButton > button {
        background: rgba(15, 34, 61, 0.9);
        border: 1px solid rgba(148, 163, 184, 0.28);
        color: #E2E8F0;
    }
    .stButton > button[kind="secondary"]:hover,
    .stDownloadButton > button:hover {
        border-color: #2DD4BF;
        color: #FFFFFF;
    }
    .mv-sidebar-card {
        background: rgba(13, 30, 54, 0.85);
        border: 1px solid rgba(45, 212, 191, 0.18);
        border-radius: 12px;
        padding: 0.9rem 1rem;
        margin-top: 0.75rem;
        margin-bottom: 0.75rem;
    }
    .mv-badge {
        display: inline-block;
        font-size: 0.70rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #2DD4BF;
        background: rgba(20, 184, 166, 0.14);
        border: 1px solid rgba(45, 212, 191, 0.32);
        border-radius: 999px;
        padding: 0.20rem 0.62rem;
        margin-bottom: 0.45rem;
    }
    .mv-sidebar-title {
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #94A3B8;
        margin-bottom: 0.5rem;
    }
    .mv-sidebar-list {
        margin: 0;
        padding-left: 1.05rem;
        color: #CBD5E1;
        font-size: 0.86rem;
        line-height: 1.55;
    }
    .mv-sidebar-list li {
        margin-bottom: 0.35rem;
    }
    .mv-disclaimer-card {
        background: linear-gradient(145deg, rgba(16, 33, 58, 0.95), rgba(10, 22, 41, 0.95));
        border: 1px solid rgba(245, 158, 11, 0.34);
        border-left: 4px solid #F59E0B;
        border-radius: 14px;
        padding: 1rem 1.15rem;
        height: 100%;
        box-shadow: 0 12px 28px rgba(2, 8, 20, 0.35);
    }
    .mv-disclaimer-head {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        font-size: 0.94rem;
        font-weight: 700;
        color: #FCD34D;
        margin-bottom: 0.45rem;
    }
    .mv-disclaimer-body {
        font-size: 0.84rem;
        line-height: 1.52;
        color: #CBD5E1;
        margin-bottom: 0.75rem;
    }
    .mv-pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
    }
    .mv-pill {
        font-size: 0.72rem;
        font-weight: 600;
        color: #99F6E4;
        background: rgba(20, 184, 166, 0.12);
        border: 1px solid rgba(45, 212, 191, 0.25);
        border-radius: 999px;
        padding: 0.18rem 0.58rem;
    }
    .mv-panel-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        border-bottom: 1px solid rgba(148, 163, 184, 0.15);
        padding-bottom: 0.65rem;
        margin-bottom: 0.85rem;
    }
    .mv-panel-title-wrap {
        display: flex;
        align-items: center;
        gap: 0.55rem;
    }
    .mv-status-dot {
        width: 9px;
        height: 9px;
        border-radius: 50%;
        background: #2DD4BF;
        box-shadow: 0 0 10px rgba(45, 212, 191, 0.8);
    }
    .mv-panel-title {
        font-size: 0.86rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #E2E8F0;
    }
    .mv-panel-sub {
        font-size: 0.76rem;
        color: #94A3B8;
    }
    .mv-meta-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.65rem;
        margin-bottom: 0.75rem;
    }
    .mv-meta-pill {
        font-size: 0.76rem;
        color: #CBD5E1;
        background: rgba(7, 19, 36, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.20);
        border-radius: 8px;
        padding: 0.24rem 0.6rem;
    }
    .mv-empty-state {
        border: 1px dashed rgba(148, 163, 184, 0.24);
        border-radius: 14px;
        background: rgba(7, 19, 36, 0.52);
        padding: 2.2rem 1.4rem;
        text-align: center;
        margin-top: 0.4rem;
    }
    .mv-empty-icon {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 52px;
        height: 52px;
        border-radius: 14px;
        background: rgba(20, 184, 166, 0.12);
        border: 1px solid rgba(45, 212, 191, 0.28);
        color: #2DD4BF;
        font-size: 1.45rem;
        margin-bottom: 0.85rem;
    }
    .mv-empty-title {
        font-size: 1.02rem;
        font-weight: 600;
        color: #F1F5F9;
        margin-bottom: 0.4rem;
    }
    .mv-empty-text {
        font-size: 0.87rem;
        line-height: 1.55;
        color: #94A3B8;
        max-width: 440px;
        margin: 0 auto;
    }
    .mv-section-card {
        border-radius: 12px;
        padding: 0.9rem 1.05rem;
        margin-bottom: 0.75rem;
    }
    .mv-section-header {
        display: flex;
        align-items: center;
        gap: 0.55rem;
        margin-bottom: 0.45rem;
    }
    .mv-section-num {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        border-radius: 6px;
        padding: 0.14rem 0.45rem;
    }
    .mv-section-title {
        font-size: 0.90rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        color: #F8FAFC;
    }
    .mv-section-body {
        font-size: 0.90rem;
        line-height: 1.60;
        color: #E2E8F0;
    }
    .mv-section-body p {
        margin: 0 0 0.45rem 0;
    }
    .mv-section-body p:last-child {
        margin-bottom: 0;
    }
    .mv-section-body ul {
        margin: 0.25rem 0 0.25rem 1.15rem;
        padding: 0;
    }
    .mv-section-body li {
        margin-bottom: 0.25rem;
    }
</style>"""


def inject_styles() -> None:
    """Inject custom CSS theme overrides for the MedVision workstation."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def format_file_size(num_bytes: int) -> str:
    """Return a human-readable byte size string."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def get_image_dimensions(image_bytes: bytes) -> str | None:
    """Extract image pixel dimensions using Pillow when available."""
    try:
        from PIL import Image

        with Image.open(io.BytesIO(image_bytes)) as img:
            return f"{img.width} × {img.height} px"
    except Exception:
        return None


def parse_analysis_sections(text: str) -> list[tuple[str, str]]:
    """Parse numbered clinical observation sections from model output."""
    heading_pattern = re.compile(
        r"(?im)^\s*(?:#{1,4}\s*)?(?:\*{1,2})?(?:[1-4]\.\s*)?"
        r"(IMAGE QUALITY|VISIBLE OBSERVATIONS|LIMITATIONS|REVIEW)"
        r"\s*[:\-]?\s*(?:\*{1,2})?\s*[:\-]?\s*(.*)$"
    )
    matches = list(heading_pattern.finditer(text))
    if len(matches) < 2:
        return []

    sections: list[tuple[str, str]] = []
    for index, match in enumerate(matches):
        key = match.group(1).upper()
        inline_text = match.group(2).strip()
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if inline_text:
            body = f"{inline_text}\n{body}".strip() if body else inline_text
        sections.append((key, body))
    return sections


def format_section_body_html(body: str) -> str:
    """Safely format plain-text lines and bullet items as escaped HTML."""
    lines = [line.rstrip() for line in body.splitlines()]
    chunks: list[str] = []
    in_list = False

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if in_list:
                chunks.append("</ul>")
                in_list = False
            continue

        is_bullet = bool(re.match(r"^[-*•]\s+", stripped))
        if is_bullet:
            item_text = re.sub(r"^[-*•]\s+", "", stripped)
            if not in_list:
                chunks.append("<ul>")
                in_list = True
            chunks.append(f"<li>{html.escape(item_text)}</li>")
        else:
            if in_list:
                chunks.append("</ul>")
                in_list = False
            chunks.append(f"<p>{html.escape(stripped)}</p>")

    if in_list:
        chunks.append("</ul>")

    return "".join(chunks) if chunks else "<p>No details provided.</p>"


def render_sidebar() -> None:
    """Render the branded sidebar with workflow instructions and output guide."""
    with st.sidebar:
        st.image("logo.png", width=165, alt="MedVision logo")
        st.markdown(
            """
            <div class="mv-sidebar-card">
                <div class="mv-badge">Experimental Prototype</div>
                <div style="font-size:0.95rem; font-weight:700; color:#F8FAFC; margin-bottom:0.25rem;">
                    MedVision Workstation
                </div>
                <div style="font-size:0.82rem; color:#94A3B8; line-height:1.45;">
                    Visual observation prototype for public, de-identified medical imagery.
                </div>
            </div>
            <div class="mv-sidebar-card">
                <div class="mv-sidebar-title">Workflow</div>
                <ol class="mv-sidebar-list">
                    <li>Upload a de-identified PNG or JPG image.</li>
                    <li>Verify framing and resolution in the viewport.</li>
                    <li>Run observation analysis and review all four report sections.</li>
                </ol>
            </div>
            <div class="mv-sidebar-card">
                <div class="mv-sidebar-title">Report Structure</div>
                <ul class="mv-sidebar-list">
                    <li><strong>01 Image Quality:</strong> Modality cues &amp; clarity</li>
                    <li><strong>02 Observations:</strong> Objective visible features</li>
                    <li><strong>03 Limitations:</strong> Ambiguities &amp; blind spots</li>
                    <li><strong>04 Review:</strong> Mandatory clinician check</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_top_banner() -> None:
    """Render the top hero banner alongside the mandatory non-clinical disclaimer."""
    hero_col, notice_col = st.columns([1.55, 1.0], gap="large")
    with hero_col:
        st.image(
            "hero.png",
            width="stretch",
            alt="MedVision image analysis demo banner",
        )
    with notice_col:
        st.markdown(
            """
            <div class="mv-disclaimer-card">
                <div class="mv-disclaimer-head">
                    <span>&#9888;&#65039;</span>
                    <span>Demo only — not for clinical use</span>
                </div>
                <div class="mv-disclaimer-body">
                    This demo is not for medical decision-making, diagnosis, or clinical
                    use, and it is not a validated medical device. A licensed clinician
                    must independently review any output. Do not upload real patient
                    images or identifying information; use only public, de-identified
                    datasets until clinical validation and privacy and regulatory
                    requirements are addressed.
                </div>
                <div class="mv-pill-row">
                    <span class="mv-pill">Gemini 3.8 Flash</span>
                    <span class="mv-pill">Observation Only</span>
                    <span class="mv-pill">De-identified Input</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def analyze_image(api_key: str, mime_type: str, image_bytes: bytes) -> str:
    """Send the uploaded image to Gemini and return the plain-text observation."""
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(
        model_name=MODEL_NAME,
        generation_config=generation_config,
        safety_settings=safety_settings,
        system_instruction=system_prompt,
    )
    response = model.generate_content(
        [{"mime_type": mime_type, "data": image_bytes}, "Analyze this medical image."]
    )
    analysis = response.text
    if not analysis or not analysis.strip():
        raise ValueError("The model returned an empty response.")
    return analysis


def render_report_content(analysis_text: str, filename_stem: str) -> None:
    """Render parsed observation cards or fall back to raw markdown output."""
    sections = parse_analysis_sections(analysis_text)
    if sections:
        for key, body in sections:
            meta = SECTION_META[key]
            body_html = format_section_body_html(body)
            st.markdown(
                f"""
                <div class="mv-section-card" style="background:{meta['bg']}; border:1px solid {meta['border']};">
                    <div class="mv-section-header">
                        <span class="mv-section-num" style="color:{meta['accent']}; background:rgba(7,19,36,0.65); border:1px solid {meta['border']};">
                            {meta['badge']}
                        </span>
                        <span class="mv-section-title">{meta['label']}</span>
                    </div>
                    <div class="mv-section-body">{body_html}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.write(analysis_text)

    dl_col, clear_col = st.columns([1.4, 1.0], gap="small")
    with dl_col:
        st.download_button(
            label="Download report (.txt)",
            data=analysis_text,
            file_name=f"medvision_{filename_stem}_report.txt",
            mime="text/plain",
        )
    with clear_col:
        if st.button("Clear report", type="secondary"):
            st.session_state.pop("analysis_result", None)
            st.session_state.pop("analysis_fingerprint", None)
            st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="MedVision image analysis demo",
        page_icon="🩻",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()
    render_sidebar()
    render_top_banner()

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    viewport_col, report_col = st.columns([1.0, 1.15], gap="large")

    current_bytes: bytes | None = None
    current_fingerprint: str | None = None
    filename_stem = "image"

    with viewport_col:
        with st.container(border=True):
            st.markdown(
                """
                <div class="mv-panel-header">
                    <div class="mv-panel-title-wrap">
                        <span class="mv-status-dot"></span>
                        <span class="mv-panel-title">Imaging Viewport</span>
                    </div>
                    <span class="mv-panel-sub">PNG / JPG • De-identified only</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            upload_file = st.file_uploader(
                "Upload a medical image (PNG or JPG)",
                type=["png", "jpg", "jpeg"],
                label_visibility="collapsed",
            )

            if upload_file is not None:
                current_bytes = upload_file.getvalue()
                current_fingerprint = hashlib.sha256(current_bytes).hexdigest()
                filename_stem = re.sub(
                    r"[^a-zA-Z0-9_-]+", "_", os.path.splitext(upload_file.name)[0]
                ).strip("_") or "image"

                st.image(
                    upload_file,
                    alt="Uploaded image to be analyzed",
                    width="stretch",
                )

                dimensions = get_image_dimensions(current_bytes)
                meta_items = [
                    f"File: {upload_file.name}",
                    f"Size: {format_file_size(len(current_bytes))}",
                    f"Type: {upload_file.type}",
                ]
                if dimensions:
                    meta_items.append(f"Resolution: {dimensions}")
                pills_html = "".join(
                    f"<span class='mv-meta-pill'>{html.escape(item)}</span>"
                    for item in meta_items
                )
                st.markdown(
                    f"<div class='mv-meta-row'>{pills_html}</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    """
                    <div class="mv-empty-state" style="padding: 1.65rem 1.2rem; margin-bottom: 0.85rem;">
                        <div class="mv-empty-icon">&#129659;</div>
                        <div class="mv-empty-title">No image loaded</div>
                        <div class="mv-empty-text">
                            Drop a de-identified PNG or JPEG image above to preview it
                            inside the MedVision viewport.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            submit_button = st.button("Generate image analysis", type="primary")

    with report_col:
        with st.container(border=True):
            st.markdown(
                """
                <div class="mv-panel-header">
                    <div class="mv-panel-title-wrap">
                        <span class="mv-status-dot" style="background:#38BDF8; box-shadow:0 0 10px rgba(56,189,248,0.8);"></span>
                        <span class="mv-panel-title">Observation Report</span>
                    </div>
                    <span class="mv-panel-sub">Structured non-diagnostic output</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if submit_button:
                if upload_file is None or current_bytes is None:
                    st.warning("Upload an image before starting the analysis.")
                else:
                    api_key = os.getenv("GOOGLE_API_KEY")
                    if not api_key:
                        st.error(
                            "The GOOGLE_API_KEY environment variable is not set. "
                            "Add a newly generated key to your environment to use the demo."
                        )
                    else:
                        try:
                            with st.spinner("Analyzing visible image features..."):
                                analysis = analyze_image(
                                    api_key=api_key,
                                    mime_type=upload_file.type,
                                    image_bytes=current_bytes,
                                )
                            st.session_state["analysis_result"] = analysis
                            st.session_state["analysis_fingerprint"] = current_fingerprint
                        except (
                            GoogleAPICallError,
                            genai.types.BlockedPromptException,
                            genai.types.StopCandidateException,
                            genai.types.IncompleteIterationError,
                            genai.types.BrokenResponseError,
                            ValueError,
                        ) as error:
                            st.error(f"Analysis failed: {error}")

            saved_result = st.session_state.get("analysis_result")
            saved_fingerprint = st.session_state.get("analysis_fingerprint")

            if saved_result and current_fingerprint and saved_fingerprint == current_fingerprint:
                render_report_content(saved_result, filename_stem)
            else:
                st.markdown(
                    """
                    <div class="mv-empty-state">
                        <div class="mv-empty-icon">&#128203;</div>
                        <div class="mv-empty-title">Ready for visual observation</div>
                        <div class="mv-empty-text">
                            Upload an image on the left and click
                            <strong>Generate image analysis</strong> to inspect image quality,
                            visible features, limitations, and clinical review notes.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


if __name__ == "__main__":
    main()
