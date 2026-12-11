"""
✦ Gemini Psychometric Evaluator
SSB & Defence Candidate Handwritten Test Booklet Assessment & Interactive Assessor Chat
Built with LangGraph, Google Gemini Multimodal Vision, and Streamlit.
"""

import os
import io
import time
import streamlit as st
from dotenv import load_dotenv

# Core modules
from graph import tat_graph, stream_senior_assessor_debrief
from transcriber import transcribe_handwritten_document, describe_tat_stimulus_image, format_dossier_text
from chat_engine import stream_chat_response
from sample_data import SAMPLE_CANDIDATE_BALAJI, SAMPLE_CANDIDATE_PAVITHRA

load_dotenv(override=True)

# Page configuration - Minimalist Gemini Web Look
st.set_page_config(
    page_title="Gemini ✦ SSB Psychometric Assessor",
    page_icon="🎖️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Gemini-Inspired Dark Theme CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@500;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [data-testid="stAppViewContainer"] {
        background-color: #131314 !important;
        color: #E3E3E3 !important;
        font-family: 'Inter', -apple-system, sans-serif;
    }
    
    [data-testid="stSidebar"] {
        background-color: #1E1F20 !important;
        border-right: 1px solid #2B2C2F !important;
    }

    #MainMenu, header, footer, [data-testid="stHeader"] {
        display: none !important;
    }

    /* Gemini Hero Header */
    .gemini-header {
        text-align: center;
        padding: 24px 0 10px 0;
        margin-bottom: 20px;
    }
    .gemini-gradient-text {
        background: linear-gradient(90deg, #4E8CFF 0%, #B794F6 50%, #FF8FAB 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 32px;
        font-weight: 700;
        letter-spacing: -0.5px;
        margin: 0;
    }
    .gemini-subtext {
        color: #9AA0A6;
        font-size: 14px;
        margin-top: 6px;
    }

    /* Clean Card Layouts */
    .gemini-card {
        background-color: #1E1F20;
        border: 1px solid #2B2C2F;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
    }

    .badge-tag {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .badge-rec { background: rgba(52, 211, 153, 0.15); color: #34D399; border: 1px solid #059669; }
    .badge-not-rec { background: rgba(248, 113, 113, 0.15); color: #F87171; border: 1px solid #DC2626; }
    .badge-borderline { background: rgba(251, 191, 36, 0.15); color: #FBBF24; border: 1px solid #D97706; }

    /* Factor Metric Box */
    .metric-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 10px;
        margin: 16px 0;
    }
    .metric-card {
        background-color: #18191A;
        border: 1px solid #2B2C2F;
        border-radius: 8px;
        padding: 12px;
        text-align: center;
    }
    .metric-val {
        font-size: 20px;
        font-weight: 700;
        color: #4E8CFF;
    }
    .metric-lbl {
        font-size: 11px;
        color: #9AA0A6;
        margin-top: 2px;
    }

    /* Gemini Suggestion Chips */
    .chip-container {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        justify-content: center;
        margin: 20px 0;
    }
    .gemini-chip {
        background-color: #1E1F20;
        border: 1px solid #333538;
        border-radius: 24px;
        padding: 8px 16px;
        font-size: 13px;
        color: #E3E3E3;
        cursor: pointer;
        transition: all 0.2s ease;
    }
    .gemini-chip:hover {
        background-color: #282A2D;
        border-color: #4E8CFF;
    }

    /* Chat bubble tweaks */
    [data-testid="stChatMessage"] {
        background-color: transparent !important;
        border: none !important;
        padding: 14px 0 !important;
    }
    [data-testid="stChatMessageContent"] {
        color: #E3E3E3 !important;
        font-size: 15px !important;
        line-height: 1.65 !important;
    }
    
    /* Attachment pill */
    .file-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(78, 140, 255, 0.12);
        border: 1px solid rgba(78, 140, 255, 0.3);
        padding: 4px 12px;
        border-radius: 16px;
        font-size: 13px;
        color: #93C5FD;
        margin-bottom: 8px;
    }
</style>
""", unsafe_allow_html=True)


# Initialize Session State
if "messages" not in st.session_state:
    st.session_state["messages"] = []
if "current_dossier" not in st.session_state:
    st.session_state["current_dossier"] = {
        "name": "Candidate",
        "batch": "Direct Entry",
        "academy": "SSB Selection Board",
        "entry": "Short Service / Regular",
        "text": ""
    }
if "pipeline_result" not in st.session_state:
    st.session_state["pipeline_result"] = None
if "pending_prompt" not in st.session_state:
    st.session_state["pending_prompt"] = None


# -----------------------------------------------------------------------------
# SIDEBAR: Assessor Controls & Presets
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🎖️ Chief Assessor Portal")
    st.caption("Col. (Dr.) Vikramaditya Rathore (SSB / CCDA)")
    
    api_key_input = st.text_input(
        "Google Gemini API Key (Optional Override)",
        value="",
        type="password",
        placeholder="Loaded from .env (paste here to override)" if os.getenv("GOOGLE_API_KEY") else "Paste your Gemini API key",
        help="Uses GOOGLE_API_KEY from .env by default. Enter a key here only to temporarily override .env."
    )
    if os.getenv("GOOGLE_API_KEY") and not api_key_input.strip():
        st.caption("✅ Loaded `GOOGLE_API_KEY` from `.env`")
    
    st.markdown("---")
    st.markdown("#### 👤 Current Candidate Record")
    cur = st.session_state["current_dossier"]
    st.write(f"**Name:** {cur.get('name', 'N/A')}")
    st.write(f"**Cadre:** {cur.get('batch', 'N/A')}")
    if st.session_state.get("pipeline_result"):
        olq = st.session_state["pipeline_result"].get("olq_data", {})
        verdict = olq.get("recommendation_verdict", "PENDING")
        badge_cls = "badge-rec" if verdict == "RECOMMENDED" else ("badge-not-rec" if verdict == "NOT RECOMMENDED" else "badge-borderline")
        st.markdown(f"**Verdict:** <span class='badge-tag {badge_cls}'>{verdict}</span>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### ⚡ Quick Actions")
    col_clr, col_dl = st.columns(2)
    with col_clr:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state["messages"] = []
            st.session_state["pipeline_result"] = None
            st.session_state["current_dossier"] = {"name": "Candidate", "batch": "Direct Entry", "academy": "SSB", "entry": "Direct", "text": ""}
            st.rerun()
            
    with col_dl:
        if st.session_state.get("pipeline_result"):
            rep = st.session_state["pipeline_result"].get("final_report", "")
            st.download_button(
                "📥 Save Debrief",
                data=rep,
                file_name="SSB_Psychological_Debrief.md",
                mime="text/markdown",
                use_container_width=True
            )


# -----------------------------------------------------------------------------
# MAIN HEADER
# -----------------------------------------------------------------------------
st.markdown("""
<div class="gemini-header">
    <div style="font-size: 14px; font-weight: 600; color: #4E8CFF; letter-spacing: 1px; text-transform: uppercase;">
        Defence Services Selection Board • Psychological Division
    </div>
    <h1 class="gemini-gradient-text">Gemini ✦ Psychometric Assessor</h1>
    <div class="gemini-subtext">
        Upload any handwritten candidate test booklet (PDF / Image) using the <b>+</b> icon below, or ask Col. Rathore anything.
    </div>
</div>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# RENDER CHAT HISTORY
# -----------------------------------------------------------------------------
for msg in st.session_state["messages"]:
    avatar = "👤" if msg["role"] == "user" else "🎖️"
    with st.chat_message(msg["role"], avatar=avatar):
        if msg.get("attachment"):
            st.markdown(f"<div class='file-pill'>📎 {msg['attachment']}</div>", unsafe_allow_html=True)
        if msg.get("stimulus_image_bytes"):
            st.image(msg["stimulus_image_bytes"], caption=f"TAT Stimulus: {msg.get('stimulus_image_name', 'Picture')}", width=260)
            
        st.markdown(msg["content"])
        
        # If this assistant message includes evaluation cards, render them
        if msg.get("eval_data"):
            olq = msg["eval_data"].get("olq", {})
            verdict = olq.get("recommendation_verdict", "BORDERLINE")
            v_cls = "badge-rec" if verdict == "RECOMMENDED" else ("badge-not-rec" if verdict == "NOT RECOMMENDED" else "badge-borderline")
            
            st.markdown(f"""
            <div class="gemini-card" style="margin-top: 14px;">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <div>
                        <span class="badge-tag {v_cls}">{verdict}</span>
                        <div style="font-size: 13px; color: #9AA0A6; margin-top: 4px;">{olq.get('verdict_rationale', '')}</div>
                    </div>
                </div>
                <div class="metric-grid">
                    <div class="metric-card">
                        <div class="metric-val">{olq.get('factor_1_planning_score', 5)}/10</div>
                        <div class="metric-lbl">Factor I (Planning)</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-val" style="color: #34D399;">{olq.get('factor_2_social_score', 5)}/10</div>
                        <div class="metric-lbl">Factor II (Social)</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-val" style="color: #FBBF24;">{olq.get('factor_3_effectiveness_score', 5)}/10</div>
                        <div class="metric-lbl">Factor III (Effective)</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-val" style="color: #F87171;">{olq.get('factor_4_dynamic_score', 5)}/10</div>
                        <div class="metric-lbl">Factor IV (Dynamic)</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# EMPTY STATE: GEMINI-STYLE SUGGESTION CHIPS
# -----------------------------------------------------------------------------
if not st.session_state["messages"]:
    st.markdown("""
    <div style="background-color: #1E1F20; border: 1px solid #2B2C2F; border-radius: 12px; padding: 22px 24px; margin: 20px 0;">
        <div style="font-size: 17px; font-weight: 600; color: #FFFFFF; margin-bottom: 8px;">
            At ease, candidate. I am Col. (Dr.) Vikramaditya Rathore.
        </div>
        <div style="font-size: 14.5px; color: #9AA0A6; line-height: 1.65;">
            I serve as Chief Assessor and Senior Military Psychologist at the Armed Forces Selection Board. 
            I evaluate projective handwriting across <b>Mansa</b> (subconscious thoughts in TAT & WAT), 
            <b>Vacha</b> (conscious expression in SDT), and <b>Karmana</b> (action in SRT).
            <br><br>
            Click the <b>+</b> icon in the chat bar below to attach your handwritten test booklet (PDF / Images), or ask me any question directly.
        </div>
    </div>
    """, unsafe_allow_html=True)


def _guess_image_mime(filename: str) -> str:
    fname = (filename or "").lower()
    if fname.endswith(".png"):
        return "image/png"
    if fname.endswith(".webp"):
        return "image/webp"
    return "image/jpeg"


def extract_story_from_file(up_file, api_key: str) -> str:
    """Extracts candidate story/booklet text from TXT, DOCX, PDF, or handwritten image files."""
    file_bytes = up_file.getvalue()
    fname = up_file.name.lower()

    if fname.endswith(".txt"):
        return file_bytes.decode("utf-8", errors="replace").strip()

    if fname.endswith(".docx"):
        try:
            import docx
            doc = docx.Document(io.BytesIO(file_bytes))
            return "\n\n".join([p.text for p in doc.paragraphs if p.text.strip()]).strip()
        except Exception:
            pass

    extracted_text = ""
    if fname.endswith(".pdf"):
        try:
            import pypdf
            reader = pypdf.PdfReader(io.BytesIO(file_bytes))
            extracted_text = "\n\n".join([p.extract_text() for p in reader.pages if p.extract_text()]).strip()
        except Exception:
            pass

    if len(extracted_text) < 150:
        mime = "application/pdf" if fname.endswith(".pdf") else _guess_image_mime(fname)
        t_res = transcribe_handwritten_document(
            file_bytes=file_bytes,
            mime_type=mime,
            api_key=api_key,
        )
        if t_res["success"]:
            st.write(f"✅ Handwriting transcribed via {t_res['model_used']}.")
            return t_res["transcription"]
        st.write(f"⚠️ Handwriting OCR notice: {t_res.get('error')}")
        return extracted_text

    st.write("✅ Text layer extracted from document.")
    return extracted_text


# -----------------------------------------------------------------------------
# TAT STIMULUS IMAGE + STUDENT STORY COMPOSER
# -----------------------------------------------------------------------------
with st.expander("🖼️ Upload TAT Stimulus Image + Student Story", expanded=not bool(st.session_state["messages"])):
    col_img, col_story = st.columns([1, 1.4])
    with col_img:
        stimulus_file = st.file_uploader(
            "1. TAT Stimulus Image (Picture shown to student)",
            type=["png", "jpg", "jpeg", "webp"],
            key="stimulus_image_uploader",
            help="Upload the TAT picture/card shown to the student before writing the story.",
        )
        if stimulus_file is not None:
            st.image(stimulus_file, caption=f"Stimulus: {stimulus_file.name}", use_container_width=True)

    with col_story:
        composer_candidate_name = st.text_input(
            "Candidate Name",
            value=st.session_state["current_dossier"].get("name", "Candidate"),
            key="composer_candidate_name",
        )
        composer_story_text = st.text_area(
            "2. Student's Story (Type/paste here or upload below)",
            height=140,
            placeholder="Paste or type the student's TAT story written for this image...",
            key="composer_story_text",
        )
        composer_story_file = st.file_uploader(
            "Or upload student's story / booklet (PDF, Image, DOCX, TXT)",
            type=["pdf", "png", "jpg", "jpeg", "docx", "txt"],
            key="composer_story_file",
        )

    evaluate_pair_clicked = st.button(
        "🚀 Evaluate Image + Story",
        type="primary",
        use_container_width=True,
    )


# -----------------------------------------------------------------------------
# CHAT INPUT BAR WITH '+' ICON FILE UPLOADER (GEMINI STYLE)
# -----------------------------------------------------------------------------
chat_input_val = st.chat_input(
    placeholder="Ask Col. Rathore anything or click '+' to attach any test booklet...",
    accept_file=True,
    file_type=["pdf", "png", "jpg", "jpeg", "docx", "txt"]
)


# Handle Preset Click, Image+Story Composer, or Chat Input
prompt_text = ""
uploaded_files = []
stimulus_upload_info = None
composer_story_payload = ""

if evaluate_pair_clicked:
    has_story_input = bool(composer_story_text.strip()) or (composer_story_file is not None)
    if not has_story_input:
        st.warning("Please enter the student's story text or upload a story file.")
    else:
        if composer_candidate_name.strip():
            st.session_state["current_dossier"]["name"] = composer_candidate_name.strip()
        if stimulus_file is not None:
            stimulus_upload_info = {
                "name": stimulus_file.name,
                "bytes": stimulus_file.getvalue(),
                "mime": _guess_image_mime(stimulus_file.name),
            }
        if composer_story_file is not None:
            uploaded_files = [composer_story_file]
        composer_story_payload = composer_story_text.strip()
        prompt_text = composer_story_payload or f"Please evaluate the student's story for stimulus image '{stimulus_file.name if stimulus_file else 'N/A'}'."

elif st.session_state.get("pending_prompt"):
    p_data = st.session_state.pop("pending_prompt")
    prompt_text = p_data["text"]
    preset = p_data.get("preset")
    if preset == "balaji":
        st.session_state["current_dossier"] = {
            "name": SAMPLE_CANDIDATE_BALAJI["name"],
            "batch": SAMPLE_CANDIDATE_BALAJI["batch"],
            "academy": SAMPLE_CANDIDATE_BALAJI["academy"],
            "entry": SAMPLE_CANDIDATE_BALAJI["entry"],
            "text": format_dossier_text(SAMPLE_CANDIDATE_BALAJI)
        }
    elif preset == "pavithra":
        st.session_state["current_dossier"] = {
            "name": SAMPLE_CANDIDATE_PAVITHRA["name"],
            "batch": SAMPLE_CANDIDATE_PAVITHRA["batch"],
            "academy": SAMPLE_CANDIDATE_PAVITHRA["academy"],
            "entry": SAMPLE_CANDIDATE_PAVITHRA["entry"],
            "text": format_dossier_text(SAMPLE_CANDIDATE_PAVITHRA)
        }
    elif preset == "arjun":
        st.session_state["current_dossier"] = {
            "name": "Lt. Arjun",
            "batch": "FP-4 Cadre",
            "academy": "Indian Military Academy",
            "entry": "IMA Regular",
            "text": (
                "CANDIDATE: Lt. Arjun\n"
                "BATCH: Forward Post 4 | ACADEMY: IMA Dehradun\n"
                "[TEST - I: THEMATIC APPERCEPTION TEST]\n"
                "Lieutenant Arjun sat in the briefing tent at Forward Post 4, studying aerial photos of the landslide "
                "that had severed the lifeline road. With three days of supplies left for the isolated post, waiting for heavy machinery "
                "was impossible. Arjun gathered his squad and proposed a manual rock clearance on the lower shelf by daybreak, paired with "
                "an emergency ropeway across the gorge to transport blood plasma and communications gear. When an unexpected rockfall loosened "
                "the main anchor cable, Arjun personally held the guide wire and gave steady instructions until it was secured. By noon, the "
                "emergency supplies were safely delivered, and the secondary evacuation route was cleared."
            )
        }

elif chat_input_val:
    if isinstance(chat_input_val, str):
        prompt_text = chat_input_val
    else:
        prompt_text = getattr(chat_input_val, "text", "") or ""
        uploaded_files = getattr(chat_input_val, "files", []) or []


# -----------------------------------------------------------------------------
# PROCESS INPUT (EVALUATION OR INTERACTIVE Q&A)
# -----------------------------------------------------------------------------
if prompt_text or uploaded_files or stimulus_upload_info:
    load_dotenv(override=True)
    effective_api_key = (api_key_input or os.getenv("GOOGLE_API_KEY", "")).strip().strip('"').strip("'")
    
    if not effective_api_key:
        st.error("Google API Key missing. Please set GOOGLE_API_KEY in sidebar or `.env`.")
        st.stop()
        
    has_file = len(uploaded_files) > 0
    attached_filename = uploaded_files[0].name if has_file else None
    
    # 1. Append User Message
    user_display = prompt_text or f"Please evaluate this candidate test booklet: {attached_filename}"
    st.session_state["messages"].append({
        "role": "user",
        "content": user_display,
        "attachment": attached_filename,
        "stimulus_image_bytes": stimulus_upload_info["bytes"] if stimulus_upload_info else None,
        "stimulus_image_name": stimulus_upload_info["name"] if stimulus_upload_info else None,
    })
    
    with st.chat_message("user", avatar="👤"):
        if attached_filename:
            st.markdown(f"<div class='file-pill'>📎 {attached_filename}</div>", unsafe_allow_html=True)
        if stimulus_upload_info:
            st.image(stimulus_upload_info["bytes"], caption=f"TAT Stimulus: {stimulus_upload_info['name']}", width=260)
        st.markdown(user_display)

    # 2A. Analyze TAT Stimulus Image if uploaded
    if stimulus_upload_info:
        with st.status(f"🖼️ Analyzing TAT Stimulus Image '{stimulus_upload_info['name']}'...", expanded=True) as stim_box:
            s_res = describe_tat_stimulus_image(
                image_bytes=stimulus_upload_info["bytes"],
                mime_type=stimulus_upload_info["mime"],
                api_key=effective_api_key,
            )
            if s_res["success"]:
                st.session_state["current_dossier"]["stimulus_description"] = s_res["description"]
                st.write(f"✅ Stimulus picture analyzed via {s_res['model_used']}.")
                stim_box.update(label="✅ Stimulus Picture Analyzed!", state="complete", expanded=False)
            else:
                st.session_state["current_dossier"]["stimulus_description"] = ""
                st.write(f"⚠️ Stimulus analysis notice: {s_res.get('error')}")
                stim_box.update(label="⚠️ Stimulus Analysis Notice", state="error", expanded=False)
    elif evaluate_pair_clicked:
        # Clear stale stimulus description if evaluating a story without a stimulus image
        st.session_state["current_dossier"]["stimulus_description"] = ""

    # 2B. Process Story File or Typed Story
    if has_file:
        up_file = uploaded_files[0]
        with st.status(f"🔍 Reading '{up_file.name}'...", expanded=True) as status_box:
            extracted_text = extract_story_from_file(up_file, effective_api_key)
            status_box.update(label="✅ Document Transcribed Successfully!", state="complete", expanded=False)

        if composer_story_payload:
            extracted_text = f"{composer_story_payload}\n\n{extracted_text}".strip()
        st.session_state["current_dossier"]["text"] = extracted_text
        if not evaluate_pair_clicked:
            st.session_state["current_dossier"]["name"] = up_file.name.rsplit(".", 1)[0].replace("_", " ").title()
    elif composer_story_payload:
        st.session_state["current_dossier"]["text"] = composer_story_payload

    # 3. Determine Mode: NEW EVALUATION vs FOLLOW-UP Q&A
    is_evaluation_request = evaluate_pair_clicked or has_file or ("preset" in locals() and preset is not None) or (
        "evaluate" in prompt_text.lower() or "assessment" in prompt_text.lower() or "dossier" in prompt_text.lower()
    ) and bool(st.session_state["current_dossier"]["text"])

    with st.chat_message("assistant", avatar="🎖️"):
        if is_evaluation_request:
            # RUN MULTI-NODE EVALUATION PIPELINE
            with st.status("🧠 Running Multi-Node LangGraph Evaluation (Mansa, OLQ Factors)...", expanded=True) as graph_status:
                st.write("⚡ Node 1: Sentiment & Defense Mechanism Analysis")
                st.write("⚡ Node 2: Murray's Psychogenic Needs (nAch, nAff, nPow)")
                st.write("⚡ Node 3: Cognitive Problem-Solving & Locus of Control")
                st.write("⚡ Node 4: 15 Officer-Like Qualities (OLQ) Matrix")
                
                cur_d = st.session_state["current_dossier"]
                stim_desc = cur_d.get("stimulus_description", "")
                initial_state = {
                    "candidate_info": {
                        "name": cur_d.get("name", "Candidate"),
                        "batch": cur_d.get("batch", "General"),
                        "academy": cur_d.get("academy", "CCDA / SSB"),
                        "entry": cur_d.get("entry", "Direct Entry")
                    },
                    "card_context": "TAT Picture Stimulus Assessment" if stim_desc else "Complete Psychological Battery",
                    "stimulus_image_description": stim_desc,
                    "story": cur_d.get("text", "")[:7000]
                }
                
                run_config = {
                    "configurable": {
                        "api_key": effective_api_key,
                        "model_name": "gemini-flash-lite-latest"
                    }
                }
                
                try:
                    pipeline_res = tat_graph.invoke(initial_state, config=run_config)
                    node_errors = pipeline_res.get("errors") or []
                    if node_errors:
                        graph_status.update(label="⚠️ Evaluation Failed (API / Auth Error)", state="error", expanded=True)
                        st.error("Evaluation failed in one or more analysis nodes:\n\n- " + "\n- ".join(node_errors))
                        st.stop()
                    st.session_state["pipeline_result"] = pipeline_res
                    graph_status.update(label="✅ Psychological Evaluation Complete!", state="complete", expanded=False)
                except Exception as e:
                    graph_status.update(label="⚠️ Error in Evaluation Nodes", state="error", expanded=True)
                    st.error(f"Execution Error: {str(e)}")
                    st.stop()
                    
            # STREAM THE CHIEF ASSESSOR'S REPORT LINE-BY-LINE (CHATGPT / GEMINI STYLE!)
            st.markdown("### 🎖️ Chief Assessor's Debrief")
            
            # Use generator to stream output
            def stream_gen():
                for chunk in stream_senior_assessor_debrief(pipeline_res, config=run_config):
                    yield chunk

            try:
                streamed_report = st.write_stream(stream_gen)
            except Exception as e:
                err_msg = str(e)
                upper_err = err_msg.upper()
                if any(tok in upper_err for tok in ["503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED"]):
                    st.error(
                        f"Failed to stream Chief Assessor's debrief: {err_msg}\n\n"
                        "Gemini servers are temporarily experiencing high demand or rate limits across fallback models. Please try again in a few seconds."
                    )
                elif any(tok in upper_err for tok in ["401", "UNAUTHENTICATED", "403", "PERMISSION_DENIED", "API KEY"]):
                    st.error(
                        f"Failed to stream Chief Assessor's debrief: {err_msg}\n\n"
                        "Please verify your `GOOGLE_API_KEY` in `.env` (or sidebar override) and ensure the Generative Language API is enabled for that key."
                    )
                else:
                    st.error(f"Failed to stream Chief Assessor's debrief: {err_msg}")
                st.stop()
            
            olq = pipeline_res.get("olq_data", {})
            verdict = olq.get("recommendation_verdict", "BORDERLINE")
            v_cls = "badge-rec" if verdict == "RECOMMENDED" else ("badge-not-rec" if verdict == "NOT RECOMMENDED" else "badge-borderline")
            
            # Display interactive metric cards
            st.markdown(f"""
            <div class="gemini-card" style="margin-top: 14px;">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <div>
                        <span class="badge-tag {v_cls}">{verdict}</span>
                        <div style="font-size: 13px; color: #9AA0A6; margin-top: 4px;">{olq.get('verdict_rationale', '')}</div>
                    </div>
                </div>
                <div class="metric-grid">
                    <div class="metric-card">
                        <div class="metric-val">{olq.get('factor_1_planning_score', 5)}/10</div>
                        <div class="metric-lbl">Factor I (Planning)</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-val" style="color: #34D399;">{olq.get('factor_2_social_score', 5)}/10</div>
                        <div class="metric-lbl">Factor II (Social)</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-val" style="color: #FBBF24;">{olq.get('factor_3_effectiveness_score', 5)}/10</div>
                        <div class="metric-lbl">Factor III (Effective)</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-val" style="color: #F87171;">{olq.get('factor_4_dynamic_score', 5)}/10</div>
                        <div class="metric-lbl">Factor IV (Dynamic)</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            with st.expander("📄 View Transcribed Test Booklet (Exact Candidate Handwriting)", expanded=False):
                st.text_area("Handwritten Test Responses:", value=cur_d.get("text", ""), height=200, disabled=True)
                
            # Save Assistant Message
            st.session_state["messages"].append({
                "role": "assistant",
                "content": streamed_report,
                "eval_data": {"olq": olq}
            })
            
        else:
            # INTERACTIVE CANDIDATE FOLLOW-UP Q&A ("candidate question kattalum answer pannum")
            # Streams response token-by-token using chat_engine
            cur_d = st.session_state["current_dossier"]
            pipeline_res = st.session_state.get("pipeline_result")
            
            chat_stream = stream_chat_response(
                messages=st.session_state["messages"],
                candidate_info=cur_d,
                dossier_text=cur_d.get("text", ""),
                pipeline_result=pipeline_res,
                api_key=effective_api_key
            )
            
            streamed_ans = st.write_stream(chat_stream)
            
            # Save Assistant Response
            st.session_state["messages"].append({
                "role": "assistant",
                "content": streamed_ans
            })
