"""
Multimodal Handwritten Document Transcriber for SSB / Defence Psychological Test Booklets.
Uses Google Gemini's Multimodal Vision engine to transcribe handwritten candidate PDFs and images.
"""

import os
import io
from typing import Dict, Any, Optional
from google import genai
from google.genai import types


def get_genai_client(api_key: Optional[str] = None) -> genai.Client:
    key = (api_key or os.getenv("GOOGLE_API_KEY") or "").strip().strip('"').strip("'")
    if not key:
        raise ValueError("Google API Key not found. Please provide or set GOOGLE_API_KEY in .env.")
    return genai.Client(api_key=key)


TRANSCRIBE_SYSTEM_PROMPT = """You are an expert Handwriting Recognition and Defence Services Selection Board (SSB) Document Specialist.
You have been provided with a scanned handwritten psychological test booklet from a candidate at a Defence Academy (such as CCDA - Colonel and Commander Defence Academy or SSB Selection Centre).

Your task:
Accurately transcribe all handwritten content written by the candidate across all pages.
The booklet typically contains:
1. Candidate Metadata: Name, Batch & Candidate No, Date, Academy Header.
2. PIQ (Personal Information Questionnaire): If present, personal details, education, family, NCC, sports, hobbies.
3. TEST-I: TAT (Thematic Apperception Test): Stories 1 through 12. Transcribe each story with its number.
4. TEST-II: WAT (Word Association Test): 60 stimulus words with the candidate's handwritten response sentence.
5. TEST-III: SRT (Situation Reaction Test): 60 situations answered by the candidate.
6. TEST-IV: SDT (Self Description Test): Parents' opinion, Teachers' opinion, Friends' opinion, Self image/strengths/weaknesses, and What I want to become/rectify.

Transcribe faithfully:
- Preserve the candidate's exact words, phrasing, and grammatical quirks (do NOT autocorrect mistakes, as language and errors are critical clinical markers for the psychologist).
- If words or lines were left blank or incomplete by the candidate, mark them as "[Blank / No attempt]" or "[Incomplete]".
- Clearly label each section with markdown headers:
  # CANDIDATE DOSSIER
  # TEST - I: THEMATIC APPERCEPTION TEST (TAT)
  # TEST - II: WORD ASSOCIATION TEST (WAT)
  # TEST - III: SITUATION REACTION TEST (SRT)
  # TEST - IV: SELF DESCRIPTION TEST (SDT)
"""


STIMULUS_IMAGE_PROMPT = """You are a Senior Military Psychologist at a Defence Services Selection Board (SSB) analyzing a Thematic Apperception Test (TAT) stimulus picture.
Describe this stimulus image objectively and concisely for psychometric evaluation of a candidate's story:
1. Characters visible (approximate age, gender, posture, facial expression/mood, clothing/roles).
2. Setting & Environment (location, lighting, background objects, props).
3. Apparent situation, tension, or ambiguity (what problem, challenge, or emotional cue the picture presents).
Keep the description factual and neutral (do not invent a story—only describe what is visually present)."""


def _normalize_mime_type(mime_type: str) -> str:
    m = (mime_type or "").lower().strip()
    if m in ["pdf", "application/pdf"]:
        return "application/pdf"
    if m in ["png", "image/png"]:
        return "image/png"
    if m in ["jpg", "jpeg", "image/jpeg"]:
        return "image/jpeg"
    if m in ["webp", "image/webp"]:
        return "image/webp"
    return mime_type or "image/jpeg"


def _run_multimodal_with_fallback(
    part: types.Part,
    instruction_text: str,
    system_prompt: str,
    api_key: Optional[str] = None,
    preferred_model: str = "gemini-flash-lite-latest",
    max_output_tokens: int = 8000,
) -> Dict[str, Any]:
    """Runs Gemini multimodal generation with fallback across available models."""
    client = get_genai_client(api_key)
    models_to_try = list(dict.fromkeys([preferred_model, "gemini-2.5-flash-lite", "gemini-3.5-flash-lite", "gemini-flash-latest"]))
    last_error = None

    for model_name in models_to_try:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=[part, types.Part.from_text(text=instruction_text)],
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.1,
                    max_output_tokens=max_output_tokens,
                ),
            )
            return {
                "success": True,
                "model_used": model_name,
                "text": response.text or "",
            }
        except Exception as e:
            last_error = e
            continue

    return {
        "success": False,
        "error": f"Failed with available models: {str(last_error)}",
        "text": "",
    }


def describe_tat_stimulus_image(
    image_bytes: bytes,
    mime_type: str = "image/jpeg",
    api_key: Optional[str] = None,
    preferred_model: str = "gemini-flash-lite-latest",
) -> Dict[str, Any]:
    """Generates an objective clinical description of a TAT stimulus picture."""
    part = types.Part.from_bytes(data=image_bytes, mime_type=_normalize_mime_type(mime_type))
    res = _run_multimodal_with_fallback(
        part=part,
        instruction_text="Describe this TAT stimulus picture objectively for psychometric story comparison.",
        system_prompt=STIMULUS_IMAGE_PROMPT,
        api_key=api_key,
        preferred_model=preferred_model,
        max_output_tokens=1000,
    )
    return {
        "success": res["success"],
        "model_used": res.get("model_used"),
        "description": res["text"],
        "error": res.get("error"),
    }


def transcribe_handwritten_document(
    file_bytes: bytes,
    mime_type: str = "application/pdf",
    api_key: Optional[str] = None,
    preferred_model: str = "gemini-flash-lite-latest"
) -> Dict[str, Any]:
    """
    Directly feeds the handwritten PDF or image bytes to Gemini Multimodal to transcribe.
    Falls back gracefully if the primary model is busy.
    """
    part = types.Part.from_bytes(data=file_bytes, mime_type=_normalize_mime_type(mime_type))
    res = _run_multimodal_with_fallback(
        part=part,
        instruction_text="Transcribe this handwritten defence academy psychological test booklet thoroughly following the instructions.",
        system_prompt=TRANSCRIBE_SYSTEM_PROMPT,
        api_key=api_key,
        preferred_model=preferred_model,
        max_output_tokens=8000,
    )
    return {
        "success": res["success"],
        "model_used": res.get("model_used"),
        "transcription": res["text"],
        "error": res.get("error"),
    }


def format_dossier_text(candidate_data: Dict[str, Any]) -> str:
    """
    Formats candidate dictionary into a unified readable test narrative document
    for psychological analysis.
    """
    lines = []
    lines.append(f"CANDIDATE: {candidate_data.get('name', 'Candidate')}")
    lines.append(f"BATCH / CADRE: {candidate_data.get('batch', 'General')}")
    if candidate_data.get("academy"):
        lines.append(f"ACADEMY: {candidate_data.get('academy')}")
    if candidate_data.get("entry"):
        lines.append(f"ENTRY: {candidate_data.get('entry')}")
    lines.append("=" * 60)
    
    if candidate_data.get("piq"):
        lines.append("\n[PERSONAL INFORMATION QUESTIONNAIRE (PIQ)]")
        lines.append(str(candidate_data["piq"]))
        lines.append("-" * 60)
        
    if candidate_data.get("tat_stories"):
        lines.append("\n[TEST - I: THEMATIC APPERCEPTION TEST (TAT)]")
        for s in candidate_data["tat_stories"]:
            st_id = s.get("id", "")
            title = s.get("title") or f"Story {st_id}"
            lines.append(f"\n--- {title} ---")
            lines.append(s.get("text", ""))
        lines.append("-" * 60)
        
    if candidate_data.get("wat_responses"):
        lines.append("\n[TEST - II: WORD ASSOCIATION TEST (WAT)]")
        for item in candidate_data["wat_responses"]:
            lines.append(item)
        lines.append("-" * 60)
        
    if candidate_data.get("srt_responses"):
        lines.append("\n[TEST - III: SITUATION REACTION TEST (SRT)]")
        for item in candidate_data["srt_responses"]:
            lines.append(item)
        lines.append("-" * 60)
        
    if candidate_data.get("sdt"):
        lines.append("\n[TEST - IV: SELF DESCRIPTION TEST (SDT)]")
        sdt = candidate_data["sdt"]
        for k, v in sdt.items():
            readable_k = k.replace("_", " ").title()
            lines.append(f"\n{readable_k}:")
            lines.append(v)
        lines.append("=" * 60)
        
    return "\n".join(lines)
