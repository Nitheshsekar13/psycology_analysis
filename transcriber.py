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
    key = api_key or os.getenv("GOOGLE_API_KEY")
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
    client = get_genai_client(api_key)
    
    # Standardize mime_type
    if mime_type.lower() in ["pdf", "application/pdf"]:
        mime_type = "application/pdf"
    elif mime_type.lower() in ["png", "image/png"]:
        mime_type = "image/png"
    elif mime_type.lower() in ["jpg", "jpeg", "image/jpeg"]:
        mime_type = "image/jpeg"

    part = types.Part.from_bytes(data=file_bytes, mime_type=mime_type)
    
    models_to_try = [preferred_model, "gemini-3.5-flash-lite", "gemini-flash-latest"]
    last_error = None
    
    for model_name in models_to_try:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=[
                    part,
                    types.Part.from_text(text="Transcribe this handwritten defence academy psychological test booklet thoroughly following the instructions.")
                ],
                config=types.GenerateContentConfig(
                    system_instruction=TRANSCRIBE_SYSTEM_PROMPT,
                    temperature=0.1,
                    max_output_tokens=8000
                )
            )
            raw_text = response.text or ""
            return {
                "success": True,
                "model_used": model_name,
                "transcription": raw_text
            }
        except Exception as e:
            last_error = e
            continue
            
    return {
        "success": False,
        "error": f"Failed to transcribe document with available models: {str(last_error)}",
        "transcription": ""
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
