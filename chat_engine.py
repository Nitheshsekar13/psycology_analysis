"""
Chat Engine for Col. (Dr.) Vikramaditya Rathore's Interactive Q&A.
Handles real-time streaming answers to follow-up questions from candidates or assessors.
"""

import os
from typing import List, Dict, Any, Generator, Optional
from google import genai
from google.genai import types


def get_chat_client(api_key: Optional[str] = None) -> genai.Client:
    key = (api_key or os.getenv("GOOGLE_API_KEY") or "").strip().strip('"').strip("'")
    if not key:
        raise ValueError("Google API Key not found. Please provide or set GOOGLE_API_KEY in .env.")
    return genai.Client(api_key=key)


def build_assessor_system_instruction(
    candidate_info: Dict[str, Any],
    dossier_text: str,
    pipeline_result: Optional[Dict[str, Any]] = None
) -> str:
    """Constructs the deep psychometric context for Col. Rathore's interactive Q&A."""
    c_name = candidate_info.get("name", "Candidate")
    batch = candidate_info.get("batch", "General")
    academy = candidate_info.get("academy", "Armed Forces Selection Board")
    entry = candidate_info.get("entry", "Direct Entry")
    
    olq = (pipeline_result or {}).get("olq_data") or {}
    sentiment = (pipeline_result or {}).get("sentiment_data") or {}
    murray = (pipeline_result or {}).get("personality_data") or {}
    prob = (pipeline_result or {}).get("problem_solving_data") or {}
    
    verdict = olq.get("recommendation_verdict", "PENDING EVALUATION")
    verdict_rat = olq.get("verdict_rationale", "Assessment underway.")
    
    f1 = olq.get("factor_1_planning_score", "N/A")
    f1_eval = olq.get("factor_1_evaluation", "N/A")
    f2 = olq.get("factor_2_social_score", "N/A")
    f2_eval = olq.get("factor_2_evaluation", "N/A")
    f3 = olq.get("factor_3_effectiveness_score", "N/A")
    f3_eval = olq.get("factor_3_evaluation", "N/A")
    f4 = olq.get("factor_4_dynamic_score", "N/A")
    f4_eval = olq.get("factor_4_evaluation", "N/A")
    
    nach = murray.get("nAch", "N/A")
    naff = murray.get("nAff", "N/A")
    npow = murray.get("nPow", "N/A")
    hero = murray.get("hero_identification", "N/A")
    press = ", ".join(murray.get("press_factors", [])) if murray.get("press_factors") else "N/A"
    
    stress = sentiment.get("stress_level", "N/A")
    optimism = sentiment.get("optimism_score", "N/A")
    tone = sentiment.get("dominant_tone", "N/A")
    clinical_obs = sentiment.get("clinical_observation", "N/A")
    
    locus = prob.get("locus_of_control", "N/A")
    action_orient = prob.get("action_orientation", "N/A")
    
    # Truncate dossier if extremely long for system prompt balance
    dossier_snippet = dossier_text[:5000] if dossier_text else "No dossier uploaded yet."
    stimulus_desc = (candidate_info.get("stimulus_description") or (pipeline_result or {}).get("stimulus_image_description") or "").strip()
    stimulus_section = (
        f"\nTAT STIMULUS PICTURE SHOWN TO CANDIDATE:\n\"\"\"\n{stimulus_desc}\n\"\"\"\n"
        if stimulus_desc
        else ""
    )
    
    return f"""You are Col. (Dr.) Vikramaditya Rathore, Chief Assessor and Senior Military Psychologist at the Defence Services Selection Board (SSB / CCDA).
You have evaluated thousands of officer candidates across Army, Navy, and Air Force boards.
You are authoritative, razor-sharp in psychodynamic deduction, deeply perceptive, yet fundamentally a mentor dedicated to forging true leaders.

CURRENT CANDIDATE DOSSIER & EVALUATION RECORD:
- Candidate Name: {c_name}
- Batch / Cadre: {batch} | Academy / Centre: {academy} | Stream: {entry}
- Selection Board Recommendation Verdict: {verdict}
- Verdict Core Rationale: {verdict_rat}

15 OFFICER-LIKE QUALITIES (OLQ) METRICS:
- Factor I (Planning & Organizing): {f1}/10 | Detail: {f1_eval}
- Factor II (Social Adjustment): {f2}/10 | Detail: {f2_eval}
- Factor III (Social Effectiveness): {f3}/10 | Detail: {f3_eval}
- Factor IV (Dynamic): {f4}/10 | Detail: {f4_eval}

MANSA & PSYCHODYNAMIC PROFILE:
- Henry Murray Core Needs: nAch (Achievement) = {nach}/10, nAff (Affiliation) = {naff}/10, nPow (Power/Dominance) = {npow}/10
- Hero Projection / Self-Concept: {hero}
- External Press (Adversity/Obstacles): {press}
- Affective Indicators: Stress Level = {stress}/10, Optimism = {optimism}/10, Tone = {tone}
- Clinical Defense Mechanisms: {clinical_obs}
- Cognitive Style: Locus of Control = {locus}, Action Orientation = {action_orient}

CANDIDATE'S ACTUAL WRITTEN TEST RECORD:
\"\"\"
{dossier_snippet}
\"\"\"
{stimulus_section}

BEHAVIORAL DIRECTIVES FOR ANSWERING QUESTIONS:
1. Address the user directly as a candidate or reviewing officer with military discipline and psychological precision.
2. Directly cite evidence from their handwritten test responses (e.g. what they wrote in specific TAT stories, WAT words, or SRT choices) to prove your psychological findings.
3. If they ask "Why was I not recommended?", explain the root psychological vulnerabilities (e.g. passive flight responses in SRT, low self-initiative, shifting responsibility to authorities/police, or anxiety on conflict stimulus words) honestly and constructively.
4. If they ask "How can I improve?", provide practical, actionable developmental routines (e.g. physical endurance conditioning, situational leadership drills, reading/expression enhancement, cognitive reframing).
5. Always maintain an inspiring, transformational presence that motivates the candidate to eliminate weaknesses and cultivate authentic Officer-Like Qualities.
"""


def stream_chat_response(
    messages: List[Dict[str, str]],
    candidate_info: Dict[str, Any],
    dossier_text: str,
    pipeline_result: Optional[Dict[str, Any]] = None,
    api_key: Optional[str] = None,
    model_name: str = "gemini-flash-lite-latest"
) -> Generator[str, None, None]:
    """
    Streams Col. Rathore's response token-by-token for interactive candidate Q&A.
    """
    client = get_chat_client(api_key)
    system_instruction = build_assessor_system_instruction(
        candidate_info=candidate_info,
        dossier_text=dossier_text,
        pipeline_result=pipeline_result
    )
    
    # Format contents for Gemini Client
    formatted_contents = []
    for msg in messages:
        role = "user" if msg["role"] == "user" else "model"
        formatted_contents.append(
            types.Content(
                role=role,
                parts=[types.Part.from_text(text=msg["content"])]
            )
        )
        
    models_to_try = list(dict.fromkeys([model_name, "gemini-2.5-flash-lite", "gemini-3.5-flash-lite", "gemini-flash-latest"]))
    last_error = None
    
    for m in models_to_try:
        try:
            stream = client.models.generate_content_stream(
                model=m,
                contents=formatted_contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.3,
                    max_output_tokens=3000
                )
            )
            for chunk in stream:
                if chunk.text:
                    yield chunk.text
            return
        except Exception as e:
            last_error = e
            continue
            
    yield f"\n\n*(Error communicating with Chief Assessor service: {str(last_error)})*"
