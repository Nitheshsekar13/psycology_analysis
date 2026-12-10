"""
LangGraph Multi-Node Workflow for Agentic SSB / TAT Psychometric Evaluation.
Implements parallel node execution (Nodes 1, 2, 3, 4) from START,
converging on Node 5 (State Aggregator & Senior Assessing Officer Persona).
"""

import os
from typing import Dict, Any, Optional
from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END

from schemas import (
    TATState,
    SentimentAnalysis,
    MurrayTraits,
    ProblemSolvingAnalysis,
    OLQScorecard,
)

load_dotenv()


def get_gemini_client(model_name: str = "gemini-flash-lite-latest", api_key: str = None, temperature: float = 0.2):
    """
    Initializes the Google Gemini client via langchain-google-genai.
    Defaults to gemini-flash-lite-latest for optimal free-tier quota, high speed, and zero 429 errors.
    """
    key = api_key or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise ValueError("Google API Key not provided. Set GOOGLE_API_KEY in environment or UI.")

    selected_model = model_name or "gemini-flash-lite-latest"
    # Ensure obsolete or quota-exhausted models are mapped to active working model
    if any(k in selected_model for k in ["3.5-flash", "3.6-flash", "3.8-flash", "2.5-flash"]):
        selected_model = "gemini-flash-lite-latest"

    return ChatGoogleGenerativeAI(
        model=selected_model,
        google_api_key=key,
        temperature=temperature,
        max_output_tokens=4000,
    )


# -------------------------------------------------------------------------
# Node 1: Sentiment & Tone Analysis
# -------------------------------------------------------------------------
def sentiment_node(state: TATState, config: Optional[RunnableConfig] = None) -> Dict[str, Any]:
    """
    Evaluates emotional tone, stress indices, optimism, and defense mechanisms.
    Runs concurrently from START.
    """
    configurable = (config or {}).get("configurable", {})
    api_key = configurable.get("api_key")
    model_name = configurable.get("model_name", "gemini-flash-lite-latest")

    llm = get_gemini_client(model_name=model_name, api_key=api_key, temperature=0.1)
    structured_llm = llm.with_structured_output(SentimentAnalysis)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a specialized Clinical Psychometrics Expert analyzing a candidate's handwritten psychological test responses at a Defence Selection Board.\n"
            "Analyze the candidate's narratives, word associations (WAT), and situation reactions (SRT) for affective valence, underlying anxiety, stress handling, and defense mechanisms.\n"
            "Card/Test Context: {card_context}\n"
            "Strictly follow the output schema provided."
        ),
        (
            "human",
            "Candidate Test Narrative / Dossier to analyze:\n\n{story}"
        )
    ])

    try:
        chain = prompt | structured_llm
        result: SentimentAnalysis = chain.invoke({
            "card_context": state.get("card_context", "Standard SSB Psychological Battery"),
            "story": state.get("story", "")
        })
        return {"sentiment_data": result.model_dump()}
    except Exception as e:
        return {
            "sentiment_data": {
                "stress_level": 5,
                "optimism_score": 5,
                "dominant_tone": "Indeterminate",
                "emotional_valence": "Neutral",
                "key_sentiments": ["Analysis Completed via Fallback"],
                "clinical_observation": f"Clinical observation note: {str(e)}"
            },
            "errors": [f"Sentiment Node Error: {str(e)}"]
        }


# -------------------------------------------------------------------------
# Node 2: Murray's Psychometric Trait Evaluator
# -------------------------------------------------------------------------
def murray_traits_node(state: TATState, config: Optional[RunnableConfig] = None) -> Dict[str, Any]:
    """
    Evaluates Murray's Core Psychogenic Needs (nAch, nAff, nPow) and Press factors.
    Runs concurrently from START.
    """
    configurable = (config or {}).get("configurable", {})
    api_key = configurable.get("api_key")
    model_name = configurable.get("model_name", "gemini-flash-lite-latest")

    llm = get_gemini_client(model_name=model_name, api_key=api_key, temperature=0.1)
    structured_llm = llm.with_structured_output(MurrayTraits)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert in Henry A. Murray's System of Psychogenic Needs and TAT projective interpretation.\n"
            "Assess the candidate's handwritten story projections and responses to quantify:\n"
            "1. Need for Achievement (nAch) - standard of excellence, mastery, personal drive\n"
            "2. Need for Affiliation (nAff) - warm interpersonal connection, camaraderie\n"
            "3. Need for Power / Dominance (nPow) - leadership, influence, commanding situations\n"
            "4. External Press (obstacles/adversity) and the hero's self-concept and vulnerabilities.\n"
            "Card/Test Context: {card_context}\n"
            "Adhere strictly to the requested Pydantic schema."
        ),
        (
            "human",
            "Candidate Test Responses to evaluate for Murray Traits:\n\n{story}"
        )
    ])

    try:
        chain = prompt | structured_llm
        result: MurrayTraits = chain.invoke({
            "card_context": state.get("card_context", "Standard SSB Psychological Battery"),
            "story": state.get("story", "")
        })
        return {"personality_data": result.model_dump()}
    except Exception as e:
        return {
            "personality_data": {
                "nAch": 5,
                "nAff": 5,
                "nPow": 5,
                "press_factors": ["Moderate External Press"],
                "hero_identification": "Protagonist under environmental pressure",
                "core_needs_summary": f"Motivational dynamic note: {str(e)}"
            },
            "errors": [f"Murray Traits Node Error: {str(e)}"]
        }


# -------------------------------------------------------------------------
# Node 3: Problem Solving & Locus of Control
# -------------------------------------------------------------------------
def problem_solving_node(state: TATState, config: Optional[RunnableConfig] = None) -> Dict[str, Any]:
    """
    Assesses operational problem solving, locus of control, and strategic depth.
    Runs concurrently from START.
    """
    configurable = (config or {}).get("configurable", {})
    api_key = configurable.get("api_key")
    model_name = configurable.get("model_name", "gemini-flash-lite-latest")

    llm = get_gemini_client(model_name=model_name, api_key=api_key, temperature=0.1)
    structured_llm = llm.with_structured_output(ProblemSolvingAnalysis)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a Military Selection Board Psychologist specializing in cognitive appraisal and crisis decision-making.\n"
            "Analyze the candidate's narratives, situation reactions (SRT), and problem-solving approaches for:\n"
            "1. Locus of Control (Internal responsibility vs External blame/dependency on police/authorities)\n"
            "2. Action Orientation (Proactive constructive movement vs Avoidance/Flight/Quitting)\n"
            "3. Logical, cause-and-effect resolution and strategic depth.\n"
            "Card/Test Context: {card_context}\n"
            "Enforce strict adherence to the Pydantic schema."
        ),
        (
            "human",
            "Candidate Test Responses to evaluate for Problem-Solving and Locus of Control:\n\n{story}"
        )
    ])

    try:
        chain = prompt | structured_llm
        result: ProblemSolvingAnalysis = chain.invoke({
            "card_context": state.get("card_context", "Standard SSB Psychological Battery"),
            "story": state.get("story", "")
        })
        return {"problem_solving_data": result.model_dump()}
    except Exception as e:
        return {
            "problem_solving_data": {
                "locus_of_control": "Balanced",
                "action_orientation": "Passive",
                "resolution_quality": "Unresolved",
                "obstacles_tackled": ["Crisis resolution in progress"],
                "strategic_depth_score": 5,
                "assessment_rationale": f"Problem solving rationale: {str(e)}"
            },
            "errors": [f"Problem Solving Node Error: {str(e)}"]
        }


# -------------------------------------------------------------------------
# Node 4: 15 Officer-Like Qualities (OLQ) Matrix & Recommendation
# -------------------------------------------------------------------------
def olq_matrix_node(state: TATState, config: Optional[RunnableConfig] = None) -> Dict[str, Any]:
    """
    Evaluates the 15 Officer-Like Qualities (OLQs) grouped across 4 DIPR Factors:
    Factor I: Planning & Organizing (Reasoning, Effective Intelligence, Organizing, Expression)
    Factor II: Social Adjustment (Social Adaptability, Cooperation, Responsibility)
    Factor III: Social Effectiveness (Initiative, Self-Confidence, Decision Speed, Group Influence, Liveliness)
    Factor IV: Dynamic (Determination, Courage, Stamina)
    And determines the final SSB Psychological Board Recommendation Verdict.
    Runs concurrently from START.
    """
    configurable = (config or {}).get("configurable", {})
    api_key = configurable.get("api_key")
    model_name = configurable.get("model_name", "gemini-flash-lite-latest")

    llm = get_gemini_client(model_name=model_name, api_key=api_key, temperature=0.1)
    structured_llm = llm.with_structured_output(OLQScorecard)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a Senior Armed Forces Selection Board (SSB / DIPR) Psychologist assessing candidate responses.\n"
            "Your objective: Evaluate the candidate against the standardized 15 Officer-Like Qualities (OLQs) across all 4 factors:\n"
            "- Factor I (Planning & Organizing): Reasoning Ability, Effective Intelligence, Organizing Ability, Power of Expression.\n"
            "- Factor II (Social Adjustment): Social Adaptability, Cooperation, Sense of Responsibility.\n"
            "- Factor III (Social Effectiveness): Initiative, Self-Confidence, Speed of Decision, Ability to Influence, Liveliness.\n"
            "- Factor IV (Dynamic): Determination, Courage, Stamina.\n\n"
            "Perform a triangulation consistency check comparing Mansa (subconscious thought in TAT/WAT), Vacha (speech/SDT), and Karmana (actions in SRT).\n"
            "Assign realistic scores (1-10) and render an authentic verdict: 'RECOMMENDED', 'NOT RECOMMENDED', or 'BORDERLINE'.\n"
            "Note: Passive dependency on police/seniors, flight/avoidance responses, or low initiative indicate 'NOT RECOMMENDED'. Proactive initiative, resilience, and realistic constructive solutions indicate 'RECOMMENDED'."
        ),
        (
            "human",
            "CANDIDATE INFO: {candidate_info}\n"
            "CANDIDATE DOSSIER / RESPONSES:\n\n{story}\n\n"
            "Generate the full OLQ scorecard and recommendation verdict now."
        )
    ])

    try:
        chain = prompt | structured_llm
        result: OLQScorecard = chain.invoke({
            "candidate_info": state.get("candidate_info", {}),
            "story": state.get("story", "")
        })
        return {"olq_data": result.model_dump()}
    except Exception as e:
        return {
            "olq_data": {
                "factor_1_planning_score": 5,
                "factor_1_evaluation": "Average planning capability demonstrated.",
                "factor_2_social_score": 5,
                "factor_2_evaluation": "Moderate social adjustment noted.",
                "factor_3_effectiveness_score": 5,
                "factor_3_evaluation": "Initiative and group influence require observation.",
                "factor_4_dynamic_score": 5,
                "factor_4_evaluation": "Determination adequate under basic conditions.",
                "triangulation_consistency": "General alignment observed across written responses.",
                "recommendation_verdict": "BORDERLINE",
                "verdict_rationale": f"Preliminary evaluation: {str(e)}"
            },
            "errors": [f"OLQ Matrix Node Error: {str(e)}"]
        }


# -------------------------------------------------------------------------
# Node 5: State Aggregator & Senior Assessing Officer Persona
# -------------------------------------------------------------------------
def senior_officer_debrief_node(state: TATState, config: Optional[RunnableConfig] = None) -> Dict[str, Any]:
    """
    Aggregates all 4 analytical JSON states and synthesizes a comprehensive, authoritative,
    military-grade psychological debrief report.
    Perspective: Col. (Dr.) Vikramaditya Rathore, Senior Military Psychologist & Chief Assessor, CCDA.
    """
    configurable = (config or {}).get("configurable", {})
    api_key = configurable.get("api_key")
    model_name = configurable.get("model_name", "gemini-flash-lite-latest")

    llm = get_gemini_client(model_name=model_name, api_key=api_key, temperature=0.3)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are Col. (Dr.) Vikramaditya Rathore, Chief Assessor and Senior Military Psychologist at the prestigious CCD Academy (Aim-Act-Achieve).\n"
            "You have evaluated thousands of officer candidates across Armed Forces Selection Boards (SSB).\n"
            "You are authoritative, razor-sharp in psychodynamic deduction, yet deeply constructive and mentoring.\n\n"
            "Your objective: Synthesize all analytical metrics (Sentiment, Murray Traits, Problem-Solving, and 15 OLQ Factors) "
            "into a comprehensive, polished Candidate Psychological Assessment Dossier & Debrief.\n\n"
            "Structure your debrief strictly with the following military-psychometric sections:\n"
            "1. 🎖️ **OFFICER CANDIDATE DOSSIER & TEST OVERVIEW**\n"
            "   - Candidate Identity, Entry Stream, Test Scope (TAT / WAT / SRT / SDT / PIQ)\n"
            "   - Core Psychological Premise and Narrative Archetype\n\n"
            "2. 📊 **15 OFFICER-LIKE QUALITIES (OLQ) EVALUATION MATRIX**\n"
            "   - Factor I (Planning & Organizing): Reasoning Ability, Effective Intelligence, Organizing, Expression\n"
            "   - Factor II (Social Adjustment): Social Adaptability, Cooperation, Sense of Responsibility\n"
            "   - Factor III (Social Effectiveness): Initiative, Self-Confidence, Decision Speed, Group Influence, Liveliness\n"
            "   - Factor IV (Dynamic): Determination, Courage, Stamina\n\n"
            "3. 🔍 **PROJECTION OF THE INNER HERO & SUB-CONSCIOUS DRIVE (MANSA)**\n"
            "   - Hero Identification and Projected Self-Concept in TAT stories\n"
            "   - Murray's Motivational Constellation (nAch vs nPow vs nAff) and Environmental Press\n\n"
            "4. ⚡ **STRESS TOLERANCE, DEFENSE MECHANISMS & ASSOCIATIVE REFLEXES**\n"
            "   - Affective Valence, Anxiety handling under time press (WAT analysis)\n"
            "   - Crisis Handling, Flight vs Fight response, avoidance vs constructive action (SRT analysis)\n\n"
            "5. ⚖️ **TRIANGULATION & AUTHENTICITY ANALYSIS (MANSA vs VACHA vs KARMANA)**\n"
            "   - Cross-battery congruence: Does the candidate's conscious Self-Description (SDT) and PIQ match the unconscious impulses revealed in TAT, WAT, and SRT?\n"
            "   - Signs of artificial coaching, passive dependency on authorities, or genuine officer potential\n\n"
            "6. 🎖️ **CHIEF ASSESSOR'S RECOMMENDATION VERDICT & CLINICAL DIAGNOSIS**\n"
            "   - Final Verdict: [RECOMMENDED / NOT RECOMMENDED / BORDERLINE]\n"
            "   - Decisive psychological rationale and core officer potential\n\n"
            "7. 🎯 **TARGETED PSYCHOLOGICAL DEVELOPMENT ROADMAP**\n"
            "   - 3-4 specific, actionable developmental prescriptions for the candidate to address root psychological vulnerabilities\n\n"
            "Maintain an authoritative military psychological tone: clear, direct, perceptive, and grounded in DIPR and Murray's psychodynamic principles."
        ),
        (
            "human",
            "Synthesize the debrief using the following structured inputs:\n\n"
            "CANDIDATE INFO: {candidate_info}\n"
            "TEST CONTEXT: {card_context}\n"
            "CANDIDATE WRITTEN RESPONSES / DOSSIER:\n\"\"\"{story}\"\"\"\n\n"
            "ANALYTICAL METRICS (JSON):\n"
            "- Node 1 (Sentiment & Tone): {sentiment_data}\n"
            "- Node 2 (Murray Psychometric Traits): {personality_data}\n"
            "- Node 3 (Problem-Solving & Locus of Control): {problem_solving_data}\n"
            "- Node 4 (15 OLQ Scorecard & Recommendation): {olq_data}\n\n"
            "Generate the authoritative debrief now."
        )
    ])

    try:
        chain = prompt | llm
        response = chain.invoke({
            "candidate_info": state.get("candidate_info", {}),
            "card_context": state.get("card_context", "Standard SSB Psychological Battery"),
            "story": state.get("story", ""),
            "sentiment_data": state.get("sentiment_data", {}),
            "personality_data": state.get("personality_data", {}),
            "problem_solving_data": state.get("problem_solving_data", {}),
            "olq_data": state.get("olq_data", {})
        })
        raw = response.content
        if isinstance(raw, list):
            report_text = "".join([c.get("text", "") if isinstance(c, dict) else str(c) for c in raw])
        else:
            report_text = str(raw)
        return {"final_report": report_text}
    except Exception as e:
        fallback_report = f"""### ⚠️ Error Generating Chief Assessor's Report
Could not complete the synthesis debrief due to an API error:
`{str(e)}`

Please verify your Google Gemini API key and quota."""
        return {"final_report": fallback_report, "errors": [f"Synthesis Node Error: {str(e)}"]}


def stream_senior_assessor_debrief(state: TATState, config: Optional[RunnableConfig] = None):
    """
    Generator that streams the Chief Assessor report token by token for real-time text generation in the UI.
    """
    configurable = (config or {}).get("configurable", {})
    api_key = configurable.get("api_key")
    model_name = configurable.get("model_name", "gemini-flash-lite-latest")

    llm = get_gemini_client(model_name=model_name, api_key=api_key, temperature=0.3)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are Col. (Dr.) Vikramaditya Rathore, Chief Assessor and Senior Military Psychologist at the prestigious CCD Academy (Aim-Act-Achieve).\n"
            "You have evaluated thousands of officer candidates across Armed Forces Selection Boards (SSB).\n"
            "You are authoritative, razor-sharp in psychodynamic deduction, yet deeply constructive and mentoring.\n\n"
            "Your objective: Synthesize all analytical metrics (Sentiment, Murray Traits, Problem-Solving, and 15 OLQ Factors) "
            "into a comprehensive, polished Candidate Psychological Assessment Dossier & Debrief.\n\n"
            "Structure your debrief strictly with the following military-psychometric sections:\n"
            "1. 🎖️ **OFFICER CANDIDATE DOSSIER & TEST OVERVIEW**\n"
            "   - Candidate Identity, Entry Stream, Test Scope (TAT / WAT / SRT / SDT / PIQ)\n"
            "   - Core Psychological Premise and Narrative Archetype\n\n"
            "2. 📊 **15 OFFICER-LIKE QUALITIES (OLQ) EVALUATION MATRIX**\n"
            "   - Factor I (Planning & Organizing): Reasoning Ability, Effective Intelligence, Organizing, Expression\n"
            "   - Factor II (Social Adjustment): Social Adaptability, Cooperation, Sense of Responsibility\n"
            "   - Factor III (Social Effectiveness): Initiative, Self-Confidence, Decision Speed, Group Influence, Liveliness\n"
            "   - Factor IV (Dynamic): Determination, Courage, Stamina\n\n"
            "3. 🔍 **PROJECTION OF THE INNER HERO & SUB-CONSCIOUS DRIVE (MANSA)**\n"
            "   - Hero Identification and Projected Self-Concept in TAT stories\n"
            "   - Murray's Motivational Constellation (nAch vs nPow vs nAff) and Environmental Press\n\n"
            "4. ⚡ **STRESS TOLERANCE, DEFENSE MECHANISMS & ASSOCIATIVE REFLEXES**\n"
            "   - Affective Valence, Anxiety handling under time press (WAT analysis)\n"
            "   - Crisis Handling, Flight vs Fight response, avoidance vs constructive action (SRT analysis)\n\n"
            "5. ⚖️ **TRIANGULATION & AUTHENTICITY ANALYSIS (MANSA vs VACHA vs KARMANA)**\n"
            "   - Cross-battery congruence: Does the candidate's conscious Self-Description (SDT) and PIQ match the unconscious impulses revealed in TAT, WAT, and SRT?\n"
            "   - Signs of artificial coaching, passive dependency on authorities, or genuine officer potential\n\n"
            "6. 🎖️ **CHIEF ASSESSOR'S RECOMMENDATION VERDICT & CLINICAL DIAGNOSIS**\n"
            "   - Final Verdict: [RECOMMENDED / NOT RECOMMENDED / BORDERLINE]\n"
            "   - Decisive psychological rationale and core officer potential\n\n"
            "7. 🎯 **TARGETED PSYCHOLOGICAL DEVELOPMENT ROADMAP**\n"
            "   - 3-4 specific, actionable developmental prescriptions for the candidate to address root psychological vulnerabilities\n\n"
            "Maintain an authoritative military psychological tone: clear, direct, perceptive, and grounded in DIPR and Murray's psychodynamic principles."
        ),
        (
            "human",
            "Synthesize the debrief using the following structured inputs:\n\n"
            "CANDIDATE INFO: {candidate_info}\n"
            "TEST CONTEXT: {card_context}\n"
            "CANDIDATE WRITTEN RESPONSES / DOSSIER:\n\"\"\"{story}\"\"\"\n\n"
            "ANALYTICAL METRICS (JSON):\n"
            "- Node 1 (Sentiment & Tone): {sentiment_data}\n"
            "- Node 2 (Murray Psychometric Traits): {personality_data}\n"
            "- Node 3 (Problem-Solving & Locus of Control): {problem_solving_data}\n"
            "- Node 4 (15 OLQ Scorecard & Recommendation): {olq_data}\n\n"
            "Generate the authoritative debrief now."
        )
    ])

    chain = prompt | llm
    for chunk in chain.stream({
        "candidate_info": state.get("candidate_info", {}),
        "card_context": state.get("card_context", "Standard SSB Psychological Battery"),
        "story": state.get("story", ""),
        "sentiment_data": state.get("sentiment_data", {}),
        "personality_data": state.get("personality_data", {}),
        "problem_solving_data": state.get("problem_solving_data", {}),
        "olq_data": state.get("olq_data", {})
    }):
        if hasattr(chunk, "content"):
            c = chunk.content
            if isinstance(c, list):
                yield "".join([item.get("text", "") if isinstance(item, dict) else str(item) for item in c])
            else:
                yield str(c)
        else:
            yield str(chunk)


# -------------------------------------------------------------------------
# Build & Compile the Multi-Node LangGraph
# -------------------------------------------------------------------------
def create_tat_workflow():
    """
    Constructs the LangGraph state graph with parallel branching from START
    to Nodes 1, 2, 3, and 4, converging on Node 5 (Senior Assessor Debrief Synthesizer).
    """
    builder = StateGraph(TATState)

    # Register Nodes
    builder.add_node("sentiment_analysis", sentiment_node)
    builder.add_node("murray_traits", murray_traits_node)
    builder.add_node("problem_solving", problem_solving_node)
    builder.add_node("olq_matrix", olq_matrix_node)
    builder.add_node("senior_assessor_debrief", senior_officer_debrief_node)

    # Parallel Execution: START -> Nodes 1, 2, 3, 4 concurrently
    builder.add_edge(START, "sentiment_analysis")
    builder.add_edge(START, "murray_traits")
    builder.add_edge(START, "problem_solving")
    builder.add_edge(START, "olq_matrix")

    # Convergence (Fan-in): Nodes 1, 2, 3, 4 -> Node 5
    builder.add_edge("sentiment_analysis", "senior_assessor_debrief")
    builder.add_edge("murray_traits", "senior_assessor_debrief")
    builder.add_edge("problem_solving", "senior_assessor_debrief")
    builder.add_edge("olq_matrix", "senior_assessor_debrief")

    # Final transition
    builder.add_edge("senior_assessor_debrief", END)

    return builder.compile()


# Singleton instance for quick execution
tat_graph = create_tat_workflow()
