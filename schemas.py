"""
Pydantic Schemas & State Definitions for Agentic SSB / TAT Psychometric Evaluator.
Strictly enforced structured outputs for zero-hallucination analysis of handwritten candidate test dossiers.
"""

import operator
from typing import List, Optional, Dict, Any, Literal, Annotated
from typing_extensions import TypedDict
from pydantic import BaseModel, Field


# -------------------------------------------------------------------------
# Node 1: Sentiment & Tone Analysis Schema
# -------------------------------------------------------------------------
class SentimentAnalysis(BaseModel):
    stress_level: int = Field(
        ...,
        ge=1,
        le=10,
        description="Assessed psychological stress level displayed in the responses (1 = Completely Calm, 10 = Severe Panic/Crisis)."
    )
    optimism_score: int = Field(
        ...,
        ge=1,
        le=10,
        description="General outlook and optimism projected onto narratives/associations (1 = Hopeless/Depressive, 10 = Highly Optimistic)."
    )
    dominant_tone: str = Field(
        ...,
        description="Primary emotional atmosphere of candidate's projection (e.g., Resilient, Avoidant, Anxious, Duty-Driven, Defeated)."
    )
    emotional_valence: Literal["Positive", "Neutral", "Negative", "Fluctuating"] = Field(
        ...,
        description="Overarching emotional direction and valence across responses."
    )
    key_sentiments: List[str] = Field(
        ...,
        description="Specific affective sentiments identified in candidate's projection (e.g., Guilt, Courage, Dread, Filial Piety, Insecurity)."
    )
    clinical_observation: str = Field(
        ...,
        description="Clinical observation regarding psychological defense mechanisms (e.g., sublimation, rationalization, denial, passive withdrawal) detected in handwriting and syntax."
    )


# -------------------------------------------------------------------------
# Node 2: Murray's Psychometric Trait Evaluator Schema
# -------------------------------------------------------------------------
class MurrayTraits(BaseModel):
    nAch: int = Field(
        ...,
        ge=1,
        le=10,
        description="Need for Achievement: Drive to overcome obstacles, exercise power over ideas, and attain a high standard."
    )
    nAff: int = Field(
        ...,
        ge=1,
        le=10,
        description="Need for Affiliation: Desire to draw near and enjoyably cooperate or converse with an allied other."
    )
    nPow: int = Field(
        ...,
        ge=1,
        le=10,
        description="Need for Power / Dominance: Desire to control one's environment, influence, command, or direct others."
    )
    press_factors: List[str] = Field(
        ...,
        description="Environmental pressures and external forces (Murray's 'Press') acting upon the candidate/protagonist (e.g., poverty, family pressure, fear of failure, danger)."
    )
    hero_identification: str = Field(
        ...,
        description="Characterization of the projected hero/protagonist, emotional vulnerability, and candidate's projected self-concept."
    )
    core_needs_summary: str = Field(
        ...,
        description="Synthesized summary of the candidate's primary motivational constellation according to Murray's system."
    )


# -------------------------------------------------------------------------
# Node 3: Problem Solving & Locus of Control Schema
# -------------------------------------------------------------------------
class ProblemSolvingAnalysis(BaseModel):
    locus_of_control: Literal["Internal", "External", "Balanced"] = Field(
        ...,
        description="Locus of control: Internal (candidate feels responsible for outcome) vs External (blames fate/authorities/chance) vs Balanced."
    )
    action_orientation: Literal["Proactive", "Reactive", "Passive", "Paralyzed"] = Field(
        ...,
        description="Response to crisis or dilemma: Proactive (takes direct initiative), Reactive (waits for prompt), Passive (shifts responsibility), Paralyzed."
    )
    resolution_quality: Literal["Constructive", "Avoidant", "Tragic", "Unresolved", "Deus Ex Machina"] = Field(
        ...,
        description="Quality and psychological maturity of the resolution in TAT and SRT."
    )
    obstacles_tackled: List[str] = Field(
        ...,
        description="Specific concrete conflicts or challenges addressed through deliberate action in the test responses."
    )
    strategic_depth_score: int = Field(
        ...,
        ge=1,
        le=10,
        description="Evaluation of foresight, practical resourcefulness, and realistic planning (1 = Incoherent/impulsive, 10 = Masterful strategic foresight)."
    )
    assessment_rationale: str = Field(
        ...,
        description="Detailed psychometric deduction outlining candidate's decision-making maturity under pressure."
    )


# -------------------------------------------------------------------------
# Node 4: 15 Officer-Like Qualities (OLQ) Matrix & Recommendation Schema
# -------------------------------------------------------------------------
class OLQScorecard(BaseModel):
    factor_1_planning_score: int = Field(
        ...,
        ge=1,
        le=10,
        description="Factor I - Planning & Organizing (Reasoning Ability, Effective Intelligence, Organizing Ability, Power of Expression)."
    )
    factor_1_evaluation: str = Field(
        ...,
        description="Detailed notes on Reasoning Ability, Practical Intelligence, and Clarity of Expression."
    )
    factor_2_social_score: int = Field(
        ...,
        ge=1,
        le=10,
        description="Factor II - Social Adjustment (Social Adaptability, Cooperation, Sense of Responsibility)."
    )
    factor_2_evaluation: str = Field(
        ...,
        description="Detailed notes on Social Adaptability, Team Spirit, and Sense of Duty/Responsibility."
    )
    factor_3_effectiveness_score: int = Field(
        ...,
        ge=1,
        le=10,
        description="Factor III - Social Effectiveness (Initiative, Self-Confidence, Speed of Decision, Ability to Influence, Liveliness)."
    )
    factor_3_evaluation: str = Field(
        ...,
        description="Detailed notes on Initiative, Decision Speed under pressure, and Ability to Influence Peers."
    )
    factor_4_dynamic_score: int = Field(
        ...,
        ge=1,
        le=10,
        description="Factor IV - Dynamic (Determination, Courage, Stamina)."
    )
    factor_4_evaluation: str = Field(
        ...,
        description="Detailed notes on Mental Stamina, Physical/Moral Courage, and Determination in the face of obstacles."
    )
    triangulation_consistency: str = Field(
        ...,
        description="Cross-battery consistency check (Mansa vs Vacha): Does the candidate's TAT subconscious projection align with WAT reflexes, SRT actions, and SDT self-description?"
    )
    recommendation_verdict: Literal["RECOMMENDED", "NOT RECOMMENDED", "BORDERLINE"] = Field(
        ...,
        description="Final Armed Forces Services Selection Board (SSB) psychological recommendation verdict."
    )
    verdict_rationale: str = Field(
        ...,
        description="Core clinical justification for the recommendation verdict."
    )


# -------------------------------------------------------------------------
# LangGraph Workflow State Schema (TypedDict)
# -------------------------------------------------------------------------
class TATState(TypedDict, total=False):
    candidate_info: Dict[str, Any]
    card_context: str
    stimulus_image_description: Optional[str]
    story: str
    test_type: Optional[str]
    sentiment_data: Optional[Dict[str, Any]]
    personality_data: Optional[Dict[str, Any]]
    problem_solving_data: Optional[Dict[str, Any]]
    olq_data: Optional[Dict[str, Any]]
    final_report: Optional[str]
    errors: Annotated[List[str], operator.add]
