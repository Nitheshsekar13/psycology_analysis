# ✦ Gemini Psychometric Evaluator
### SSB & Defence Candidate Handwritten Test Booklet Assessment & Interactive Assessor Chat

A conversational, military-psychology assessment platform built with **Google Gemini Multimodal Vision (`gemini-3.5-flash`)**, **LangGraph Multi-Node Pipeline**, and **Streamlit**, featuring a **Gemini-inspired dark web interface with streaming output** and **interactive candidate Q&A**.

---

## 🏛️ System Architecture

```mermaid
graph TD
    UPLOAD([User: Attached Scanned Handwritten Booklet '+' or Follow-up Query]) --> DECIDE{Input Type?}
    
    DECIDE -->|New Booklet Upload| VISION[Gemini Multimodal Vision Transcriber]
    VISION --> DOSSIER[Dossier: PIQ + TAT + WAT + SRT + SDT]
    
    DOSSIER --> Node1[Node 1: Sentiment & Defense Mechanisms]
    DOSSIER --> Node2[Node 2: Murray's Psychogenic Trait Constellation]
    DOSSIER --> Node3[Node 3: Cognitive Problem Solving & Locus of Control]
    DOSSIER --> Node4[Node 4: 15 Officer-Like Qualities OLQ Matrix]
    
    Node1 --> STREAM[Col. Rathore Debrief Streamer]
    Node2 --> STREAM
    Node3 --> STREAM
    Node4 --> STREAM
    
    STREAM --> CHAT([Real-Time Streaming Output Line-by-Line])
    
    DECIDE -->|Candidate Follow-up Q&A| CHATENG[Col. Rathore Psychometric Chat Engine]
    CHATENG --> CHAT

    classDef vision fill:#1E293B,stroke:#F59E0B,stroke-width:2px,color:#F8FAFC;
    classDef parallel fill:#1E293B,stroke:#38BDF8,stroke-width:2px,color:#F8FAFC;
    classDef stream fill:#312E81,stroke:#818CF8,stroke-width:2px,color:#FFFFFF;
    classDef chat fill:#0F172A,stroke:#10B981,stroke-width:2px,color:#E2E8F0;

    class UPLOAD,VISION,DOSSIER vision;
    class Node1,Node2,Node3,Node4 parallel;
    class STREAM,CHATENG stream;
    class CHAT chat;
```

---

## ⚡ Core Features

### 1. 💬 Gemini-Inspired Minimalist Web UI with `+` Attachment Button
- Modern dark web interface inspired by **Google Gemini** (`#131314` obsidian slate, pill cards, tactical badges).
- Sleek bottom input bar featuring a **`+` icon** to directly attach any candidate test file (scanned handwritten PDF, PNG/JPG photos of answer sheets, text files).
- Quick suggestion chips for 1-click evaluation of real candidate booklets (**S. Balaji**, **Pavithra T**, **Lt. Arjun**).

### 2. ⚡ Real-Time Streaming Output (Line-by-Line / ChatGPT & Gemini Style)
- Both the Senior Assessor Debrief report and interactive follow-up responses stream onto the screen **line-by-line / token-by-token** with a typewriter effect.
- Generates structured 15 OLQ Factor scorecards, Murray needs gauges ($nAch, nAff, nPow$), and official recommendation badges:
  - **`RECOMMENDED`** (Emerald)
  - **`NOT RECOMMENDED`** (Crimson)
  - **`BORDERLINE`** (Amber)

### 3. 🗣️ Interactive Candidate Follow-up Q&A ("candidate question kattalum answer pannum")
- After the psychological assessment is rendered, the candidate or assessor can ask any question in the chat bar:
  - *"Why was I given NOT RECOMMENDED?"*
  - *"Which specific Officer-Like Qualities did I lack?"*
  - *"What does my TAT Story 3 reveal about my subconscious?"*
  - *"How can I improve my decision speed and social adjustment before my next SSB?"*
- **Col. (Dr.) Vikramaditya Rathore** answers directly in streaming mode, citing the candidate's exact handwritten phrases from TAT, WAT, SRT, and SDT, and delivering actionable military psychological coaching.

### 4. 🔍 Multimodal Handwritten Ingestion for Any Document
- Transcribes scanned handwritten answer sheets directly via Gemini's vision engine without needing OCR software.
- Preserves raw candidate grammar, spelling, and omissions (essential clinical indicators).

---

## 🚀 Quick Setup & Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Set API Key
Create or edit `.env`:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
```

### 3. Launch Application
```bash
streamlit run app.py
```
Open **[http://localhost:8501](http://localhost:8501)** in your browser.

---

## 📁 Repository Structure
- [`app.py`](app.py): Gemini web chat UI with docked chat bar, `+` file attachment button, streaming output, and interactive Q&A.
- [`chat_engine.py`](chat_engine.py): Streaming conversational engine for Col. Rathore's interactive Q&A.
- [`graph.py`](graph.py): Multi-node LangGraph pipeline with parallel analytical nodes (Sentiment, Murray Traits, Problem-Solving, 15 OLQ Matrix).
- [`transcriber.py`](transcriber.py): Multimodal Gemini Vision transcription engine for scanned handwritten booklets.
- [`sample_data.py`](sample_data.py): Full transcriptions of real candidate booklets (S. Balaji & Pavithra T).
- [`schemas.py`](schemas.py): Pydantic schemas enforcing structured psychometric outputs and OLQ scorecards.
- [`requirements.txt`](requirements.txt): Production dependencies.
