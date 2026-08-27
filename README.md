# Project Title 🚀
# Multi Agent Claims Processing Platform
Developed a multimodal AI system that automates the first pass assessment of motor insurance claims by analysing vehicle damage photos, claim narratives, and policy documents together. The goal was not to replace adjusters, but to accelerate triage, cut down manual assessment effort, and enhance consistency for the claims assessment team.



![Demo Screenshot or GIF](./assets/demo.gif)

## 1. Problem Statement
Insurance claims processing is slow, manual, and inconsistent. This platform demonstrates how agentic AI can speed up triage, reduce manual review, and improve consistency across the claims operations team.

## 2. Architecture Overview
  
![Demo Screenshot or GIF](./assets/demo.gif) 
- **Models:** (`GPT‑4` models)
- **Data:** Vehicle Damage photos, Claim Narratives, and Policy Documents 
- **Pipeline:** Inference flow, RAG, agents
- **Governance:** Safety, grounding, audit logging, GDPR considerations.

## 3. Key Features 
- Multimodal first‑pass claims assessment combining vehicle damage photos, claim narratives, and policy documents.

#### 1. **Vision pipeline:** 
- Detects damaged regions in vehicle images.
- Classifies severity (minor, moderate, severe).

#### 2. **Text extraction pipeline (LLM‑based):**  
- Converts claim descriptions into structured data.
- Extracts cause of loss, impact location, and narrative consistency.

#### 3. **Policy RAG component:** 
- Chunks and embeds policy documents.
- Stores embeddings in ChromaDB.
- Retrieves relevant clauses for coverage reasoning.
- LLM evaluates coverage likelihood using retrieved policy text + extracted claim facts.

#### 4. **Decision fusion layer**
- Combines outputs from all pipelines.
- Produces structured JSON summaries including severity, coverage assessment, confidence scores, and explanations.

#### 5. **User interface**
- Delivered through a Gradio UI for claims handlers.
- Provides clear, human‑readable decision explanations.





## 4. Tech Stack
- Python
- GPT4 models
- Chroma Vector Database
- Gradio UI
- FastAPI
- Responsible AI & Governance



