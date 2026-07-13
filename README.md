# Cotiviti Intern Assessment : Shruthi Venkataraman

**Title:** DARA-Claims: Agentic, Explainable AI for Healthcare Payment Integrity  
**Topic:** Topic 2 — Clinical Decision Making and Pattern Recognition in Health Care  
**University:** Texas A&M University  
**Submitted to:** Jesus Hurtado, Cotiviti

## Overview
DARA-Claims is an explainable, multi-agent decision-support architecture for healthcare payment integrity. It extends Dynamic Attention Reallocation (DARA) into claims adjudication, pairing a multimodal encoder with a council of specialized agents — clinical evidence, coding, policy retrieval (RAG), medical necessity, and fraud/waste/abuse — whose findings are synthesized by a Clinical Judge Agent into a transparent Approve / Deny / Manual Review recommendation with confidence scores, citations, and a full audit trail.

The accompanying proof-of-concept implements the **Policy Retrieval and Medical Necessity loop** end-to-end: given a claim, it retrieves the most relevant payer policy via similarity search and grounds an explainable decision in the retrieved text, demonstrating the RAG core that keeps every recommendation traceable to authoritative documentation.

The POC demonstrates the RAG loop: claim → policy retrieval by similarity search → explainable, citation-grounded decision.

## Sources
Full bibliography (APA) is on page 3 of the report. Key references include Qwen2-VL (Wang et al., 2024), CheXpert (Irvin et al., 2019), MIMIC-CXR-JPG (Johnson et al., 2019), MIMIC-IV-ECG (Gow et al., 2023), LoRA (Hu et al., 2022), and DARA (Chen et al., 2025).
