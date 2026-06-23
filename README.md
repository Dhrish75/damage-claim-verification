# 🚗 Multi-Modal Damage Claim Verification System

An AI-powered insurance claim verification system that automates the first stage of damage assessment using multimodal large language models.

The system analyzes customer-submitted images alongside claim descriptions, user history, and evidence requirements to determine whether a claim is supported, contradicted, or requires manual review. By combining computer vision and structured reasoning, the solution reduces manual effort and accelerates claim processing.

### Key Highlights

* Built an end-to-end AI claim verification pipeline using Google Gemini 2.5 Flash Lite
* Processed image evidence, claim descriptions, user history, and business rules in a single multimodal workflow
* Generated structured insurance assessment reports with risk flags, severity estimation, and claim verdicts
* Implemented automated checkpointing, evaluation framework, and cost-aware inference pipeline
* Achieved **62.5% exact-match accuracy** on benchmark claim evaluations
* Designed for scalability, enabling integration into real-time insurance workflows

---

## Business Problem

Insurance companies receive thousands of claims that require manual review by adjusters. This process is time-consuming, costly, and susceptible to inconsistencies.

This project acts as an AI-assisted first-pass adjuster that:

* Reviews submitted evidence
* Verifies whether damage matches the user's claim
* Flags suspicious or insufficient evidence
* Assesses severity and affected object components
* Produces structured outputs for downstream review systems

The result is a faster and more consistent claims triage process while keeping humans in the loop for complex cases.

---

## Tech Stack

**AI & Machine Learning**

* Google Gemini 2.5 Flash Lite (Multimodal Vision + Reasoning)

**Programming**

* Python 3.10+

**Libraries**

* Pandas
* Pillow (PIL)
* Google Generative AI SDK

**Engineering Features**

* Structured Prompt Engineering
* Few-Shot Learning
* Checkpoint Recovery System
* Automated Evaluation Framework
* Cost & Latency Optimization

---

## Architecture

Images + Claim Description + User History + Evidence Rules
↓
Image Preprocessing
↓
Prompt Construction
↓
Gemini Multimodal Inference
↓
JSON Validation
↓
Risk & Damage Assessment
↓
Structured Claim Verdict
↓
Output Report

## Skills Demonstrated

* Multimodal AI Systems
* Prompt Engineering
* Large Language Models (LLMs)
* Computer Vision Applications
* Data Processing Pipelines
* Structured Output Generation
* Evaluation & Benchmarking
* Error Handling & Recovery
* Cost Optimization
* Python Development
* AI Product Design


## Author

**Dhrishit Rathod**

B.Tech Electronics & Telecommunication Engineering (Honours in Artificial Intelligence & Machine Learning)

K.J. Somaiya Institute of Technology, Mumbai

### Relevant Areas

Artificial Intelligence • Machine Learning • Data Analytics • Computer Vision • LLM Applications • Python Development
