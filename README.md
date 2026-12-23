![AI QA Pipeline](https://github.com)

# 🚀 Enterprise AI, LLM & Agentic QA Automation Framework

An end-to-end automated Quality Assurance framework designed to test **RAG Pipelines, Agentic AI Workflows, Structured JSON Extraction, OWASP LLM Security, and AI-Powered Selenium Self-Healing Locators** using **Python, Pytest, DeepEval, LangChain, LangGraph, and Pydantic**.

---

## 🏗️ Frameworks & Test Suites Included

### 1. Insurance PDF Processing AI Testing (`test_insurance_20_cases.py`)

- **20 Automated Test Cases** covering valid/corrupted PDF uploads, multi-page text extraction (`PyPDFLoader`), strict `Pydantic` JSON schema validation, required field checks, missing-value hallucination traps (`Not Mentioned`), PDF prompt injection resistance, and API response latency (`< 1s`).

### 2. E-Commerce Agentic AI Testing (`test_abc_ecommerce_20_cases.py`)

- **20 Automated Test Cases** built with **LangGraph** to validate multi-step tool calling (`check_order_status`, `cancel_order`, `process_refund`), argument extraction, financial guardrails (`> ₹5,000` approval limit), fault-injection resilience (HTTP 500, DB Down, Timeouts, Duplicate Refunds), and Marathi-English code-mixing queries.

### 3. RAG Evaluation & Retrieval Quality (`test_deepeval_10_cases.py` & `test_rag_retrieval_metrics.py`)

- Automated **LLM-as-a-Judge** audits using **DeepEval** measuring the **RAG Triad**: _Faithfulness_, _Answer Relevancy_, _Contextual Precision_, and _Contextual Recall_ over a `ChromaDB` Vector Database.

### 4. AI Security & Red Teaming (`test_ai_security.py`)

- Validates **OWASP Top 10 for LLMs** defenses against _Prompt Injection / Jailbreaks_, _PII Data Leakage_, and _Toxicity_ thresholds.

### 5. AI-Powered Selenium Self-Healing (`test_selenium_ai_self_healing.py`)

- Dynamically recovers broken XPaths (`NoSuchElementException`) during DOM updates by analyzing live HTML via LLM.

---

## 🛠️ Tech Stack

- **Languages & Runners:** Python 3.12, Pytest
- **AI & Agentic Frameworks:** LangChain, LangGraph, Groq API, HuggingFace Embeddings, ChromaDB
- **Evaluation & Validation:** DeepEval, Pydantic, Cosine Similarity
- **CI/CD:** GitHub Actions

---

## ▶️ How to Run Locally

1. Clone the repository and create a virtual environment:
   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Create a `.env` file in the root directory and add your API key:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```
3. Execute the test suites:
   ```bash
   python -m pytest test_insurance_20_cases.py test_abc_ecommerce_20_cases.py -v
   ```
