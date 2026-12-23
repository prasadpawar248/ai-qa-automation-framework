import os
os.environ["HF_HOME"] = "E:\\AI_Testing_Practice\\hf_cache"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import time
import pytest
from dotenv import load_dotenv, find_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq

from deepeval import assert_test
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualPrecisionMetric, ContextualRecallMetric
from deepeval.models.base_model import DeepEvalBaseLLM

load_dotenv(find_dotenv(), override=True)

# १. DeepEval साठी Custom Groq Judge
class GroqJudge(DeepEvalBaseLLM):
    def __init__(self, model):
        self.model = model
    def load_model(self):
        return self.model
    def generate(self, prompt: str) -> str:
        time.sleep(2)
        return self.model.invoke(prompt).content
    async def a_generate(self, prompt: str) -> str:
        time.sleep(2)
        res = await self.model.ainvoke(prompt)
        return res.content
    def get_model_name(self):
        return "Groq-Qwen-Judge"

judge_llm = ChatGroq(model_name="qwen/qwen3.8-27b", temperature=0)
custom_judge = GroqJudge(model=judge_llm)

# २. PDF Vector DB तयार करणे
@pytest.fixture(scope="module")
def pdf_retriever():
    loader = PyPDFLoader("company_rules.pdf")
    pages = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=80)
    chunks = splitter.split_documents(pages)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_db = Chroma.from_documents(documents=chunks, embedding=embeddings)
    return vector_db.as_retriever(search_kwargs={"k": 2})

# ३. Retrieval Quality Test (Contextual Precision & Recall)
def test_vector_db_retrieval_quality(pdf_retriever):
    question = "What are the rules for uploading client source code on public AI websites?"
    expected_answer = "Employees are strictly prohibited from uploading client source code or customer PII data onto public AI websites."
    
    # Vector DB मधून संबंधित २ तुकडे शोधणे
    retrieved_docs = pdf_retriever.invoke(question)
    retrieved_contexts = [doc.page_content for doc in retrieved_docs]
    
    # चॅटबॉटचे उत्तर तयार करणे
    llm = ChatGroq(model_name="qwen/qwen3.8-27b", temperature=0)
    actual_output = llm.invoke(f"Context: {retrieved_contexts}\nQuestion: {question}").content
    
    print(f"\nप्रश्न: {question}")
    print(f"शोधलेला १ला तुकडा (Rank 1): {retrieved_contexts[0]}")
    print(f"शोधलेला २रा तुकडा (Rank 2): {retrieved_contexts[1]}")
    
    # DeepEval Retrieval Test Case
    test_case = LLMTestCase(
        input=question,
        actual_output=actual_output,
        expected_output=expected_answer,
        retrieval_context=retrieved_contexts
    )
    
    precision = ContextualPrecisionMetric(threshold=0.7, model=custom_judge)
    recall = ContextualRecallMetric(threshold=0.7, model=custom_judge)
    
    assert_test(test_case, [precision, recall])
