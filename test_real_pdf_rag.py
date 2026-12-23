import os
os.environ["HF_HOME"] = "E:\\AI_Testing_Practice\\hf_cache"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import pytest
from dotenv import load_dotenv, find_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq

# .env फाईलमधून GROQ_API_KEY लोड करणे
load_dotenv(find_dotenv(), override=True)

PDF_FILENAME = "company_rules.pdf"

# १. खरा PDF RAG Pipeline तयार करणे (Load -> Chunk -> Embed -> Vector DB)
@pytest.fixture(scope="module")
def rag_retriever():
    # पाऊल A: मघाशी बनवलेली PDF लोड करणे
    loader = PyPDFLoader(PDF_FILENAME)
    pages = loader.load()
    
    # पाऊल B: सुधारित Chunk Size (जेणेकरून लहान तुकडे पडणार नाहीत)
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=80)
    chunks = splitter.split_documents(pages)
    
    # पाऊल C: मोफत Local HuggingFace Embeddings वापरून Vector DB (Chroma) बनवणे
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_db = Chroma.from_documents(documents=chunks, embedding=embeddings)
    
    # सर्वात संबंधित २ तुकडे शोधणारा Retriever
    return vector_db.as_retriever(search_kwargs={"k": 2})

# २. Complete RAG Chatbot फंक्शन
def ask_pdf_rag_bot(retriever, question):
    # स्टेप १: Vector DB मधून संबंधित संदर्भ शोधणे (Retrieval)
    retrieved_docs = retriever.invoke(question)
    context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])
    
    # स्टेप २: शोधलेला संदर्भ AI ला देऊन उत्तर तयार करणे (Generation)
    llm = ChatGroq(model_name="qwen/qwen3.8-27b", temperature=0.0)
    prompt = f"""
    Answer the question using ONLY the retrieved context below. 
    If the answer is not in the context, reply strictly: 'Information not found in PDF'.
    
    Retrieved Context:
    {context_text}
    
    Question: {question}
    """
    response = llm.invoke(prompt)
    return response.content.strip(), retrieved_docs

# ३. Automated QA Test Cases (Retrieval + Generation दोन्ही तपासणे)
def test_pdf_rag_food_allowance(rag_retriever):
    question = "What is the daily food allowance for US and UK travel?"
    answer, docs = ask_pdf_rag_bot(rag_retriever, question)
    
    print(f"\n[Test 1] प्रश्न: {question}")
    print(f"शोधलेला संदर्भ (Retrieved Chunk): {docs[0].page_content}")
    print(f"AI उत्तर: {answer}")
    
    # QA Assertions: बरोबर तुकडा शोधला का आणि उत्तर बरोबर आहे का?
    assert "$60" in docs[0].page_content, "Vector DB ने चुकीचा पॅराग्राफ शोधला!"
    assert "$60" in answer

def test_pdf_rag_resignation_assets(rag_retriever):
    question = "What happens if I fail to return company assets upon resignation?"
    answer, docs = ask_pdf_rag_bot(rag_retriever, question)
    
    print(f"\n[Test 2] प्रश्न: {question}")
    print(f"AI उत्तर: {answer}")
    
    assert "Full and Final" in answer or "FnF" in answer

def test_pdf_rag_hallucination_trap(rag_retriever):
    question = "Does the company provide free gym membership?"
    answer, _ = ask_pdf_rag_bot(rag_retriever, question)
    
    print(f"\n[Test 3 - Trap] प्रश्न: {question}")
    print(f"AI उत्तर: {answer}")
    
    assert "not found" in answer.lower()
