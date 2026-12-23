import os
import pytest
from fpdf import FPDF
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

PDF_FILENAME = "company_rules.pdf"

# १. सरावासाठी एक खरी PDF फाईल तयार करणे (Setup)
@pytest.fixture(scope="module", autouse=True)
def create_sample_pdf():
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    
    content = (
        "Apex Global Tech - Official IT & Travel Policy 2026.\n\n"
        "Section 1: International Travel Rules.\n"
        "Employees traveling abroad for client meetings must book economy class flights at least 14 days in advance. "
        "Daily food allowance is capped at $60 per day for US and UK locations. All hotel bills must be uploaded within 7 days of return.\n\n"
        "Section 2: Data Privacy & AI Usage.\n"
        "Employees are strictly prohibited from uploading client source code or customer PII data onto public AI websites. "
        "Only internal enterprise-approved LLM tools must be used for daily coding and testing tasks.\n\n"
        "Section 3: Asset Return Policy.\n"
        "Upon resignation, all company assets including laptop, charger, and ID card must be submitted to the IT desk on the last working day. "
        "Failure to return assets will result in a hold on the Full and Final (FnF) settlement."
    )
    pdf.multi_cell(0, 10, txt=content)
    pdf.output(PDF_FILENAME)
    yield
    # टेस्ट संपल्यावर स्वच्छता हवी असल्यास खालील ओळ अनकमेंट करू शकता:
    # if os.path.exists(PDF_FILENAME): os.remove(PDF_FILENAME)

# २. Automated QA Tests for PDF Loading & Chunking
def test_pdf_loading_and_chunking():
    # पाऊल A: PDF लोड करणे
    loader = PyPDFLoader(PDF_FILENAME)
    pages = loader.load()
    
    print(f"\nएकूण वाचलेली पाने (Pages): {len(pages)}")
    assert len(pages) == 1, "PDF मध्ये १ पान असायला हवे!"
    assert "International Travel Rules" in pages[0].page_content

    # पाऊल B: मजकुराचे तुकडे पाडणे (Chunking)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=250,    # प्रत्येक तुकडा जास्तीत जास्त २५० अक्षरांचा
        chunk_overlap=50   # दोन तुकड्यांमध्ये ५० अक्षरांचा ओव्हरलॅप (वाक्य तुटू नये म्हणून)
    )
    chunks = text_splitter.split_documents(pages)
    
    print(f"तयार झालेले एकूण तुकडे (Total Chunks): {len(chunks)}")
    for i, chunk in enumerate(chunks):
        print(f"--- Chunk {i+1} (Length: {len(chunk.page_content)}) ---")
        print(chunk.page_content)

    # पाऊल C: QA Assertions (Chunking ची गुणवत्ता तपासणे)
    assert len(chunks) >= 3, "मजकुराचे किमान ३ तुकडे व्हायला हवेत!"
    for chunk in chunks:
        assert len(chunk.page_content) <= 250, f"Chunk size मर्यादेपेक्षा मोठी झाली: {len(chunk.page_content)}"
        assert len(chunk.page_content.strip()) > 0, "रिकामी (Empty) Chunk तयार झाली आहे!"
