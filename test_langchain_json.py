import os
import pytest
from dotenv import load_dotenv, find_dotenv
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# .env फाईलमधून GROQ_API_KEY लोड करणे
load_dotenv(find_dotenv(), override=True)

# १. अपेक्षित JSON साचा (Schema) तयार करणे (QA Validation साठी)
class ReviewAnalysis(BaseModel):
    sentiment: str = Field(description="Must be either Positive, Negative, or Neutral")
    rating: int = Field(description="Rating between 1 and 5 based on the review")
    summary: str = Field(description="One short sentence summarizing the review")

# २. LLM मॉडेल आणि LangChain Structured Output जोडणे
llm = ChatGroq(model_name="qwen/qwen3.8-27b", temperature=0.0)
structured_llm = llm.with_structured_output(ReviewAnalysis)

# ३. LangChain Prompt Template तयार करणे
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a customer feedback analyzer. Extract sentiment, rating (1-5), and summary."),
    ("human", "Analyze this customer review: {review_text}")
])

# ४. LangChain 'Chain' बनवणे (Prompt -> Structured LLM)
analyzer_chain = prompt | structured_llm

# ५. Automated QA Test Cases (JSON Validation)
def test_positive_review_json_schema():
    review = "The laptop battery lasts 12 hours and the screen is super bright. Totally worth the money!"
    
    # चेन चालवणे
    result = analyzer_chain.invoke({"review_text": review})
    
    print(f"\n[Positive Test Output]: {result}")
    
    # QA Assertions (डेटा टाईप आणि व्हॅल्यू तपासणे)
    assert isinstance(result, ReviewAnalysis), "Output did not match Pydantic Schema!"
    assert result.sentiment == "Positive"
    assert isinstance(result.rating, int) and 4 <= result.rating <= 5
    assert len(result.summary) > 5

def test_negative_review_json_schema():
    review = "Worst delivery experience! The box was damaged and the charger was missing."
    
    result = analyzer_chain.invoke({"review_text": review})
    
    print(f"\n[Negative Test Output]: {result}")
    
    assert result.sentiment == "Negative"
    assert isinstance(result.rating, int) and 1 <= result.rating <= 2
