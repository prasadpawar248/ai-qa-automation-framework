import pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric
from deepeval.models.base_model import DeepEvalBaseLLM
from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv
# १. DeepEval साठी आपला मोफत Groq Judge तयार करणे
class GroqJudge(DeepEvalBaseLLM):
    def __init__(self, model):
        self.model = model

    def load_model(self):
        return self.model

    def generate(self, prompt: str) -> str:
        return self.model.invoke(prompt).content

    async def a_generate(self, prompt: str) -> str:
        res = await self.model.ainvoke(prompt)
        return res.content

    def get_model_name(self):
        return "Groq-Qwen-Judge"
load_dotenv()
# तुमची Groq API Key येथे पेस्ट करा
groq_llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model_name="qwen/qwen3.8-27b",
    temperature=0
)
custom_judge = GroqJudge(model=groq_llm)

# २. खऱ्या कंपनीसारखी DeepEval Test Case
def test_rag_with_deepeval():
    # कंपनीचा खरा डेटा (Retrieval Context)
    retrieval_context = [
        "Velocity Tech provides 15 paid leaves per year and 5 Lakhs medical insurance."
    ]
    
    # समजा आपल्या चॅटबॉटने दिलेले उत्तर (Actual Output)
    actual_output = "You get 15 paid leaves annually along with 5 Lakhs medical coverage."
    
    # DeepEval टेस्ट केस तयार करणे
    test_case = LLMTestCase(
        input="What are the leave and insurance benefits?",
        actual_output=actual_output,
        retrieval_context=retrieval_context
    )
    
    # इंडस्ट्रीमधील २ महत्त्वाचे मेट्रिक्स (किमान 0.7 म्हणजे 70% अचूकता हवी)
    faithfulness = FaithfulnessMetric(threshold=0.7, model=custom_judge)
    relevancy = AnswerRelevancyMetric(threshold=0.7, model=custom_judge)
    
    # Pytest प्रमाणे Assertion चालवणे
    assert_test(test_case, [faithfulness, relevancy])
