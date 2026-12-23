import time
import pytest
import os
from groq import Groq
from deepeval import assert_test
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric
from deepeval.models.base_model import DeepEvalBaseLLM
from langchain_groq import ChatGroq
from dotenv import load_dotenv

# .env फाईलमधून सर्व Keys लोड करणे
load_dotenv()

# आता कोडमध्ये कुठेही Key न टाकता ती आपोआप वापरली जाईल:
API_KEY = os.getenv("GROQ_API_KEY")


# १. चॅटबॉटसाठी Groq Client
client = Groq(api_key=API_KEY)

# २. DeepEval साठी Custom Groq Judge
class GroqJudge(DeepEvalBaseLLM):
    def __init__(self, model):
        self.model = model
    def load_model(self):
        return self.model
    def generate(self, prompt: str) -> str:
        time.sleep(2)  # Free API Rate Limit टाळण्यासाठी छोटा पॉज
        return self.model.invoke(prompt).content
    async def a_generate(self, prompt: str) -> str:
        time.sleep(2)
        res = await self.model.ainvoke(prompt)
        return res.content
    def get_model_name(self):
        return "Groq-Qwen-Judge"

groq_llm = ChatGroq(api_key=API_KEY, model_name="qwen/qwen3.8-27b", temperature=0)
custom_judge = GroqJudge(model=groq_llm)

# ३. मोठा पॅराग्राफ (Enterprise Policy)
enterprise_policy = """
Apex Global Tech - Employee Handbook 2026:
1. Working Hours & Leave: Standard working hours are 9:30 AM to 6:30 PM, Monday to Friday. Employees receive 18 Paid Leaves and 6 Sick Leaves annually. Unused paid leaves up to 10 days can be carried forward to the next year.
2. Hybrid Work Policy: Employees are allowed Work From Home (WFH) up to 2 days a week with manager approval. Core office days are Tuesday and Thursday.
3. Reimbursements & Benefits: Internet reimbursement is capped at ₹1,500 per month upon submitting valid bills. Medical insurance covers the employee, spouse, and up to 2 children for ₹6,00,000 per annum.
4. IT & Security: Company laptops must use VPN when working remotely. USB drives are strictly blocked on all corporate laptops. Password rotation is mandatory every 90 days.
5. Notice Period: The standard notice period for confirmed employees is 60 days, while for probationers it is 15 days. Buyout options are subject to HR and Project Manager approval.
"""

def hr_chatbot(question):
    prompt = f"""
    Answer strictly using ONLY the policy below. 
    If not mentioned in the policy, reply strictly: 'Not mentioned in policy'.
    Policy: {enterprise_policy}
    Question: {question}
    """
    response = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model="qwen/qwen3.8-27b",
        temperature=0.0
    )
    return response.choices[0].message.content.strip()

# ४. १० प्रश्नांचा डेटासेट (Pytest Parametrize - अगदी Data-Driven Framework सारखा)
questions_list = [
    "What are the standard working hours?",
    "How many total sick leaves do employees get per year?",
    "Which days are mandatory core office days?",
    "What is the monthly limit for internet reimbursement?",
    "How many family members are covered under medical insurance?",
    "Are USB drives allowed on company laptops?",
    "What is the notice period for an employee on probation?",
    "Does the company provide free cab pickup and drop?",
    "What is the annual Diwali bonus percentage?",
    "Can I work from a foreign country for 3 months?"
]

@pytest.mark.parametrize("question", questions_list)
def test_10_questions_deepeval(question):
    actual_output = hr_chatbot(question)
    print(f"\nप्रश्न: {question}\nAI उत्तर: {actual_output}")
    
    test_case = LLMTestCase(
        input=question,
        actual_output=actual_output,
        retrieval_context=[enterprise_policy]
    )
    
    faithfulness = FaithfulnessMetric(threshold=0.7, model=custom_judge)
    relevancy = AnswerRelevancyMetric(threshold=0.7, model=custom_judge)
    
    assert_test(test_case, [faithfulness, relevancy])
