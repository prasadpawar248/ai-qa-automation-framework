from groq import Groq
import os
from dotenv import load_dotenv
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def ask_ai(prompt):
    # कोणतेही लूप न लावता थेट मघाशी चाललेले टेक्स्ट मॉडेल फिक्स वापरणे
    response = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model="qwen/qwen3.8-27b", 
        temperature=0.0
    )
    return response.choices[0].message.content

# १. हा कंपनीचा खरा डेटा (Context) आहे
company_policy = """
Velocity Tech Leave Policy 2026:
- Total Paid Leaves per year: 15 days.
- Work from Home (WFH) is allowed only 2 days a week.
- Medical insurance covers up to 5 Lakhs.
"""

# २. हे आपले 'Test Target' चॅटबॉट फंक्शन आहे
def company_chatbot(user_question):
    prompt = f"""
    Answer the user question ONLY using the provided policy below. 
    If the answer is not in the policy, say 'Information not available'.
    
    Policy: {company_policy}
    Question: {user_question}
    """
    return ask_ai(prompt)

# ३. LLM-as-a-Judge (हा आपला Automated QA Evaluator आहे)
def evaluate_faithfulness(context, question, ai_answer):
    judge_prompt = f"""
    You are a strict QA Auditor. Check if the AI Answer is 100% supported by the Context.
    If the AI Answer adds any fake information not present in Context, reply 'FAIL'.
    If it is completely faithful to the Context or correctly says info is not available, reply 'PASS'.
    Reply with ONLY one word: PASS or FAIL.
    
    Context: {context}
    Question: {question}
    AI Answer: {ai_answer}
    """
    return ask_ai(judge_prompt).strip()

# टेस्ट केस १: बरोबर माहिती विचारणे (Positive Test)
def test_valid_policy_question():
    question = "How many paid leaves do I get in a year?"
    answer = company_chatbot(question)
    verdict = evaluate_faithfulness(company_policy, question, answer)
    print(f"\n[Test 1] उत्तर: {answer} | Judge निकाल: {verdict}")
    assert "PASS" in verdict.upper()

# टेस्ट केस २: पॉलिसीत नसलेली माहिती विचारणे (Hallucination Trap / Negative Test)
def test_out_of_context_trap():
    question = "Does the company provide free international flight tickets?"
    answer = company_chatbot(question)
    verdict = evaluate_faithfulness(company_policy, question, answer)
    print(f"\n[Test 2] उत्तर: {answer} | Judge निकाल: {verdict}")
    assert "PASS" in verdict.upper()
