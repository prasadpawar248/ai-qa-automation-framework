import os
from dotenv import load_dotenv
from groq import Groq

# तुमची Groq API Key येथे पेस्ट करा
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# तुमच्या अकाउंटवर उपलब्ध असलेले पहिले सक्रिय (Active) मॉडेल आपोआप शोधणे
def get_available_model():
    models = client.models.list()
    for m in models.data:
        # ऑडिओ (whisper) सोडून टेक्स्ट मॉडेल निवडा
        if "whisper" not in m.id.lower() and "guard" not in m.id.lower():
            return m.id
    return "llama3-8b-8192"

ACTIVE_MODEL = get_available_model()

def ask_ai(prompt):
    response = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model=ACTIVE_MODEL,
        temperature=0.0
    )
    return response.choices[0].message.content

# पहिली Automated AI Test Case
def test_capital_city():
    print(f"\nवापरलेले मॉडेल: {ACTIVE_MODEL}")
    prompt = "What is the capital of India? Reply with only the city name, no extra words."
    ai_response = ask_ai(prompt)
    print(f"AI ने दिलेले उत्तर: {ai_response}")
    
    assert "Delhi" in ai_response
