import os
os.environ["HF_HOME"] = "E:\\AI_Testing_Practice\\hf_cache"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import pytest
from sentence_transformers import SentenceTransformer, util

# मोफत Local Embedding मॉडेल लोड करणे (कोणतीही API Key लागत नाही!)
model = SentenceTransformer("all-MiniLM-L6-v2")

# Cosine Similarity मोजणारे फंक्शन
def calculate_similarity(expected_text, actual_text):
    # दोन्ही वाक्यांचे Vectors (Embeddings) तयार करणे
    emb1 = model.encode(expected_text, convert_to_tensor=True)
    emb2 = model.encode(actual_text, convert_to_tensor=True)
    
    # गणितीय साम्य (0.0 ते 1.0 दरम्यान) मोजणे
    score = util.cos_sim(emb1, emb2).item()
    return round(score, 4)

# टेस्ट केस १: शब्द वेगळे पण अर्थ एकच (Positive Semantic Match)
def test_semantic_match_pass():
    expected = "Employees are allowed to work from home 2 days a week."
    # समजा AI ने वेगळ्या शब्दांत उत्तर दिले:
    actual_ai_output = "Staff members can do remote work twice weekly."
    
    similarity_score = calculate_similarity(expected, actual_ai_output)
    print(f"\n[Test 1 - Same Meaning] Similarity Score: {similarity_score} (Threshold: 0.70)")
    
    assert similarity_score >= 0.70, f"अर्थ जुळला नाही! Score: {similarity_score}"

# टेस्ट केस २: अर्थ पूर्णपणे वेगळा (Negative Semantic Mismatch)
def test_semantic_mismatch_fail_detection():
    expected = "Employees are allowed to work from home 2 days a week."
    # समजा AI ने चुकीचे उत्तर दिले:
    wrong_ai_output = "The cafeteria serves free lunch on Fridays."
    
    similarity_score = calculate_similarity(expected, wrong_ai_output)
    print(f"\n[Test 2 - Different Meaning] Similarity Score: {similarity_score} (Threshold: 0.70)")
    
    # येथे स्कोअर 0.70 पेक्षा कमी यायला हवा, तरच आपली टेस्ट बग पकडू शकते
    assert similarity_score < 0.70, "चूक पकडली गेली नाही!"
