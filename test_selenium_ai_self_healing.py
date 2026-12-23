import pytest
from lxml import html
from dotenv import load_dotenv, find_dotenv
from langchain_groq import ChatGroq

load_dotenv(find_dotenv(), override=True)

# १. जुना HTML (जेव्हा जुना XPath काम करत होता)
OLD_PAGE_HTML = """
<html>
  <body>
    <div class="login-box">
      <input id="username" type="text" placeholder="Enter Email" />
      <button id="btn-login-v1" class="primary-btn">Sign In</button>
    </div>
  </body>
</html>
"""

# २. नवीन HTML (डेव्हलपरने बटणाचा ID आणि Class बदलला आहे!)
NEW_PAGE_HTML = """
<html>
  <body>
    <div class="auth-container">
      <input id="user-email-input" type="text" placeholder="Enter Email" />
      <button id="submit-auth-2026" data-test="login-action" class="btn-modern">Sign In</button>
    </div>
  </body>
</html>
"""

# ३. AI Self-Healing Locator Engine (जेव्हा Selenium चा XPath तुटतो तेव्हा चालते)
def ai_heal_broken_xpath(broken_xpath: str, element_description: str, current_html: str) -> str:
    llm = ChatGroq(model_name="qwen/qwen3.8-27b", temperature=0.0)
    prompt = f"""
    You are a Selenium Automation Self-Healing Engine.
    The old XPath '{broken_xpath}' for element '{element_description}' broke because the webpage HTML changed.
    Analyze the new HTML below and return ONLY the new valid XPath for the same element.
    Do NOT include markdown, quotes, or any explanation. Reply ONLY with the XPath string starting with //.
    
    New HTML:
    {current_html}
    """
    healed_xpath = llm.invoke(prompt).content.strip()
    # जर चुकून बॅकटिक्स आले तर स्वच्छ करणे
    healed_xpath = healed_xpath.replace("`", "").strip()
    return healed_xpath

# ४. Smart Selenium-Style Finder Function (Try Old XPath -> If Broken -> AI Heal)
def smart_find_element(page_html: str, primary_xpath: str, element_desc: str):
    tree = html.fromstring(page_html)
    elements = tree.xpath(primary_xpath)
    
    if len(elements) > 0:
        print(f"नेहमीच्या XPath ने एलिमेंट सापडला: {primary_xpath}")
        return elements[0], primary_xpath, False
    else:
        print(f"\n[WARNING] जुना XPath तुटला: {primary_xpath} -> AI Self-Healing सुरू होत आहे...")
        new_xpath = ai_heal_broken_xpath(primary_xpath, element_desc, page_html)
        print(f"[AI HEALED] AI ने शोधलेला नवीन XPath: {new_xpath}")
        healed_elements = tree.xpath(new_xpath)
        assert len(healed_elements) > 0, f"AI ने दिलेला नवीन XPath सुद्धा काम करत नाही: {new_xpath}"
        return healed_elements[0], new_xpath, True

# ५. Automated Test Case: Broken XPath Recovery
def test_selenium_self_healing_on_ui_change():
    old_xpath = "//button[@id='btn-login-v1']"
    
    # नवीन बदललेल्या HTML पेजवर जुन्या XPath ने 'Sign In' बटण शोधणे
    element, final_xpath, was_healed = smart_find_element(
        page_html=NEW_PAGE_HTML,
        primary_xpath=old_xpath,
        element_desc="Sign In Login Button"
    )
    
    print(f"सापडलेल्या बटणाचा मजकूर (Text): {element.text_content()}")
    
    assert was_healed is True, "Self-Healing ट्रिगर व्हायला हवे होते!"
    assert element.text_content().strip() == "Sign In"
    assert "submit-auth-2026" in final_xpath or "Sign In" in final_xpath
