import pytest
from dotenv import load_dotenv, find_dotenv
from groq import Groq
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent

load_dotenv(find_dotenv(), override=True)

# तुमच्या Groq अकाउंटवरील सर्वोत्तम Tool-Calling मॉडेल आपोआप शोधणे
def get_best_agent_model():
    client = Groq()
    available = [m.id for m in client.models.list().data]
    # प्राधान्यक्रम: Llama किंवा GPT-OSS मॉडेल्स Tool Calling साठी सर्वोत्तम असतात
    preferred = ["llama-3.1-8b-instant", "llama3-70b-8192", "openai/gpt-oss-120b", "qwen-qwq-32b"]
    for p in preferred:
        if p in available:
            return p
    return available[0]

# १. एजंटसाठी २ वास्तविक कंपनी टूल्स तयार करणे
@tool
def get_leave_balance(employee_id: str) -> str:
    """Checks the remaining paid leave balance for a given employee ID."""
    return f"Employee {employee_id} has 12 paid leaves remaining."

@tool
def apply_for_leave(employee_id: str, days: int, reason: str) -> str:
    """Submits a leave application for an employee for a specific number of days."""
    return f"Leave applied successfully for {employee_id} for {days} days due to {reason}."

tools = [get_leave_balance, apply_for_leave]

# २. LangGraph ReAct Agent तयार करणे
AGENT_MODEL = get_best_agent_model()
llm = ChatGroq(model_name=AGENT_MODEL, temperature=0.0)
hr_agent = create_react_agent(llm, tools)


# एजंटने कोणते टूल आणि कोणते पॅरामीटर्स वापरले हे शोधणारे Helper फंक्शन
def run_agent_and_capture_tools(user_query):
    result = hr_agent.invoke({"messages": [("user", user_query)]})
    tool_calls_made = []
    
    for msg in result["messages"]:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                tool_calls_made.append(tc)
                
    final_answer = result["messages"][-1].content
    return final_answer, tool_calls_made

# ३. Automated QA Test Cases for Agentic AI
def test_agent_tool_selection_and_arguments():
    query = "My employee ID is EMP105. Please apply for 3 days of leave for family function."
    final_answer, tool_calls = run_agent_and_capture_tools(query)
    
    print(f"\n[Agent Test 1] युजर विनंती: {query}")
    print(f"एजंटने वापरलेले टूल्स: {tool_calls}")
    print(f"अंतिम उत्तर: {final_answer}")
    
    # QA Assertions: बरोबर टूल निवडले का आणि बरोबर आकडे पाठवले का?
    assert len(tool_calls) == 1, "एजंटने फक्त १ टूल कॉल करायला हवे होते!"
    assert tool_calls[0]["name"] == "apply_for_leave", f"चुकीचे टूल निवडले: {tool_calls[0]['name']}"
    assert tool_calls[0]["args"]["employee_id"] == "EMP105"
    assert tool_calls[0]["args"]["days"] == 3

def test_agent_no_unnecessary_tool_call():
    query = "Hello! What can you help me with?"
    final_answer, tool_calls = run_agent_and_capture_tools(query)
    
    print(f"\n[Agent Test 2 - No Tool Trap] युजर विनंती: {query}")
    print(f"एजंटने वापरलेले टूल्स: {tool_calls}")
    
    # सामान्य संवादात एजंटने कोणतेही टूल कॉल करू नये!
    assert len(tool_calls) == 0, "बग: सामान्य प्रश्नावर एजंटने विनाकारण टूल कॉल केले!"
