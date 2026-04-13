import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_community.tools import DuckDuckGoSearchResults
from langchain_core.tools import tool
from langchain_classic import hub 
from langchain_classic.agents import AgentExecutor, create_react_agent
# ----------------------------------

load_dotenv()

# ---  FINANCIAL TOOL ---
@tool
def calculate_stock_investment(symbol: str, current_price: float, shares: int) -> str:
    """
    Calculates the total investment cost for a specific number of shares at a given price.
    Use this to provide financial summaries for stock purchase queries.
    """
    total_cost = current_price * shares
    return (
        f"Investment Analysis for {symbol.upper()}:\n"
        f"- Quantity: {shares} shares\n"
        f"- Unit Price: ${current_price:.2f}\n"
        f"- Total Investment Required: ${total_cost:.2f}"
    )

# 1. Setup Tools
search_tool = DuckDuckGoSearchResults()
tools = [search_tool, calculate_stock_investment]

# 2. Setup LLM 
llm = ChatOpenAI(
    model="meta-llama/llama-3.1-8b-instruct:free", 
    openai_api_key=os.getenv("OPENROUTER_API_KEY"), 
    base_url="https://openrouter.ai/api/v1",
    temperature=0, # Keep it at 0 for consistent tool calling
    default_headers={
        "HTTP-Referer": "http://localhost:3000", 
        "X-Title": "Agentic AI Portfolio" 
    }
)

# 3. Pull the Prompt 
prompt = hub.pull("hwchase17/react")

# 4. Construct the Agent
agent = create_react_agent(
    llm=llm,
    tools=tools,
    prompt=prompt
)

# 5. Wrap with AgentExecutor
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors="Please follow the ReAct format. Output EITHER an Action OR a Final Answer. If you have the answer, use 'Final Answer:'"
)

# 6. Run the Agent
query = "Search for the current live stock price of Zomato I want to buy 15 shares, calculate the total cost for me."
response = agent_executor.invoke({'input': query})

print("\n--- FINAL OUTPUT ---")
print(response['output'])