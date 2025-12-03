from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableBranch
from dotenv import load_dotenv

load_dotenv()

# --- Configuration ---
try:
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    print(f"Lanage model initialized: {llm.model}")
except Exception as e:
    print(f"Error initializing the language model: {e}")
    llm = None

#--- Define Simulated Sub-Agents handlers (equivalant to ADK sub_agents) --- 
def booking_handler(request: str) -> str:
    """Simlates the Booking Agent handling a request."""
    print("\n--- DELEGATING TO BOOKING HANDLER ---")
    return f"Booking Handler processed request: '{request}. Result: Simulated booking action."

def info_handler(request: str) -> str:
    """Simlates the Info Agent handling a request."""
    print("\n--- DELEGATING TO INFO HANDLER ---")
    return f"Info Handler processed request: '{request}. Result: Simulated information retrieval."

def unclear_handler(request: str) -> str:
    """Heandles requests that couldn't be delegated"""
    print("\n--- HANDLING UNCLEAR REQUEST ---")
    return f"Coordinator could not delegate request: '{request}. Result: Please clarify"

#--- Define Coordinator Router Chain (equivalent to ADK coordinator's instructions) --- 
# This chain decides which handlers to delegate to

coordinator_router_prompt = ChatPromptTemplate.from_messages([
    ("system", """Analyze the user's request and determine which specialist handler should process it.
    - If the request is related to booking flights or hotels, output 'booker'
    - For all other questions about countries, output 'info'
    - If the request is unclear or doesn't fit either category, output, 'unclear')])
    - ONLY output one word: 'booker, 'info', or 'unclear'."""),
    ("user", "{request}")
])

if llm:
    coordinator_router_chain = coordinator_router_prompt | llm | StrOutputParser()

    # --- Define the Delegation Logic (equivalent to ADK's Auto-FLow based on sub_agents)
    # Use RunnableBranch to route based on the router chain's output. 
    # Define the branches of the RunnableBranch 

    branches = {
        "booker" : RunnablePassthrough.assign(output=lambda x: booking_handler(x['request']['request'])),
        "info" : RunnablePassthrough.assign(output=lambda x: info_handler(x['request']['request'])),
        "unclear" : RunnablePassthrough.assign(output=lambda x: unclear_handler(x['request']['request']))
    }

    # Create the RunnableBranch. It takes the output of the router chain and routes the otingal input ('request') to the corresponding handler. 
    delegation_branch = RunnableBranch(
        (lambda x: x['decision'].strip() == 'booker', branches["booker"]), # Added .strip()
        (lambda x: x['decision'].strip() == 'info', branches["info"]), # Added .strip()
        branches["unclear"] # Default branch for 'unclear' or any other output

    )

    # Combined the router chain and the delegation branch into a single runnable 
    # The routers chain's outpoint ('decision') is passed along with the original input ('request') to the delegation branch.

    coorinator_agent = {
        "decision": coordinator_router_chain, 
        "request": RunnablePassthrough ()
    } | delegation_branch | (lambda x: x['output']) # Extract the final output 


    # --- Example usage 
def main ():
    if not llm:
        print("\n Skipping execution due to the LLM initialization failure.")
        return
    
    print("\n --- Running with a booking request ---")
    request_a = "Book me a flight to London."
    result_a = coorinator_agent.invoke({"request": request_a})
    print (f"Final Result A: {result_a}")

    print("\n --- Running with a info request ---")
    request_b = "What is the capital of Italy?"
    result_b = coorinator_agent.invoke({"request": request_b})
    print (f"Final Result B: {result_b}")

    print("\n --- Running with a unclear request ---")
    request_c = "Tell me about quantum physics."
    result_c = coorinator_agent.invoke({"request": request_c})
    print (f"Final Result C: {result_c}")

if __name__ == "__main__":
    main()