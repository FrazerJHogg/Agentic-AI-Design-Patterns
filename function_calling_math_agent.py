import os, getpass
import asyncio
import nest_asyncio
from dotenv import load_dotenv
from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.code_executors import BuiltInCodeExecutor
from google.genai import types

# Load environment variables from .env file
load_dotenv()

# Ensure GOOGLE_API_KEY is set (ADK reads it from environment automatically)
if not os.getenv("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = getpass.getpass("Enter your Google API Key: ")

# Define veriables requested for Session setup and Agent execution
APP_NAME = "calcaulator"
USER_ID = "User1234"
SESSION_ID = "session_coee_exec_async"

# Agent Definition 
code_agent = LlmAgent(
    name="calculator_agent",
    model="gemini-2.0-flash",
    code_executor=BuiltInCodeExecutor(),
    instruction="""You are a calculator agent. 
    When given a mathemematical experession, write python code to calculate the result.
    Return only the final numerical result as plain text, with markdown or code blocks
    """,
    description="Executed Python code to perform caluclations.",
)

# Agent Interaction (async)
async def call_agent_async(query):
    
    # Session and runner 
    session_service = InMemorySessionService()
    session = await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=SESSION_ID,
    )
    
    runner = Runner(agent=code_agent, app_name=APP_NAME, session_service=session_service)
    content = types.Content(role="user", parts=[types.Part(text=query)])
    print(f"\n --- Running agent with query: '{query}' ---")
    final_response = "No final text response captured."
    try:
        # Use run_async to execute the agent
        async for event in runner.run_async(user_id=USER_ID, session_id=SESSION_ID, new_message=content):
            # Check if event has content with parts
            if hasattr(event, 'content') and event.content and hasattr(event.content, 'parts'):
                for part in event.content.parts:
                    if hasattr(part, 'executable_code') and part.executable_code:
                        # Access the actual code string
                        code = part.executable_code.code if hasattr(part.executable_code, 'code') else part.executable_code
                        print(f" Debug: Agent Generated code:\n```Python\n{code}\n```")
                    elif hasattr(part, 'code_execution_result') and part.code_execution_result:
                        # Access outcome and output correctly
                        result = part.code_execution_result
                        outcome = result.outcome if hasattr(result, 'outcome') else 'N/A'
                        output = result.output if hasattr(result, 'output') else result
                        print(f" Debug: Agent code execution result:\nOutcome: {outcome}\nOutput: {output}")
                    elif hasattr(part, 'text') and part.text and not part.text.isspace():
                        print(f" Text: '{part.text.strip()}'")
                
                # Collect final text response
                text_parts = [part.text for part in event.content.parts if hasattr(part, 'text') and part.text]
                if text_parts:
                    final_result = "".join(text_parts)
                    print(f"==> Final Agent Response: {final_result}")
    except Exception as e:
        print(f" An error occurred during agent execution: {e}")
    print("-" * 30)

# Main async function to run the example 
async def main():
    await call_agent_async("Calculate the value of (5 +7 ) * 3")
    await call_agent_async("What is 10 factorial?")

# Execute the main async function
if __name__ == "__main__":
    try:
        nest_asyncio.apply()
        asyncio.run(main())
    except Exception as e:
        # Handle specfic error when running asyncio.run in an already running loop
        if "Cannot be called from a running event loop" in str(e):
            print("\n Running in an existing event loop.")
            print("please run 'await main()' in a notebook cell instead.")
            # If in an interactive environment like notebook, you might need to run await main()
        else:
            raise e # Re-riase other runtime errors