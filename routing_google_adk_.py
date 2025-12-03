import warnings
import logging
import os
import uuid 
from typing import Dict, Any, Optional 
from dotenv import load_dotenv
import os

from google.adk.agents import Agent 
from google.adk.runners import InMemoryRunner 
from google.adk.tools import FunctionTool 
from google.genai import types 
from google.adk.events import Event

# Load environment variables from .env file
load_dotenv()

# Completely suppress all warnings to keep terminal clean
warnings.simplefilter("ignore")
warnings.filterwarnings("ignore", category=ResourceWarning)
os.environ["PYTHONWARNINGS"] = "ignore"

# Configure logging to critical only for noisy libraries
for logger_name in ["aiohttp", "google.genai", "google_genai", "google_genai.types", "google.adk", "asyncio", "grpc", "urllib3"]:
    logging.getLogger(logger_name).setLevel(logging.CRITICAL)

# --- Define Tool Functions --- 
# These functions similate the actions of the specialist agents.

def booking_handler(request: str) -> str:
    """Handles booking request for flights for a booking. 
    Args:
        request: The user's request for a booking. 
    Returns:
        A confirmation message that the booking was handled.
    """

    print("--- Booking Handler Called ---")
    return f"Booking action for '{request}' has been simulated."

def info_handler(request: str) -> str:
    """Handles general informational requests. 
    Args:
        request: The user's question. 
    Returns:
        A message indicating the informational request was handled.
    """

    print("--- Info Handler Called ---")
    return f"Informational request for '{request}'. Result: Simulated Information retrieval"

def unclear_handler(request: str) -> str:
    """Handles requests that cannot be delegated."""
    return f"Coordinator could not delegate request: '{request}. Please clarify."

# --- Create tools from Functions ---

booking_tool = FunctionTool(booking_handler)
info_tool = FunctionTool(info_handler)

# Define specialised sub-agents equipped with their respective tools 
booking_agent = Agent (
    name ="Booker",
    model="gemini-2.0-flash",
    description="A specialised agent that handles all flight and hotel booking requests by calling the booking tool.",
    tools=[booking_tool]
)

info_agent = Agent (
    name ="Info",
    model="gemini-2.0-flash",
    description="A specialised agent that handles provides general information",
    tools=[info_tool]
)

sub_agents = [booking_agent, info_agent]

# Define the parent agent with explicit delegation instructions
coordinator = Agent (
    name ="Coordinator",
    model="gemini-2.0-flash",
    instruction=(
        "You are the main coordinator. Your only task is to analyse incoming user requests "
        "and delegate them to the appropriate specialist agent. Do not try to answer them directly.\n"
        "- For any requests related to booking flight or hotels, delegate to the 'Booker' agent.\n"
        "- For all other general information questions, delegate to the 'Info' Agent."),
    description="A coordinator that routes user requests to the correct specialist agent",
    sub_agents=sub_agents  # Add sub_agents here to enable delegation
)

# The presence of sub_agents enables LLM-driven delegation (Auto-flow) by default
# Note: sub_agents are now passed directly to the Coordinator constructor above


# --- Execution logic --- 

async def run_coordinator(runner: InMemoryRunner, request: str):
    """ Runs the coordinator agent with a given request and delegates."""
    print(f"\n --- Running coordinator with request:'{request}' ---")
    final_result = ""
    try:
        user_id = "user_123"
        session_id = str(uuid.uuid4())
        await runner.session_service.create_session(app_name=runner.app_name, user_id=user_id, session_id=session_id)
        
        # Use run_async to keep execution in the same event loop
        async         for event in runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=types.Content(
                role='user',
                parts=[types.Part(text=request)]
            ),
        ):
            if event.is_final_response() and event.content:
                # Check if the content has parts and try to extract text safely
                # We check parts first to avoid accessing .text on mixed content which triggers warnings
                if event.content.parts:
                     # Filter for text parts only
                    text_parts = [part.text for part in event.content.parts if part.text]
                    final_result = "".join(text_parts)
                elif hasattr(event.content, 'text') and event.content.text:
                    final_result = event.content.text
                
                #Assuming the loop should break after the final response
                break
        print(f"Coordinator Final Response: {final_result}")
        return final_result
    except Exception as e:
        print (f"An error occurred while processing your request: {e}")
        return f"An error occurred while processing your request: {e}"

async def main():
    """Main function to run the ADK example."""
    print("--- Google ADK routing example (ADK Agent-Flow style) ---")
    print("Note: this requires Google ADK installed and authenticated.")
    
    # Use explicit app_name to match implied agent path or just silence the warning if we don't care about persistence structure matching
    # Also use async context manager to ensure proper cleanup of sessions
    async with InMemoryRunner(coordinator, app_name="agents") as runner:
        #Example Usage

        try:
            result_a = await run_coordinator(runner, "Book me a hotel in Paris.")  
            print(f"Final Output A: {result_a}")          
            await asyncio.sleep(2) # Avoid rate limits

            result_b = await run_coordinator(runner, "What is the highest mountain in the world?")  
            print(f"Final Output B: {result_b}")          
            await asyncio.sleep(2) # Avoid rate limits

            result_c = await run_coordinator(runner, "Tell me a random fact")  
            print(f"Final Output C: {result_c}")          
            await asyncio.sleep(2) # Avoid rate limits

            result_d = await run_coordinator(runner, "Book me flights to Tokyo next month")  
            print(f"Final Output D: {result_d}")          
            await asyncio.sleep(2) # Avoid rate limits
        finally:
            # Explicitly close any lingering sessions if possible, though the context manager should handle it.
            # The warnings suggest some underlying client sessions in genai might not be closing fast enough.
            # Giving a small buffer can sometimes help let background tasks finish.
            await asyncio.sleep(0.5)          

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())