import os, getpass
import asyncio
from langchain_core import output_parsers
import nest_asyncio
from typing import List
from dotenv import load_dotenv
import logging
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool as LangchainTool
from langchain.agents import create_tool_calling_agent, AgentExecutor

# -- Configuration -- 
load_dotenv()

try:
    # A model with function / calling capabilities is required
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)
    print(f"✅ Language model initialized: {llm.model}")
except Exception as e:
    print(f"❌ Error initializing the language model: {e}")
    llm = None

# -- Define Tools -- 
@LangchainTool
def search_information(query: str) -> str:
    """
    Provides factual information on a given topic. Use this tool to 
    find answer to phrases like 'Capital of France' or 'Weather in London'.
    """
    print(f'\n🛠️ ---Tool Called: search_information with query:{query}')

    # Simulate a search tool with dictionary of predefined results.
    # Keys must be lowercase to match query.lower() lookup
    simulated_results = {
        "weather in london": "It's currently cloudy with a temperature of 15°C.",
        "capital of france": "Paris is the capital of France.",
        "population of earth": "Approximately 8 billion people live on Earth.",
        "highest mountain in the world": "Mount Everest is the highest mountain in the world.",
        "deepest part of the ocean": "The Mariana Trench is the deepest part of the ocean.",
        "default": f'Simulated search result for {query}: No specific information found, but the topic seems interesting.'
    }

    result = simulated_results.get(query.lower(), simulated_results["default"])
    print(f'--- Tool Result: {result} ---')
    return result

tools = [search_information]

# --- Create a Tooling-calling agent ---

if llm:
    # This prompt template requires an 'agent_scratchpad' placeholder for the agents internal steps.
    agent_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant."),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}")
    ])

    # Create the agent with the tooling-calling capabilities
    agent = create_tool_calling_agent(llm, tools, agent_prompt)

    # AgentExecutor is the runtime that invokes the agent and tools.
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

async def run_agent_with_tool(query: str) -> dict:
    """Invokes the agent executor with a query and returns the result"""
    try:
        response = await agent_executor.ainvoke({"input": query})
        return {"query": query, "output": response["output"], "error": None}
    except Exception as e:
        return {"query": query, "output": None, "error": str(e)}

async def main():
    """Runs all the agent queries concurrently, then prints results in order"""
    queries = [
        "what is the capital of France?",
        "what is the population of Earth?",
        "what is the highest mountain in the world?",
        "what is the deepest part of the ocean?",
        "Tell me something about dogs."
    ]
    
    # Run all tasks in parallel - gather preserves order of results
    tasks = [run_agent_with_tool(q) for q in queries]
    results = await asyncio.gather(*tasks)
    
    # Print results in original order after all complete
    print("\n" + "="*50)
    print("📋 FINAL RESULTS (in order)")
    print("="*50)
    for result in results:
        print(f"\n🏃‍♂️ Query: '{result['query']}'")
        if result["error"]:
            print(f"⛔️ Error: {result['error']}")
        else:
            print(f"✅ Response: {result['output']}")

nest_asyncio.apply()
asyncio.run(main())