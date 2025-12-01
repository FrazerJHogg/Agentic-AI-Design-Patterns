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
    print(f"✅ Language model initialized: {llm.model_name}")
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
    print(f'\m 🛠️ ---Tool Called: search_information with query:{query}')

    # Simulate a search tool with dictionary of predefined results.
    results.simulated_results = {
        "Weather in London": "It's currently cloudy with a temperature of 15°C.",
        "Capital of France": "Paris is the capital of France.",
        "Population of earth": "Approximately 8 billion people live on Earth.",
        "Highest mountain in the world": "Mount Everest is the highest mountain in the world.",
        "Deepest part of the ocean": "The Mariana Trench is the deepest part of the ocean.",
        "Default": f'Simulated search result for {query}: No specific information found, but the topic seems interesting.'
    }

    result = simulated_results.get(query.lower(), simulated_results["Default"])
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

    # AgentExecutor is the runtine that invokes the agent and tools.
    # The tools argument is not needed here as they are already bound to the agent.
    agent_executor = AgentExecutor(agent=agent, verbose=True)

async def run_agent_with_tool(input: str) -> str:
    """Invokes the agentexecutor with a query and print the fianl response"""
    print(f"\n --- 🏃‍♂️ Running agent with query: '{query}' ---")
    try:
        result = await agent_executor.ainvoke({"input": query})
        print(f"\n --- ✅ Final Response ---")
        print(response["output"])
    except Exception as e:
        print(f"\n ⛔️An error occured during execution: {e}")

async def main():
    """ Runs all the agent queries concurrently"""
    tasks = [run_agent_with_tool("what is the capital of France?"), 
    run_agent_with_tool("what is the population of Earth?"), 
    run_agent_with_tool("what is the highest mountain in the world?"),
    run_agent_with_tool("what is the deepest part of the ocean?"),
    run_agent_with_tool("Tell me something about dogs.")]

    await asyncio.gather(*tasks)

nest_asyncio.apply()
asyncio.run(main())