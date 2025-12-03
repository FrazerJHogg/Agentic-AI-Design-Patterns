import os, getpass
import asyncio
import nest_asyncio
from typing import List
from dotenv import load_dotenv
import logging
from google.adk.agents import Agent as ADKAgent, LlmAgent
from google.adk.runners import Runner
from google.adk.tools import google_search
from google.adk.code_executors import BuiltInCodeExecutor
from google.genai import types

# Define veriables requested for Session setup and Agent execution
APP_NAME = "calcaulator"
USER_ID = "User1234"
SESSION_ID = "session_coee_exec_async"

# Agent Definition 
code_agent = LlmAgent(
    name="calculator_agent",
    model="gemini-2.0-flash",
    code_executor=BuiltInCodeExecutor(),
    instructions=""""You are a calculator agent. 
    When given a mathemematical experession, write python code to calculate the result.
    Return only the final numerical result as plain text, with markdown or code blocks
    """,
    description="Executed Python code to perform caluclations.",
)

# Agent Interaction (asyc)
async def call_agent_async(query):
    # Session and runner 
    session_service = InMemorySessionService()
    session = await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=SESSION_ID,
    )
    
    runner = Runner(agent=code_agent, app_name=APP_NAME, session_service=session_service)