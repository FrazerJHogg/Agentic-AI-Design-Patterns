import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process
from langchain_openai import ChatOpenAI

# Load environment variables
load_dotenv()

# 1. Explictly define the language model for clarity
llm = ChatOpenAI(model="gpt-4-turbo")

# 2. Define a clear and focused Agent
planner_writter_agent = Agent (
    role = 'Article Planner and writter',
    goal = 'Plan and then write a concise, engaging summary on a specific topic.',
    backstory = """ You are an expert technical writer and content strategist.
    Your strength lies in creating a clear, actionable plan before writing,
    ensuring all the final summary is both informative and easy to digest.""",
    verbose = True,
    allow_delegation = False,
    llm = llm # Assign the specific llm to the agent
)

# 3. Define a task with a more structured and specifc expected output topic

topic = "The importance of reinforcement learning in AI"

high_level_task = Task (
    description= (
        f"1. Create a bullet-point plan for a summary on the topic: '{topic}'.\n"
        f"2. Write the summary based on your plan, keeping it around 200 words"
    ),
    expected_output = (
        "A final report containing two distinct sections:\n\n"
        " ### Plan\n"
        " - A bullets list outlining the main points of the summary. \"\n\n"
        " ### Summary\n"
        " - A concise and well structure summary of the topic."
    ),
    agent = planner_writter_agent
)

# 4. Define a Crew to execute the task
crew = Crew (
    agents = [planner_writter_agent],
    tasks = [high_level_task],
    process = Process.sequential
)

# 5. Execute the task
print ("## Running the planning and writing task")
result = crew.kickoff()
print("\n\n---\n## Task Result ##\n---")
print(result)