import os
from tabnanny import verbose
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process
from langchain_google_genai import ChatGoogleGenerativeAI

def setup_environment():
    """Loads environment variables and checks for the required API key."""
    load_dotenv()
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY not found. Please set it in your . env file.")

def main():
    """Initialises and runs the AI Crew for content creation using the latest Gemini model."""
    setup_environment()
    
    # Define the language model to use 
    llm = ChatGoogleGenerativeAI(model="gemini-3-flash-2.5")
    
    # Define Agents with specfic roles and goals
    researcher = Agent( 
        role='Senior Research Analyst',
        goal ='Find and summarise the latest trends in AI',
        backstory="""You are an experiences research analyis with a knack for
        identifying key trends and synthesizing information.""",
        verbose=True,
        allow_delegation=False
    )

    writer = Agent(
        role='Technical Content Writer',
        goal='Write a clear and engaging blog post based on research findings',
        backstory="""You are a skilled writer who can translate complex technical
        topics into accessible content.""",
        verbose=True,
        allow_delegation=False
    )

    # Define Tasks for the Agent
    research_task = Task(
        description= """Research the top 3 emerging trends in Artifical Intelligence in 
        2024-2025. Focus on practical applications and potential impact.""",
        expected_output= """A details summary of the top 3 AI trends including 
        key points and sources.""",
        agent=researcher
    )

    writing_task = Task(
        description="""Write a 500-word blog post based on the research findings.
        The post should be engaging and east for a general audience to understand.""",
        expected_output="""A complete 500-word blog post about the latest AI trends.""",
        agent=writer,
        context=[research_task]
    )

    #Create the Crew
    blog_creation_crew = Crew(
        agents=[researcher, writer],
        tasks=[research_task, writing_task],
        process=Process.sequential,
        llm=llm,
        verbose=True  # Enable detailed crew execution logs
    )

    # Execute the Crew
    print (f"=" * 60)
    print(f"\nRunning the blog creation crew with Gemini 3 Flash 2.5.")
    print (f"\n" + "=" * 60)

    try: 
        result = blog_creation_crew.kickoff()
        print (f"\n" + "=" * 60)
        print ("## Crew final output ##")
        print (result)
    except Exception as e:
        print (f"\nAn unexpected error occured: {e}")

if __name__ == "__main__":
    main()



