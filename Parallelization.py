import os
import asyncio
from typing import Optional
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnableParallel, RunnablePassthrough
from dotenv import load_dotenv

# --- Configuration ---
load_dotenv()

try:
    llm: Optional[ChatOpenAI] = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
    print(f"Language model initialized: {llm.model_name}")
except Exception as e:
    print(f"Error initializing the language model: {e}")
    llm = None

# --- Define indepentent chains ---
# These three chains  represent distinct tasks that can be executed in parallel.

summarize_chain : Runnable = (
    ChatPromptTemplate.from_messages([
        ("system", "Summarize the following topic concisely:"),
        ("user", "{topic}")
    ]) 
    | llm 
    | StrOutputParser()
)

questions_chain : Runnable = (
    ChatPromptTemplate.from_messages([
        ("system", "Generate three interesting questions about the following topic:"),
        ("user", "{topic}")
    ]) 
    | llm 
    | StrOutputParser()
)

terms_chain : Runnable = (
    ChatPromptTemplate.from_messages([
        ("system", "Generate three terms related to the following topic:"),
        ("user", "{topic}")
    ]) 
    | llm 
    | StrOutputParser()
)

# --- Build the parallel chain + synthesis chain ---
# 1. Define the block of tasks to run them in parallel. the results of these along with the oringal
# topic, will be fed into the next step.

map_chain = RunnableParallel (
    {
        "summary": summarize_chain,
        "questions": questions_chain,
        "key_terms": terms_chain,
        "topic": RunnablePassthrough() # Pass the original topic though
    }
)

# 2. Define the synthesis prompt which will combine the parallel results.

synthesis_prompt = ChatPromptTemplate.from_messages([
    ("system", """ Bases on the following information:
    Summary: {summary}
    Related Questions: {questions}
    Key Terms: {key_terms}
    Sythesize a comprehensive answer."""),
    ("user", "Original topic:{topic}")
])

# 3. Construct the full chain by piping the parallel results directly into the synthesis prompt.
# followed byt the LLM and output parser.

full_parallel_chain = map_chain | synthesis_prompt | llm | StrOutputParser()

# --- Run the chain ---

async def run_parallel_example(topic: str) -> None:
    """Asynchronously invokes the parallel processing chain with a given topic.
    and prints the the synthesized result.
    Args:
        topic: The input topic to be processed by the LangChain chains.
    """

    if not llm:
        print("\n LLM not initialized. Can't run exmaample.")
        return
    print(f"\n --- Running Parallel Langchain exmample with topic: '{topic}' ---")
    try:
        # The input into 'ainvoke' is the single 'topic' string,
        # then passed to each runnable in the 'map_chain'
        response = await full_parallel_chain.ainvoke({"topic": topic})
        print("\n --- Final Response ---")
        print(response)
    except Exception as e:
        print(f"\n An error occurred during chain execution: {e}")
        return

# --- Example usage ---
if __name__ == "__main__":
    test_topic = "The history of space exploration."
    asyncio.run(run_parallel_example(test_topic))