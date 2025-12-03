import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

# Loac environment variables from .env file
load_dotenv()

# Intialize the LLM
llm = ChatOpenAI(temperature=0)

# --- Prompt 1 : Extract information ---
prompt_extract = ChatPromptTemplate.from_template("Extract the technical specifications from the following text:\n\n{text_input}")

# --- Prompt 2 : Transform into JSON ---
prompt_tranform = ChatPromptTemplate.from_template("Transform the following text into a JSON object with 'cpu', 'memory', and 'storage' as keys:\n\n{specifications}")

# --- Built the Chain using LangChain Express Language (LCEL). 
# - The StrOutputParser is used to convert the LLM message output into a simple string.
extraction_chain = prompt_extract | llm | StrOutputParser()

# The full chain passes the output of the extraction chain into the 'specifications' variable for the transformation prompt
full_chain = (
    {"specifications": extraction_chain} 
    | prompt_tranform 
    | llm 
    | StrOutputParser()
)

# --- Run the chain ---
input_text = "The new laptop model features a 3.5 GHz octa-core processor, 16GB of RAM, and 1TB NVMe SSD."

# Execute the chain with the input text dictionary
final_result = full_chain.invoke({"text_input": input_text})
print("\n--- Final JSON Output ---")
print(final_result)