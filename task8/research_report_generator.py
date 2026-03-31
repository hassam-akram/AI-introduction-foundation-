import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableLambda

# ---------------------------------------------------------
# 1. Load Environment Variables (.env file)
# ---------------------------------------------------------
load_dotenv()

# Verify the API key is loaded
if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found. Please check your .env file.")

# ---------------------------------------------------------
# 2. Initialize Groq LLM
# ---------------------------------------------------------
# We use llama-3.3-70b-versatile as it's great for text generation
llm = ChatGroq(model_name="llama-3.3-70b-versatile", temperature=0.5)

# A simple parser to extract the raw string from the LLM's AIMessage object
parser = StrOutputParser()

# ---------------------------------------------------------
# 3. Define the Prompts for Parallel Execution
# ---------------------------------------------------------

# Prompt 1: Generate Key Facts
facts_prompt = ChatPromptTemplate.from_template(
    "List 3 to 5 key objective facts and benefits about the following topic: {topic}"
)

# Prompt 2: Generate Counterarguments
counterargs_prompt = ChatPromptTemplate.from_template(
    "List 2 to 3 main criticisms, counterarguments, or downsides regarding the following topic: {topic}"
)

# Create the foundational basic chains using the Pipe (|) operator
facts_chain = facts_prompt | llm | parser
counterargs_chain = counterargs_prompt | llm | parser

# ---------------------------------------------------------
# 4. Create the Parallel Branch (RunnableParallel)
# ---------------------------------------------------------
# This will run BOTH chains at the exact same time to save time.
# The output will be a dictionary: {"facts": "...", "counterarguments": "..."}
parallel_research_chain = RunnableParallel(
    facts=facts_chain,
    counterarguments=counterargs_chain
)

# ---------------------------------------------------------
# 5. Define a Merge Function (RunnableLambda)
# ---------------------------------------------------------
# This function takes the dictionary from RunnableParallel and merges it into a single string
def combine_research(inputs: dict) -> str:
    facts_text = inputs["facts"]
    counter_text = inputs["counterarguments"]
    
    # Combine them nicely side-by-side
    combined_text = (
        f"--- KEY FACTS & BENEFITS ---\n{facts_text}\n\n"
        f"--- COUNTERARGUMENTS & CRITICISMS ---\n{counter_text}"
    )
    return combined_text

# ---------------------------------------------------------
# 6. Define the Final Report Writing Prompt
# ---------------------------------------------------------
# The {combined_info} placeholder will receive the string returned by our lambda function
final_report_prompt = ChatPromptTemplate.from_template(
    "You are an expert researcher. Please write a balanced, well-structured research report "
    "based ONLY on the information provided below.\n\n"
    "Research Material:\n{combined_info}\n\n"
    "Your report should include an Introduction, Body Paragraphs discussing both sides fairly, "
    "and a brief Conclusion."
)

# ---------------------------------------------------------
# 7. Assemble the Full LCEL Pipeline
# ---------------------------------------------------------
# Let's read it step by step:
# 1. Takes {"topic": "..."}
# 2. parallel_research_chain grabs facts AND counterarguments at the same time
# 3. RunnableLambda(combine_research) merges the dictionary into one string
# 4. (lambda x: {"combined_info": x}) wraps the string inside a dict for final_report_prompt to use
# 5. final_report_prompt structures the prompt
# 6. llm generates the final report
# 7. parser extracts the resulting text
full_chain = (
    parallel_research_chain 
    | RunnableLambda(combine_research) 
    | (lambda merged_text: {"combined_info": merged_text})  
    | final_report_prompt 
    | llm 
    | parser
)

# ---------------------------------------------------------
# 8. Main Function to Run the Chain
# ---------------------------------------------------------
def main():
    topic = "The 4-Day Workweek"  # You can change the topic here
    
    print(f"Starting research on: '{topic}'...")
    print("1. Running Parallel Chains (Gathering facts & counterarguments at the same time)...")
    
    # Run the full pipeline
    # The initial input must match the {topic} variable expected by facts_prompt and counterargs_prompt
    final_report = full_chain.invoke({"topic": topic})
    
    print("2. Generating Final Report...")
    
    # Save the output to a text file
    output_filename = "research_report.txt"
    with open(output_filename, "w", encoding="utf-8") as f:
        f.write(f"Research Report: {topic}\n")
        f.write("=" * 50 + "\n\n")
        f.write(final_report)
        
    print(f"\nPipeline complete! Report saved successfully to '{output_filename}'")
    
    # Optionally print a preview:
    print("\n--- REPORT PREVIEW ---")
    print("\n".join(final_report.split("\n")[:10]) + "\n\n... (Check the file for the full report!)")

if __name__ == "__main__":
    main()
