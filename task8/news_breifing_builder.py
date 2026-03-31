import os
import time
import re
from dotenv import load_dotenv

# LangChain specific imports
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.callbacks import BaseCallbackHandler

# Explicitly using only the official Runnable classes mentioned in the prompt
from langchain_core.runnables import (
    RunnableParallel,
    RunnableLambda,
    RunnableGenerator,
    RunnableSequence,
    RunnableConfig
)

# ---------------------------------------------------------
# 1. Credentials & Environment
# ---------------------------------------------------------
load_dotenv()
if not os.getenv("GROQ_API_KEY"):
    raise ValueError("Missing GROQ_API_KEY in .env file")

# ---------------------------------------------------------
# 2. Callback for Logging Every Step
# ---------------------------------------------------------
class StepLoggingCallback(BaseCallbackHandler):
    """Callback to log start and end of each step in the pipeline."""
    def on_chain_start(self, serialized, inputs, **kwargs):
        name = kwargs.get("name", "Unnamed_Runnable")
        if isinstance(serialized, dict) and "name" in serialized:
            name_val = serialized.get("name")
            name = name_val[0] if isinstance(name_val, list) else name_val
        # Start with \n so logs don't overwrite our streamed raw text!
        print(f"\n[LOG] ⚡ STARTED: {name}")

    def on_chain_end(self, outputs, **kwargs):
        name = kwargs.get("name", "Unnamed_Runnable")
        print(f"\n[LOG] ✅ COMPLETED: {name}")

# ---------------------------------------------------------
# 3. LLM and Parser
# ---------------------------------------------------------
llm = ChatGroq(model_name="llama-3.3-70b-versatile", temperature=0.3)
parser = StrOutputParser()

# ---------------------------------------------------------
# 4. RunnableParallel (Fetching Summary and Sentiment)
# ---------------------------------------------------------
headline_prompt = ChatPromptTemplate.from_template(
    "Write a very brief 2-sentence news headline summary about: {topic}"
)
sentiment_prompt = ChatPromptTemplate.from_template(
    "What is the current general sentiment about '{topic}'? "
    "Respond with exactly one word: POSITIVE, NEGATIVE, or MIXED."
)

# Internal chains for parallel execution
headline_runnable = (headline_prompt | llm | parser).with_config(run_name="Headline_Fetcher")
sentiment_runnable = (sentiment_prompt | llm | parser).with_config(run_name="Sentiment_Fetcher")

# The Parallel Runnable
parallel_fetcher = RunnableParallel(
    headlines=headline_runnable,
    sentiment=sentiment_runnable
).with_config(run_name="Parallel_Fetch_Operation")


# ---------------------------------------------------------
# 5. RunnableLambda (Merging Results)
# ---------------------------------------------------------
def merge_and_format(inputs: dict) -> str:
    """Merges headlines and sentiment into a final briefing."""
    headlines = inputs["headlines"].strip()
    sentiment = inputs["sentiment"].strip().upper()
    return f"Latest Briefing (Sentiment is {sentiment}):\n{headlines}"

# The Lambda Runnable
merger_lambda = RunnableLambda(merge_and_format).with_config(run_name="Merge_Formatter")


# ---------------------------------------------------------
# 6. RunnableGenerator (Streaming Sentence by Sentence)
# ---------------------------------------------------------
def generate_streaming_sentences(input_iterator):
    """Takes input chunk, buffers it, and yields sentences or lines properly."""
    buffer = ""
    for chunk in input_iterator:
        buffer += chunk
        
    # Split first by lines to preserve the line structures (like Sentiment VS Headlines)
    lines = buffer.split('\n')
    
    for line in lines:
        if not line.strip():
            continue
            
        # Then split by punctuation for genuine streaming feel
        sentences = re.split(r'(?<=[.!?])\s+', line.strip())
        for piece in sentences:
            if piece.strip():
                yield piece.strip() + " "
                
        # Retain newlines after a line ends
        yield "\n"

# EXPLICITLY using RunnableGenerator
sentence_generator = RunnableGenerator(generate_streaming_sentences).with_config(run_name="Sentence_Streamer")


# ---------------------------------------------------------
# 7. RunnableSequence Composed via the '|' operator
# ---------------------------------------------------------
full_pipeline = parallel_fetcher | merger_lambda | sentence_generator


# ---------------------------------------------------------
# 8. Execution with RunnableConfig
# ---------------------------------------------------------
def main():
    topic = "The Future of Space Exploration"
    
    # We create the config with custom tags and our logging callback
    config = RunnableConfig(
        callbacks=[StepLoggingCallback()],
        tags=["news_briefing_v2", "lcel_pipeline"]
    )
    
    print("=" * 60)
    print(f"📡 Generating Live News Briefing for: '{topic}'")
    print("=" * 60)
    
    print("\n--- STREAMING TERMINAL OUTPUT ---")
    
    # We call the pipeline via .stream(), passing our configured RunnableConfig
    stream = full_pipeline.stream({"topic": topic}, config=config)
    
    for streamed_sentence in stream:
        # The RunnableGenerator yields our generated string pieces
        print(streamed_sentence, end="", flush=True)
        # Adding a deliberate sleep here so the user can see streaming
        time.sleep(0.75) 
        
    print("\n" + "=" * 60)

if __name__ == "__main__":
    main()
