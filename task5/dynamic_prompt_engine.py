import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# 1. Set your Groq API Key 
os.environ["GROQ_API_KEY"] = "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"

# 2. Initialize TWO different models using the Groq wrapper
# We are using Llama-3 and Mixtral to compare their responses
model_llama = ChatGroq(model_name="llama-3.3-70b-versatile")
model_mixtral = ChatGroq(model_name="mixtral-8x7b-32768")

# 3. Create a Dynamic ChatPromptTemplate
# This accepts 'audience_level' and 'topic' dynamically
prompt_template = ChatPromptTemplate.from_messages([
    ("system", "You are an expert teacher. Explain the topic to a {audience_level}."),
    ("human", "Please explain this topic: {topic}")
])

# 4. Define our dynamic inputs
user_topic = "Black Holes"
user_audience = "5-year-old child"

# 5. Format the prompt (Convert template into actual messages)
final_messages = prompt_template.format_messages(
    audience_level=user_audience,
    topic=user_topic
)

# 6. Create a function to stream the response to the terminal
def stream_model_response(model, model_label, messages):
    print(f"\n\n========================================")
    print(f"🚀 Streaming from: {model_label}")
    print(f"========================================\n")
    
    # Using .stream() to get the response chunk by chunk (real-time)
    for chunk in model.stream(messages):
        # Print each chunk without adding a new line, and flush the buffer
        print(chunk.content, end="", flush=True)

# 7. Execute the streams for both models
# First, it will stream Llama's response
stream_model_response(model_llama, "Groq (Llama 3.3 - 70b-verstile)", final_messages)

# Then, it will stream Mixtral's response
stream_model_response(model_mixtral, "Groq (Mixtral 8x7B)", final_messages)

print("\n\n✅ Task Completed Successfully!")