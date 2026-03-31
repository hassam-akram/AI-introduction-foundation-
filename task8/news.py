import os
from dotenv import load_dotenv
from typing import Iterator

from langchain_core.runnables import (
    RunnableParallel,
    RunnableLambda,
    RunnableGenerator,
    RunnableConfig,
)
from langchain_core.callbacks import BaseCallbackHandler

# -------------------------------------------------------------------------
# 1. Load credentials from .env (example: NewsAPI key)
# -------------------------------------------------------------------------
load_dotenv()
NEWS_API_KEY = os.getenv("NEWS_API_KEY", "mock_key")

# -------------------------------------------------------------------------
# 2. Define the two parallel fetchers (simulated API calls)
# -------------------------------------------------------------------------
def fetch_headline_summary(topic: str) -> str:
    """Simulate fetching a headline summary from a news API."""
    # In a real scenario you would use NEWS_API_KEY to call an external API.
    return f"Breaking: {topic} sees unprecedented growth this quarter."

def fetch_sentiment_score(topic: str) -> float:
    """Simulate sentiment analysis on the news."""
    # In a real scenario you would call a sentiment analysis service.
    return 0.85   # positive sentiment

# Wrap functions as RunnableLambda so they can be used in RunnableParallel
headline_lambda = RunnableLambda(fetch_headline_summary)
sentiment_lambda = RunnableLambda(fetch_sentiment_score)

# -------------------------------------------------------------------------
# 3. RunnableParallel: fetches both in parallel
# -------------------------------------------------------------------------
parallel = RunnableParallel(
    headline_summary=headline_lambda,
    sentiment_score=sentiment_lambda,
)

# -------------------------------------------------------------------------
# 4. RunnableLambda: merge and format the two results
# -------------------------------------------------------------------------
def merge_and_format(data: dict) -> str:
    """Combine headline and sentiment into a single briefing text."""
    return (
        f"📰 BRIEFING\n"
        f"Headline: {data['headline_summary']}\n"
        f"Sentiment: {data['sentiment_score']:.2f} (positive if >0.5)\n"
        f"---\n"
        f"Full briefing: The news regarding {data['headline_summary']} indicates "
        f"a strong market reaction with a sentiment score of {data['sentiment_score']:.2f}."
    )

merge_lambda = RunnableLambda(merge_and_format)

# -------------------------------------------------------------------------
# 5. RunnableGenerator: streams the final briefing sentence by sentence
#    FIX: The generator now accepts an iterator (stream) from the previous step
#    and processes each item (here only one) to yield sentences.
# -------------------------------------------------------------------------
def sentence_generator(text_stream: Iterator[str]) -> Iterator[str]:
    """
    Accept a stream of texts (each is a full briefing) and yield sentences.
    In our pipeline, there will be exactly one text, but we handle any stream.
    """
    for text in text_stream:
        # Simple sentence splitting (improve as needed)
        sentences = [s.strip() + "." for s in text.split(". ") if s.strip()]
        for sentence in sentences:
            yield sentence

stream_lambda = RunnableGenerator(sentence_generator)

# -------------------------------------------------------------------------
# 6. Compose the full chain using the | operator (RunnableSequence)
# -------------------------------------------------------------------------
chain = parallel | merge_lambda | stream_lambda

# -------------------------------------------------------------------------
# 7. Custom callback handler to log every step
# -------------------------------------------------------------------------
class LoggingCallbackHandler(BaseCallbackHandler):
    """Simple callback that prints each step's start and end."""
    def on_chain_start(self, serialized, inputs, **kwargs):
        print(f"[Callback] Chain started with input: {inputs}")

    def on_chain_end(self, outputs, **kwargs):
        print(f"[Callback] Chain finished with output: {outputs}")

    def on_chain_error(self, error, **kwargs):
        print(f"[Callback] Chain error: {error}")

# -------------------------------------------------------------------------
# 8. Configuration with custom tag and callback
# -------------------------------------------------------------------------
config = RunnableConfig(
    tags=["news_briefing_builder"],
    callbacks=[LoggingCallbackHandler()],
)

# -------------------------------------------------------------------------
# 9. Run the pipeline (streaming output)
# -------------------------------------------------------------------------
if __name__ == "__main__":
    topic = "blockchain technology"
    print(f"\n🚀 Building briefing for topic: {topic}\n")
    # Use .stream() to get the generator output sentence by sentence
    for sentence in chain.stream(topic, config=config):
        print(sentence)