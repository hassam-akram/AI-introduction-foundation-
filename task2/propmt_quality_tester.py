# ============================================================
# 🎯 PROMPT QUALITY TESTER
# ============================================================
# This script tests a base task using 5 different prompt
# strategies and saves the results to a CSV file.
#
# 5 Strategies:
# 1. Zero-Shot       → Only instruction, no examples
# 2. Few-Shot        → Provide 2-3 examples first
# 3. Role-Prompted   → Assign a role/persona to the AI
# 4. Constrained     → Fix the output format and rules
# 5. Chain-of-Thought → Ask the model to think step by step
# ============================================================

import os
import sys
from groq import Groq
import csv
from datetime import datetime
from dotenv import load_dotenv

# Fix Windows terminal encoding for emoji/unicode support
sys.stdout.reconfigure(encoding='utf-8')

# ──────────────────────────────────────────────
# STEP 1: Load API key from .env file
# ──────────────────────────────────────────────
# Load environment variables from the .env file
load_dotenv()

# Read the Groq API key from the environment
API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    print("❌ ERROR: Please set your GROQ_API_KEY in the .env file.")
    exit(1)

# Create the Groq client
client = Groq(api_key=API_KEY)

# Groq-compatible model (LLaMA 3 70B is fast and capable)
MODEL = "llama-3.3-70b-versatile"


# ──────────────────────────────────────────────
# STEP 2: Define the base task
# ──────────────────────────────────────────────
# This is the task we will test with 5 different strategies
BASE_TASK = "Summarise a news article"

# This is the article we will work with
SAMPLE_ARTICLE = """
Pakistan's IT exports have crossed $3 billion for the first time in history.
The Ministry of IT reported a 30% increase compared to last year. Freelancers
contributed significantly, with platforms like Upwork and Fiverr seeing a surge
in Pakistani talent. The government announced new incentives including tax
breaks for IT companies, free coding bootcamps in rural areas, and faster
internet infrastructure. Industry experts say Pakistan could reach $10 billion
in IT exports by 2030 if this growth continues. However, challenges remain
including power shortages, brain drain, and the need for better university
curricula aligned with industry demands.
"""


# ──────────────────────────────────────────────
# STEP 3: Build the 5 prompt strategies
# ──────────────────────────────────────────────

def get_prompt_strategies(article):
    """
    Returns 5 different prompt strategies.
    Each strategy is a dictionary containing:
    - name: the name of the strategy
    - messages: the list of messages to send to the API
    """

    strategies = []

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # STRATEGY 1: ZERO-SHOT
    # Only give the instruction, no examples
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    strategies.append({
        "name": "Zero-Shot",
        "messages": [
            {
                "role": "user",
                "content": f"Summarise the following news article:\n\n{article}"
            }
        ]
    })

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # STRATEGY 2: FEW-SHOT
    # Show 2 examples first, then give the actual task
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    strategies.append({
        "name": "Few-Shot",
        "messages": [
            {
                "role": "user",
                "content": "Summarise this: 'The stock market rose 5% today due to strong earnings reports from tech companies.'"
            },
            {
                "role": "assistant",
                "content": "Tech companies' strong earnings drove a 5% stock market increase."
            },
            {
                "role": "user",
                "content": "Summarise this: 'Heavy rains caused flooding in Karachi, displacing thousands of families and damaging infrastructure.'"
            },
            {
                "role": "assistant",
                "content": "Karachi floods from heavy rains displaced thousands and damaged infrastructure."
            },
            {
                "role": "user",
                "content": f"Summarise this:\n\n{article}"
            }
        ]
    })

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # STRATEGY 3: ROLE-PROMPTED
    # Assign a persona to the AI
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    strategies.append({
        "name": "Role-Prompted",
        "messages": [
            {
                "role": "system",
                "content": "You are a senior news editor at a major newspaper. "
                           "You write crisp, accurate summaries that capture the "
                           "key facts in 2-3 sentences. You never add opinions."
            },
            {
                "role": "user",
                "content": f"Summarise this article:\n\n{article}"
            }
        ]
    })

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # STRATEGY 4: CONSTRAINED FORMAT
    # Fix the output format and rules
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    strategies.append({
        "name": "Constrained-Format",
        "messages": [
            {
                "role": "user",
                "content": f"""Summarise the following article. Follow these rules strictly:

RULES:
1. Maximum 3 bullet points
2. Each bullet must be under 15 words
3. Use simple English only
4. Start each bullet with an action verb
5. Do NOT add any extra text before or after the bullets

Article:
{article}"""
            }
        ]
    })

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # STRATEGY 5: CHAIN-OF-THOUGHT
    # Ask the model to think step by step
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    strategies.append({
        "name": "Chain-of-Thought",
        "messages": [
            {
                "role": "user",
                "content": f"""Read the following article and summarise it.

Think step by step:
Step 1: Identify the main topic of the article
Step 2: List the key facts mentioned
Step 3: Note any challenges or concerns raised
Step 4: Write a final summary combining all key points

Article:
{article}"""
            }
        ]
    })

    return strategies


# ──────────────────────────────────────────────
# STEP 4: Function to make API calls
# ──────────────────────────────────────────────

def call_api(messages):
    """
    Calls the Groq API and returns the response text + token counts.
    """
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            max_tokens=300,
            temperature=0.7
        )

        # Extract the answer
        answer = response.choices[0].message.content

        # Extract token counts
        token_info = {
            "prompt_tokens": response.usage.prompt_tokens,        # Input tokens
            "completion_tokens": response.usage.completion_tokens, # Output tokens
            "total_tokens": response.usage.total_tokens            # Total tokens
        }

        return answer, token_info

    except Exception as e:
        print(f"   ❌ ERROR: {e}")
        return f"ERROR: {e}", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


# ──────────────────────────────────────────────
# STEP 5: Function to save results to CSV
# ──────────────────────────────────────────────

def save_to_csv(results, filename="prompt_test_results.csv"):
    """
    Saves all results to a CSV file.
    """
    # CSV column headers
    headers = [
        "Strategy",
        "Response",
        "Prompt Tokens",
        "Completion Tokens",
        "Total Tokens",
        "Timestamp"
    ]

    # Write the CSV file
    with open(filename, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(headers)    # Write headers first

        for result in results:
            writer.writerow([
                result["strategy"],
                result["response"],
                result["prompt_tokens"],
                result["completion_tokens"],
                result["total_tokens"],
                result["timestamp"]
            ])

    print(f"\n✅ Results saved to: {filename}")


# ──────────────────────────────────────────────
# STEP 6: Main function — run everything
# ──────────────────────────────────────────────

def main():
    print("=" * 60)
    print("🎯 PROMPT QUALITY TESTER")
    print("=" * 60)
    print(f"\n📝 Base Task: {BASE_TASK}")
    print(f"🤖 Model: {MODEL}")
    print(f"📰 Article length: {len(SAMPLE_ARTICLE.split())} words")
    print("-" * 60)

    # Build the 5 prompt strategies
    strategies = get_prompt_strategies(SAMPLE_ARTICLE)

    # Store results here
    all_results = []

    # Run each strategy one by one
    for i, strategy in enumerate(strategies, 1):
        name = strategy["name"]
        messages = strategy["messages"]

        print(f"\n🔄 [{i}/5] Testing: {name}...")

        # Make the API call
        response, tokens = call_api(messages)

        # Save the result
        result = {
            "strategy": name,
            "response": response,
            "prompt_tokens": tokens["prompt_tokens"],
            "completion_tokens": tokens["completion_tokens"],
            "total_tokens": tokens["total_tokens"],
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        all_results.append(result)

        # Show result on the console
        print(f"   ✅ Done! Tokens used: {tokens['total_tokens']}")
        print(f"   📝 Response preview: {response[:100]}...")

    # ──────────────────────────────────────────
    # Save results to CSV
    # ──────────────────────────────────────────
    save_to_csv(all_results)

    # ──────────────────────────────────────────
    # Show summary table on the console
    # ──────────────────────────────────────────
    print("\n" + "=" * 60)
    print("📊 COMPARISON SUMMARY")
    print("=" * 60)
    print(f"{'Strategy':<22} {'Prompt':<10} {'Output':<10} {'Total':<10}")
    print("-" * 52)

    for r in all_results:
        print(f"{r['strategy']:<22} {r['prompt_tokens']:<10} {r['completion_tokens']:<10} {r['total_tokens']:<10}")

    # Find the cheapest and most expensive strategies
    cheapest = min(all_results, key=lambda x: x["total_tokens"])
    most_expensive = max(all_results, key=lambda x: x["total_tokens"])

    print("-" * 52)
    print(f"💰 Cheapest:      {cheapest['strategy']} ({cheapest['total_tokens']} tokens)")
    print(f"💸 Most Expensive: {most_expensive['strategy']} ({most_expensive['total_tokens']} tokens)")
    print("=" * 60)


# ──────────────────────────────────────────────
# Run the script
# ──────────────────────────────────────────────
if __name__ == "__main__":
    main()
