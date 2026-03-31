import time
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ------------------- OpenAI -------------------
from openai import OpenAI
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ------------------- Claude -------------------
from anthropic import Anthropic
claude_client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

# ------------------- Gemini (NEW SDK) -------------------
from google import genai
gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# ------------------- Groq -------------------
from groq import Groq
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))


# =============================================
# 🔹 OpenAI
# =============================================
def call_openai(prompt):
    start = time.time()

    res = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    end = time.time()

    return {
        "provider": "OpenAI",
        "response": res.choices[0].message.content,
        "time": round(end - start, 2),
        "tokens": res.usage.total_tokens,
        "cost": res.usage.total_tokens * 0.000002  # approx cost
    }


# =============================================
# 🔹 Claude
# =============================================
def call_claude(prompt):
    start = time.time()

    res = claude_client.messages.create(
        model="claude-3-haiku-20240307",
        max_tokens=200,
        messages=[{"role": "user", "content": prompt}]
    )

    end = time.time()

    return {
        "provider": "Claude",
        "response": res.content[0].text,
        "time": round(end - start, 2),
        "tokens": 0,   # simple version
        "cost": 0
    }


# =============================================
# 🔹 Gemini (UPDATED)
# =============================================
def call_gemini(prompt):
    start = time.time()

    res = gemini_client.models.generate_content(
        model = "gemini-2.0-flash",
        contents=prompt
    )

    end = time.time()

    return {
        "provider": "Gemini",
        "response": res.text,
        "time": round(end - start, 2),
        "tokens": 0,
        "cost": 0
    }


# =============================================
# 🔹 Groq
# =============================================
def call_groq(prompt):
    start = time.time()

    res = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}]
    )

    end = time.time()

    return {
        "provider": "Groq",
        "response": res.choices[0].message.content,
        "time": round(end - start, 2),
        "tokens": res.usage.total_tokens,
        "cost": res.usage.total_tokens * 0.000001
    }


# =============================================
# 🔹 MAIN CLI APP
# =============================================
def main():
    print(" LLM Showdown CLI")
    prompt = input("\nEnter your prompt: ")

    results = []

    # Call all APIs safely
    for func in [call_openai, call_claude, call_gemini, call_groq]:
        try:
            result = func(prompt)
            results.append(result)
        except Exception as e:
            print(f" Error with {func.__name__}: {e}")

    # Display Results
    print("\n===== RESULTS =====\n")

    for r in results:
        print(f" Provider: {r['provider']}")
        print(f" Time: {r['time']} sec")
        print(f" Tokens: {r['tokens']}")
        print(f" Cost: ${r['cost']:.6f}")
        print(f" Response: {r['response'][:300]}...")
        print("-" * 50)


# Run app
if __name__ == "__main__":
    main()