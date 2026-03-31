"""
=============================================================
  AUTOMATED REASONING PIPELINE
  ─────────────────────────────
  This script implements a multi-step prompt chain that:
  1. Takes a complex business problem
  2. Breaks it into sub-questions using Chain-of-Thought (CoT)
  3. Solves each sub-question separately
  4. Synthesizes a final recommended action
  5. Saves every step with timestamps to a log file

  Techniques Used:
  - Chain-of-Thought (CoT): Step-by-step reasoning
  - Prompt Chaining: Output of one step feeds the next
  - Negative Prompting: Telling the model what NOT to do
  - Delimiters: XML tags & structured formatting
  - Self-Consistency idea: Multiple sub-answers combined
=============================================================
"""

import os
import json
from datetime import datetime
from groq import Groq
from dotenv import load_dotenv

# ─── Load API Key from .env ─────────────────────────────────
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# You can change the model here (Groq supported models)
# Options: llama-3.3-70b-versatile, llama-3.1-8b-instant, gemma2-9b-it, mixtral-8x7b-32768
MODEL = "llama-3.3-70b-versatile"


# =============================================================
#  HELPER: Call the LLM with a prompt
# =============================================================
def ask_llm(prompt, system_message="You are a helpful business analyst."):
    """
    Send a prompt to the LLM and return the response text.
    This is the core function that all pipeline steps use.
    """
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt}
        ],
        temperature=0.7
    )
    return response.choices[0].message.content.strip()


# =============================================================
#  HELPER: Save a step to the log file
# =============================================================
def log_step(log_file, step_name, prompt_used, response_text):
    """
    Append one pipeline step's details to the log file.
    Each entry has a timestamp, step name, the prompt, and the response.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"\n{'='*70}\n")
        f.write(f"  STEP: {step_name}\n")
        f.write(f"  TIME: {timestamp}\n")
        f.write(f"{'='*70}\n\n")
        f.write(f"--- PROMPT SENT ---\n{prompt_used}\n\n")
        f.write(f"--- LLM RESPONSE ---\n{response_text}\n\n")

    print(f"  ✅ [{timestamp}] {step_name} — logged successfully")


# =============================================================
#  STEP 1: Break the problem into sub-questions (CoT)
# =============================================================
def step1_break_into_subquestions(business_problem, log_file):
    """
    Uses Chain-of-Thought prompting to break a complex business
    problem into 3-5 smaller, focused sub-questions.
    """
    print("\n🔍 STEP 1: Breaking problem into sub-questions...")

    # Using XML delimiters to clearly separate sections
    # Using negative prompting to control output
    prompt = f"""
<task>
You are given a complex business problem below. Your job is to break it
down into 3 to 5 smaller sub-questions that, when answered individually,
will help solve the overall problem.
</task>

<business_problem>
{business_problem}
</business_problem>

<instructions>
Think step by step (Chain-of-Thought):
1. First, identify the key areas this problem touches
2. Then, formulate specific sub-questions for each area
3. Make sure sub-questions are independent and focused

Return ONLY a JSON array of sub-questions, nothing else.
Example format: ["question 1?", "question 2?", "question 3?"]

DO NOT include explanations outside the JSON.
DO NOT include more than 5 sub-questions.
DO NOT make sub-questions vague or too broad.
</instructions>
"""

    response = ask_llm(prompt)

    # Save to log
    log_step(log_file, "STEP 1 — Break Into Sub-Questions (CoT)", prompt, response)

    # Parse the JSON array from response
    try:
        sub_questions = json.loads(response)
    except json.JSONDecodeError:
        # If LLM didn't return clean JSON, try to extract it
        start = response.find("[")
        end = response.rfind("]") + 1
        if start != -1 and end != 0:
            sub_questions = json.loads(response[start:end])
        else:
            # Fallback: split by newlines
            sub_questions = [q.strip("- ").strip() for q in response.strip().split("\n") if q.strip()]

    print(f"  📋 Generated {len(sub_questions)} sub-questions")
    return sub_questions


# =============================================================
#  STEP 2: Solve each sub-question individually
# =============================================================
def step2_solve_subquestions(business_problem, sub_questions, log_file):
    """
    Takes each sub-question and asks the LLM to solve it with
    detailed reasoning. Each answer is saved to the log.
    """
    print("\n🧠 STEP 2: Solving each sub-question...")

    answers = []

    for i, question in enumerate(sub_questions, 1):
        print(f"\n  📌 Solving sub-question {i}/{len(sub_questions)}...")

        # Prompt chaining: using the original problem as context
        # CoT: asking for step-by-step reasoning
        # Negative prompting: constraints on what NOT to do
        prompt = f"""
<context>
You are analyzing this business problem:
{business_problem}
</context>

<sub_question>
{question}
</sub_question>

<instructions>
Answer this sub-question step by step:
1. First, explain why this question matters for the overall problem
2. Then, analyze the key factors involved
3. Finally, give a clear, actionable answer

Keep your answer focused and under 200 words.
DO NOT repeat the question in your answer.
DO NOT give generic advice — be specific to this problem.
DO NOT use bullet points — write in clear paragraphs.
</instructions>
"""

        answer = ask_llm(prompt)
        answers.append({
            "question": question,
            "answer": answer
        })

        # Log each sub-question's solution
        log_step(
            log_file,
            f"STEP 2.{i} — Solve Sub-Question {i}",
            prompt,
            answer
        )

    print(f"\n  ✅ All {len(sub_questions)} sub-questions solved!")
    return answers


# =============================================================
#  STEP 3: Synthesize a final recommendation
# =============================================================
def step3_synthesize_recommendation(business_problem, solved_answers, log_file):
    """
    Takes all sub-question answers and combines them into
    one final, clear business recommendation.
    This is where prompt chaining comes together.
    """
    print("\n🎯 STEP 3: Synthesizing final recommendation...")

    # Format all Q&A pairs for the synthesis prompt
    qa_block = ""
    for i, item in enumerate(solved_answers, 1):
        qa_block += f"""
<sub_answer_{i}>
Question: {item['question']}
Answer: {item['answer']}
</sub_answer_{i}>
"""

    # Final synthesis prompt using all previous outputs
    prompt = f"""
<task>
You are a senior business consultant. Below is a business problem and
the analysis of its sub-components. Your job is to synthesize everything
into ONE clear, final recommendation.
</task>

<original_problem>
{business_problem}
</original_problem>

<sub_analyses>
{qa_block}
</sub_analyses>

<instructions>
Create a final recommendation with this structure:

EXECUTIVE SUMMARY: (2-3 sentences overview)

KEY FINDINGS:
- Finding 1
- Finding 2
- Finding 3

RECOMMENDED ACTION:
(Clear, specific steps the business should take)

RISKS TO CONSIDER:
(What could go wrong and how to mitigate)

Think step by step before writing your recommendation.
Base your recommendation ONLY on the sub-analyses provided above.
DO NOT introduce new information not covered in the sub-analyses.
DO NOT be vague — give specific, actionable advice.
</instructions>
"""

    recommendation = ask_llm(prompt)

    # Log the final synthesis
    log_step(log_file, "STEP 3 — Final Synthesis & Recommendation", prompt, recommendation)

    return recommendation


# =============================================================
#  MAIN: Run the full pipeline
# =============================================================
def run_pipeline(business_problem):
    """
    Main function that orchestrates the entire reasoning pipeline:
    Step 1 → Break problem into sub-questions
    Step 2 → Solve each sub-question
    Step 3 → Synthesize final recommendation

    Everything is logged to a timestamped file.
    """

    # Create a timestamped log file name
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = f"reasoning_log_{timestamp}.txt"

    # Write the log header
    with open(log_file, "w", encoding="utf-8") as f:
        f.write(f"{'='*70}\n")
        f.write(f"  AUTOMATED REASONING PIPELINE — LOG\n")
        f.write(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"  Model: {MODEL}\n")
        f.write(f"{'='*70}\n\n")
        f.write(f"BUSINESS PROBLEM:\n{business_problem}\n")

    print(f"\n{'='*60}")
    print(f"  🚀 AUTOMATED REASONING PIPELINE STARTED")
    print(f"  📄 Log file: {log_file}")
    print(f"{'='*60}")

    # ── STEP 1: Break into sub-questions (CoT) ──
    sub_questions = step1_break_into_subquestions(business_problem, log_file)

    # Print the sub-questions for visibility
    print("\n  📋 Sub-Questions Generated:")
    for i, q in enumerate(sub_questions, 1):
        print(f"     {i}. {q}")

    # ── STEP 2: Solve each sub-question (Prompt Chaining) ──
    solved_answers = step2_solve_subquestions(business_problem, sub_questions, log_file)

    # ── STEP 3: Synthesize final recommendation ──
    recommendation = step3_synthesize_recommendation(business_problem, solved_answers, log_file)

    # ── Write final summary to log ──
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"\n{'='*70}\n")
        f.write(f"  PIPELINE COMPLETED: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"{'='*70}\n")

    # ── Print the final recommendation ──
    print(f"\n{'='*60}")
    print(f"  🎯 FINAL RECOMMENDATION")
    print(f"{'='*60}")
    print(recommendation)
    print(f"\n{'='*60}")
    print(f"  ✅ Pipeline complete! Full log saved to: {log_file}")
    print(f"{'='*60}\n")

    return recommendation


# =============================================================
#  RUN IT
# =============================================================
if __name__ == "__main__":

    # ── Define a complex business problem ──
    problem = """
    Our e-commerce company has seen a 30% drop in sales over the last quarter
    despite increasing our marketing budget by 50%. Customer complaints have
    risen by 40%, mainly about slow delivery times and poor product quality.
    Meanwhile, a new competitor has entered the market offering similar products
    at 20% lower prices. We need to decide whether to cut prices, improve
    operations, pivot our product line, or explore a completely new strategy.
    """

    # ── Run the full reasoning pipeline ──
    run_pipeline(problem)
