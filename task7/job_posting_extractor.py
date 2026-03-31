import os
from typing import List, Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_core.output_parsers import PydanticOutputParser
from langchain_classic.output_parsers import OutputFixingParser

# ---------------------------------------------------------
# 1. Load Environment Variables (.env file)
# ---------------------------------------------------------
load_dotenv()

# Verify the API key is loaded
if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found. Please check your .env file.")

# ---------------------------------------------------------
# 2. Define Pydantic Schema and Validators
# ---------------------------------------------------------
# Define the fixed values for experience level
ExperienceType = Literal['Entry Level', 'Mid Level', 'Senior Level', 'Executive']

class JobPosting(BaseModel):
    job_title: str = Field(description="The title of the job position.")
    company: str = Field(description="The name of the hiring company.")
    required_skills: List[str] = Field(description="A list of required skills.")
    experience_level: ExperienceType = Field(description="Experience level: 'Entry Level', 'Mid Level', 'Senior Level', or 'Executive'.")
    salary: float = Field(description="The offered salary as a number. If it is a range, extract the minimum value.")
    remote_status: bool = Field(description="True if the job is remote, False otherwise.")

    # Validator to ensure experience_level matches the Literal fixed values
    @field_validator('experience_level')
    @classmethod
    def validate_experience(cls, value: str) -> str:
        valid_levels = ['Entry Level', 'Mid Level', 'Senior Level', 'Executive']
        if value not in valid_levels:
            raise ValueError(f"Experience level must be one of {valid_levels}")
        return value

    # Validator to ensure salary is a positive number
    @field_validator('salary')
    @classmethod
    def validate_salary(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("Salary must be a positive number.")
        return value

# A wrapper model so we can easily dump a list of jobs to JSON
class JobPostingList(BaseModel):
    jobs: List[JobPosting]

# ---------------------------------------------------------
# 3. Initialize Groq LLM & Parsers
# ---------------------------------------------------------
# Initialize the Groq LLM (using a fast, cheap model for parsing)
llm = ChatGroq(model_name="llama-3.3-70b-versatile", temperature=0)

# Create the standard Pydantic parser
base_parser = PydanticOutputParser(pydantic_object=JobPosting)

# Create the OutputFixingParser which will use the LLM to fix malformed outputs
fixing_parser = OutputFixingParser.from_llm(parser=base_parser, llm=llm)

# ---------------------------------------------------------
# 4. Set up the Prompt Template
# ---------------------------------------------------------
# Inject format_instructions directly into the prompt
prompt_template = PromptTemplate(
    template=(
        "You are an expert HR data extractor. Extract the job details from the following text.\n\n"
        "{format_instructions}\n\n"
        "Job Description Text:\n"
        "{job_text}\n"
    ),
    input_variables=["job_text"],
    partial_variables={"format_instructions": base_parser.get_format_instructions()},
)

# ---------------------------------------------------------
# 5. Helper Function to Create Sample Files (For testing)
# ---------------------------------------------------------
def create_sample_files():
    samples = {
        "job1.txt": "We are looking for a Senior Python Developer at TechCorp. You need Python, AWS, and SQL. Pay is 120000. It is a fully remote role. Requires Senior Level experience.",
        "job2.txt": "Join DataInc as a Data Analyst. Not remote. Need Excel and Tableau. Entry Level. Salary is 55000."
    }
    for filename, content in samples.items():
        with open(filename, 'w') as f:
            f.write(content)
    return list(samples.keys())

# ---------------------------------------------------------
# 6. Main Extraction Pipeline
# ---------------------------------------------------------
def main():
    print("Creating sample job description files...")
    file_list = create_sample_files()
    
    extracted_records = []

    print("Starting extraction pipeline...")
    for file_name in file_list:
        # Read the raw job description text file
        with open(file_name, 'r') as file:
            job_text = file.read()
            
        print(f"Processing {file_name}...")
        
        # Format the prompt with the text
        formatted_prompt = prompt_template.format(job_text=job_text)
        
        # Get raw response from the Groq LLM
        response = llm.invoke(formatted_prompt)
        
        try:
            # Pass the raw text through the Fixing Parser
            # It will try the base parser first. If it fails (e.g., malformed JSON, 
            # negative salary, wrong experience string), the fixing_parser uses the LLM to correct it.
            structured_data = fixing_parser.parse(response.content)
            extracted_records.append(structured_data)
            print(f" Successfully extracted data for: {structured_data.job_title}")
            
        except Exception as e:
            print(f" Failed to parse {file_name} even with FixingParser. Error: {e}")

    # ---------------------------------------------------------
    # 7. Save to a Clean JSON File using model_dump_json()
    # ---------------------------------------------------------
    # Wrap our list of extracted objects into the root Pydantic model
    final_output = JobPostingList(jobs=extracted_records)
    
    output_filename = "extracted_jobs.json"
    with open(output_filename, "w") as f:
        # Using model_dump_json() to safely convert all validated fields to a JSON string
        f.write(final_output.model_dump_json(indent=4))
        
    print(f"\nPipeline complete! Results saved to {output_filename}")

if __name__ == "__main__":
    main()