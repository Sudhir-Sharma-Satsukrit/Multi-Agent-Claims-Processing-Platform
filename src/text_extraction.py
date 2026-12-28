from groq import Groq
from pypdf import PdfReader
from config import MODEL_NAME
import tiktoken
import json
import os


client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Extract text from PDF
def extract_pdf_text(pdf_path):

    reader = PdfReader(pdf_path)

    extracted_text = ""

    for page in reader.pages:
        extracted_text += (page.extract_text() or "") + "\n"

    return extracted_text


# Extract information using Qwen
def extract_information(pdf_text):

    prompt = f"""
    You are an insurance policy document extraction assistant.

    Extract the following information from the document:

    1. Customer Name or Policyholder Name
    2. Policy Number
    3. Insured Vehicle
    3. Vehicle Registration
    4. Date of Incident
    5. Incident Location
    6. Customer Description

    Return ONLY valid JSON in this format:

    {{
        "policy_holder_name": "Jane Hill",
        "policy_number": "POL-000245",
        "insured_vehicle": "Kia",
        "vehicle_registration": "PO98LTU",
        "date_of_incident": "2026-12-27",
        "incident_location": "Birmingham"
        "customer_description": " Provide all the description",
    }}

    Use null for any information not found in the document.

   

    Document:
    {pdf_text}
    """

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_completion_tokens=200
    )


    # Count tokens
    print("Input tokens:", response.usage.prompt_tokens)
    print("Output tokens:", response.usage.completion_tokens)
    print("Total tokens:", response.usage.total_tokens)
    return response.choices[0].message.content






# PDF file location
pdf_path = "../customer_information/customer_description_2004.pdf"

# Step 1: Extract PDF text
pdf_text = extract_pdf_text(pdf_path)

# # Step 2: Extract structured information
# result = extract_information(pdf_text)

# # Step 3: Display results
# print(result)

# import json

result = extract_information(pdf_text)

customer_info = json.loads(result)

print(customer_info)