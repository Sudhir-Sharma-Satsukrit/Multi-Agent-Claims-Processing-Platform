from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from groq import Groq
from openai import OpenAI
from config import   MODEL_NAME, GROQ_API_KEY
import os



class PromptRequest(BaseModel):
    prompt: str
    image_base64: Optional[str] = None
    image_mime_type: Optional[str] = None

class PromptResponse(BaseModel):
    response: str
    model: str
    status: str

app = FastAPI(
    title="Gradio FastAPI  AI Beckend",
    description = "FastAPI banckend for a Gradio AI Assistance",
    version="1.0.0"
)

#client = OpenAI(api_key=OPENAI_API_KEY)

client = Groq(api_key=GROQ_API_KEY)

@app.get("/")
def home():
    return{
        "message": "FastAPI backend is running."
    }
        
def generate_llm_response(
      prompt: str,
      image_base64: Optional[str] = None, 
      image_mime_type: Optional[str] =  None 
):
    try:
        if image_base64 and image_mime_type:
            model_to_use = MODEL_NAME

            messages = [
                {
                    "role" : "user",
                    "content" : [
                        {
                            "type": "text",
                            "text" : "Extract all vehicle damage information from this image and return JSON."
                        },
                        {
                            "type" : "image_url",
                            "image_url" : {
                                "url" : f"data:{image_mime_type};base64,{image_base64}"
                            }
                        }
                    ]
                }
            ]
        else:
            model_to_use = MODEL_NAME

            messages = [
                {
                "role" : "user",
                "content" : prompt
                }
            ]
        response = client.chat.completions.create(
            model = MODEL_NAME,
            messages = messages,
            temperature = 0.2,
            max_tokens = 700
        )

        genererated_text = response.choices[0].message.content
        return {
            "response":  genererated_text,
            "model": model_to_use,
            "status":"success"
        }  
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

@app.get("/generate")
def generate_repsonse_get(prompt: str):
    return generate_llm_response(prompt)


@app.post("/generate", response_model=PromptResponse)
def generate_response_post(request: PromptRequest):
    return generate_llm_response(
        prompt=request.prompt,
        image_base64=request.image_base64,
        image_mime_type=request.image_mime_type
    )
    
       