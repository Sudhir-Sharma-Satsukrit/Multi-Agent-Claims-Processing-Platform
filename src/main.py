import os
from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from openai import OpenAI
from config import  OPENAI_API_KEY, MODEL_NAME, VISION_MODEL_NAME




class PromptRequest(BaseModel):
    prompt: str


class PromptResponse(BaseModel):
    response: str
    model: str
    response: str


app = FastAPI(
title="Multi-Model AI Platform for Claim Processing",
description = "This platform is used to speed up the assessment process of  car motor insurance claims",
version="1.0.0"
)

client = OpenAI(api_key=OPENAI_API_KEY)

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
            model_to_use = VISION_MODEL_NAME

            messages = [
                {
                    "role" : "user",
                    "content" : [
                        {
                            "type": "text",
                            "text" : prompt 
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
            model = model_to_use,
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
    
       