from dotenv import load_dotenv 
import os 
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME","llama-3.3-70b-versatile") 
ENVIRONMENT = os.getenv("ENVIRONMENT")
#VISION_MODEL_NAME= os.getenv("VISION_MODEL_NAME")


