from dotenv import load_dotenv 
import os 
load_dotenv()
OPENAI_API_KEY =  os.getenv("OPENAI_API_KEY") 
MODEL_NAME = os.getenv("MODEL_NAME") 
ENVIRONMENT = os.getenv("ENVIRONMENT")
VISION_MODEL_NAME= os.getenv("VISION_MODEL_NAME")


