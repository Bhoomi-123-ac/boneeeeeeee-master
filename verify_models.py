import os
import google.generativeai as genai
from dotenv import load_dotenv
import sys

# Redirect stdout to a file
sys.stdout = open('model_list.log', 'w', encoding='utf-8')
sys.stderr = sys.stdout

load_dotenv('backend/.env')

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("❌ ERROR: GEMINI_API_KEY not found")
    exit(1)

genai.configure(api_key=api_key)

print("Listing available models:")
try:
    for m in genai.list_models():
        if 'generateContent' in m.supported_generation_methods:
            print(f"- {m.name}")
except Exception as e:
    print(f"Error listing models: {e}")
