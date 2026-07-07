import os
import google.generativeai as genai
from dotenv import load_dotenv
import sys

# Redirect stdout to a file
sys.stdout = open('test_results.log', 'w', encoding='utf-8')
sys.stderr = sys.stdout

load_dotenv('backend/.env')

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("❌ ERROR: GEMINI_API_KEY not found in backend/.env")
    exit(1)

print(f"✅ Found API Key: {api_key[:4]}...{api_key[-4:]}")

try:
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel('gemini-2.0-flash')
    response = model.generate_content("Say 'Hello, Gemini is working!' if you can hear me.")
    
    print("-" * 30)
    print("API RESPONSE:")
    print(response.text)
    print("-" * 30)
    print("✅ Gemini API is working correctly!")

except Exception as e:
    print("-" * 30)
    print(f"❌ Gemini API Error: {e}")
    print("-" * 30)
