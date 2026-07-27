from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("NVIDIA_API_KEY")

if api_key:
    print("NVIDIA API key is configured.")
else:
    print("NVIDIA API key is not configured.")
