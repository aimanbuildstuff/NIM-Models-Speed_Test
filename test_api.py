from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("NVIDIA_API_KEY")

if api_key:
    print(f"Key loaded: {api_key[:10]}...")
else:
    print("KEY NOT FOUND")
