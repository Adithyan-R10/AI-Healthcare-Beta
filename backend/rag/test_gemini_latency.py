
import os
from pathlib import Path
import time
import statistics
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load API key from backend/rag/.env regardless of working directory
load_dotenv(Path(__file__).resolve().parent / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(
    api_key=API_KEY,
    http_options=types.HttpOptions(
        timeout=30000,
        retry_options=types.HttpRetryOptions(attempts=1),
    ),
)

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
NUM_REQUESTS = 5

latencies = []

print("\nGemini API Latency Test")
print("-" * 40)
print(f"Model: {MODEL}")
print(f"Requests: {NUM_REQUESTS}\n")

for i in range(NUM_REQUESTS):
    try:
        start_time = time.perf_counter()

        response = client.models.generate_content(
            model=MODEL,
            contents="Explain what Retrieval-Augmented Generation is in two sentences."
        )

        end_time = time.perf_counter()
        latency = end_time - start_time

        latencies.append(latency)

        print(f"Request {i + 1}: {latency:.2f} seconds")
        print("Response:", response.text[:150].replace("\n", " "), "\n")

    except Exception as e:
        print(f"Request {i + 1} failed: {e}")

print("-" * 40)

if latencies:
    print(f"Successful requests: {len(latencies)}/{NUM_REQUESTS}")
    print(f"Average latency: {statistics.mean(latencies):.2f} seconds")
    print(f"Minimum latency: {min(latencies):.2f} seconds")
    print(f"Maximum latency: {max(latencies):.2f} seconds")

    if len(latencies) > 1:
        print(f"Median latency: {statistics.median(latencies):.2f} seconds")
else:
    print("No successful API requests.")
