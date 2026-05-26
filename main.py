import os
import argparse
from dotenv import load_dotenv

load_dotenv()
api_key = os.environ.get("GEMINI_API_KEY")
if api_key is None:
    raise RuntimeError("Gemini API Key not found on .env load")

from google import genai
from google.genai import types

client = genai.Client(api_key=api_key)

def generate_content(userPrompt: str):
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=userPrompt
    )
    return response

def main():
    parser = argparse.ArgumentParser(description="Chatbot")
    parser.add_argument("user_prompt", type=str, help="User prompt")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")
    args = parser.parse_args()

    messages: list[types.Content] = [
        types.Content(role="user", parts=[types.Part(text=args.user_prompt)])
    ]
    response = generate_content(messages)

    if response.usage_metadata is None:
        raise RuntimeError("API request failed, invalid response.")

    if args.verbose:
        print(f"User prompt: {args.user_prompt}")
        print(f"Prompt tokens: {response.usage_metadata.prompt_token_count}\nResponse tokens: {response.usage_metadata.candidates_token_count}")
    print(f"Response: {response.text}")

if __name__ == "__main__":
    main()
