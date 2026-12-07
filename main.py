
import os
import json
import time
from datetime import date, datetime

import tiktoken
from dotenv import load_dotenv
from openai import OpenAI
from anthropic import Anthropic

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# =====================================
# 1. LOAD ENVIRONMENT VARIABLES
# =====================================

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
ANTHROPIC_MODEL = os.getenv(
    "ANTHROPIC_MODEL", "claude-sonnet-4-5"
)

MAX_INPUT_TOKENS = int(os.getenv("MAX_INPUT_TOKENS", "6000"))

if not OPENAI_API_KEY or not ANTHROPIC_API_KEY:
    raise ValueError("API keys are missing from .env")

openai_client = OpenAI(api_key=OPENAI_API_KEY)
claude_client = Anthropic(api_key=ANTHROPIC_API_KEY)

app = FastAPI(title="Company Chat Service")

LOG_FILE = "logs/usage.jsonl"
os.makedirs("logs", exist_ok=True)

print("ENV FILE:", os.path.abspath(".env"))

print("OPENAI KEY LOADED:", bool(os.getenv("OPENAI_API_KEY")))

print(
    "OPENAI KEY IS PLACEHOLDER:",
    os.getenv("OPENAI_API_KEY", "").startswith("sk-your-")
)

# =====================================
# 2. TOKEN COUNTING
# =====================================

def count_tokens(messages):

    encoding = tiktoken.get_encoding("cl100k_base")

    text = ""

    for message in messages:
        text += str(message.get("role", "")) + " "
        text += str(message.get("content", "")) + " "

    tokens = len(encoding.encode(text))

    return tokens

# =====================================
# 3. COST CALCULATION
# =====================================

def calculate_cost(provider, input_tokens, output_tokens):

    if provider == "openai":

        input_rate = float(os.getenv("OPENAI_INPUT_RATE", "0"))
        output_rate = float(os.getenv("OPENAI_OUTPUT_RATE", "0"))

    else:

        input_rate = float(os.getenv("ANTHROPIC_INPUT_RATE", "0"))
        output_rate = float(os.getenv("ANTHROPIC_OUTPUT_RATE", "0"))

    cost = (
        input_tokens * input_rate
        + output_tokens * output_rate
    ) / 1_000_000

    return round(cost, 8)

# =====================================
# 4. LOG API USAGE
# =====================================

def log_usage(provider, model, input_tokens, output_tokens):

    cost = calculate_cost(
        provider,
        input_tokens,
        output_tokens
    )

    record = {
        "date": date.today().isoformat(),
        "timestamp": datetime.now().isoformat(),
        "provider": provider,
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "cost_usd": cost
    }

    with open(LOG_FILE, "a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")

    return record

# =====================================
# 5. OPENAI API CALL
# =====================================

def ask_openai(prompt):

    messages = [
        {"role": "user", "content": prompt}
    ]

    tokens = count_tokens(messages)

    if tokens > MAX_INPUT_TOKENS:
        raise ValueError("Input token limit exceeded!")

    start = time.time()

    response = openai_client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=messages
    )

    answer = response.choices[0].message.content

    input_tokens = response.usage.prompt_tokens
    output_tokens = response.usage.completion_tokens

    usage = log_usage(
        "openai",
        response.model,
        input_tokens,
        output_tokens
    )

    print("\nOPENAI ANSWER:")
    print(answer)

    print("Model:", response.model)
    print("Input tokens:", input_tokens)
    print("Output tokens:", output_tokens)
    print("Total tokens:", usage["total_tokens"])
    print("Cost USD:", usage["cost_usd"])
    print("Time:", round(time.time() - start, 2), "seconds")

    return answer

# =====================================
# 6. CLAUDE API CALL
# =====================================

def ask_claude(prompt, system):

    messages = [
        {"role": "user", "content": prompt}
    ]

    tokens = count_tokens(
        [{"role": "system", "content": system}] + messages
    )

    if tokens > MAX_INPUT_TOKENS:
        raise ValueError("Input token limit exceeded!")

    start = time.time()

    response = claude_client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=1024,
        system=system,
        messages=messages
    )

    answer = ""

    for block in response.content:
        if block.type == "text":
            answer += block.text

    input_tokens = response.usage.input_tokens
    output_tokens = response.usage.output_tokens

    usage = log_usage(
        "anthropic",
        response.model,
        input_tokens,
        output_tokens
    )

    print("\nCLAUDE ANSWER:")
    print(answer)

    print("Model:", response.model)
    print("Input tokens:", input_tokens)
    print("Output tokens:", output_tokens)
    print("Total tokens:", usage["total_tokens"])
    print("Cost USD:", usage["cost_usd"])
    print("Time:", round(time.time() - start, 2), "seconds")

    return answer

# =====================================
# 7. STREAMING REQUEST MODEL
# =====================================

class ChatRequest(BaseModel):
    prompt: str

# =====================================
# 8. OPENAI STREAMING API
# =====================================

@app.post("/chat/stream")
def chat_stream(request: ChatRequest):

    messages = [
        {"role": "user", "content": request.prompt}
    ]

    tokens = count_tokens(messages)

    if tokens > MAX_INPUT_TOKENS:
        raise HTTPException(
            status_code=400,
            detail="Input token limit exceeded!"
        )

    def generate():

        input_tokens = tokens
        output_tokens = 0

        try:

            stream = openai_client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=messages,
                stream=True,
                stream_options={"include_usage": True}
            )

            for chunk in stream:

                if chunk.choices:
                    content = chunk.choices[0].delta.content

                    if content:
                        output_tokens += len(
                            tiktoken.get_encoding(
                                "cl100k_base"
                            ).encode(content)
                        )

                        yield "data: " + json.dumps({
                            "token": content
                        }) + "\n\n"

                if chunk.usage:
                    input_tokens = chunk.usage.prompt_tokens
                    output_tokens = chunk.usage.completion_tokens

            log_usage(
                "openai",
                OPENAI_MODEL,
                input_tokens,
                output_tokens
            )

            yield "event: done\ndata: {}\n\n"

        except Exception as error:

            yield "event: error\ndata: " + json.dumps({
                "message": str(error)
            }) + "\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )

# =====================================
# 9. TODAY'S USAGE API
# =====================================

@app.get("/usage")
def get_usage():

    today = date.today().isoformat()

    total_input = 0
    total_output = 0
    total_cost = 0.0

    if os.path.exists(LOG_FILE):

        with open(LOG_FILE, "r", encoding="utf-8") as file:

            for line in file:

                record = json.loads(line)

                if record["date"] == today:

                    total_input += record["input_tokens"]
                    total_output += record["output_tokens"]
                    total_cost += record["cost_usd"]

    return {
        "date": today,
        "input_tokens": total_input,
        "output_tokens": total_output,
        "total_tokens": total_input + total_output,
        "total_cost_usd": round(total_cost, 8)
    }

# =====================================
# 10. TEST OPENAI AND CLAUDE
# =====================================

if __name__ == "__main__":

    question = "What is Artificial Intelligence?"

    ask_openai(question)

    ask_claude(
        question,
        "You are a helpful AI assistant."
    )