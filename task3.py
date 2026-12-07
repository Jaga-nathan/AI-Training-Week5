
import os
import json
import asyncio
import tiktoken

from dotenv import load_dotenv
from openai import AsyncOpenAI


# ==========================================
# 1. CONFIGURATION
# ==========================================

load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

MAX_TOOL_ROUNDS = 5

SYSTEM_PROMPT = """
You are a helpful customer support assistant.
Use available tools when necessary.
If a tool returns an error, explain it clearly to the user.
Do not invent order or customer information.
"""

TOKEN_BUDGET = {
    "system": 500,
    "history": 3000,
    "output": 1000
}

encoding = tiktoken.get_encoding("cl100k_base")


def count_tokens(messages):
    """Estimate tokens in a list of messages."""
    total = 0

    for message in messages:
        total += 4

        for value in message.values():
            if isinstance(value, str):
                total += len(encoding.encode(value))

    return total + 2


# ==========================================
# 2. SAMPLE CUSTOMER AND ORDER DATA
# ==========================================

orders = {
    "1001": {
        "status": "Shipped",
        "delivery_date": "2026-12-10"
    },
    "1002": {
        "status": "Processing",
        "delivery_date": "Not available"
    },
    "1003": {
        "status": "Delivered",
        "delivery_date": "2026-12-05"
    }
}

customers = {
    "C101": {
        "name": "Arun",
        "email": "arun@example.com"
    },
    "C102": {
        "name": "Priya",
        "email": "priya@example.com"
    }
}


# ==========================================
# 3. TOOL FUNCTIONS
# ==========================================

def get_order_status(order_id):

    if not isinstance(order_id, str) or not order_id.strip():
        raise ValueError("order_id must be a non-empty string")

    if order_id not in orders:
        raise ValueError(f"Order {order_id} not found")

    return orders[order_id]


def get_customer(customer_id):

    if not isinstance(customer_id, str) or not customer_id.strip():
        raise ValueError("customer_id must be a non-empty string")

    if customer_id not in customers:
        raise ValueError(f"Customer {customer_id} not found")

    return customers[customer_id]


def calculate_discount(subtotal, discount_percent):

    if isinstance(subtotal, bool) or not isinstance(subtotal, (int, float)):
        raise ValueError("subtotal must be a number")

    if isinstance(discount_percent, bool) or not isinstance(discount_percent, (int, float)):
        raise ValueError("discount_percent must be a number")

    if subtotal < 0:
        raise ValueError("subtotal cannot be negative")

    if not 0 <= discount_percent <= 100:
        raise ValueError("discount_percent must be between 0 and 100")

    discount = subtotal * discount_percent / 100
    final_price = subtotal - discount

    return {
        "original_price": round(subtotal, 2),
        "discount": round(discount, 2),
        "final_price": round(final_price, 2)
    }


# ==========================================
# 4. TOOL SCHEMAS
# ==========================================

tools = [

    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": "Get the current status and expected delivery date of an order using its order ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The customer's order ID, for example 1001."
                    }
                },
                "required": ["order_id"],
                "additionalProperties": False
            },
            "strict": True
        }
    },

    {
        "type": "function",
        "function": {
            "name": "get_customer",
            "description": "Retrieve a customer's name and email address using their customer ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {
                        "type": "string",
                        "description": "The customer's ID, for example C101."
                    }
                },
                "required": ["customer_id"],
                "additionalProperties": False
            },
            "strict": True
        }
    },

    {
        "type": "function",
        "function": {
            "name": "calculate_discount",
            "description": "Calculate the discount amount and final price for a purchase.",
            "parameters": {
                "type": "object",
                "properties": {
                    "subtotal": {
                        "type": "number",
                        "description": "Original purchase amount. Must be zero or greater."
                    },
                    "discount_percent": {
                        "type": "number",
                        "description": "Discount percentage between 0 and 100."
                    }
                },
                "required": ["subtotal", "discount_percent"],
                "additionalProperties": False
            },
            "strict": True
        }
    }
]


# ==========================================
# 5. TOOL REGISTRY
# ==========================================

tool_functions = {
    "get_order_status": get_order_status,
    "get_customer": get_customer,
    "calculate_discount": calculate_discount
}


# ==========================================
# 6. EXECUTE ONE TOOL CALL
# ==========================================

async def execute_tool_call(tool_call):

    tool_call_id = tool_call.id

    try:

        function_name = tool_call.function.name

        arguments = json.loads(tool_call.function.arguments)

        function = tool_functions.get(function_name)

        if function is None:
            raise ValueError(f"Unknown tool name: {function_name}")

        result = await asyncio.to_thread(
            function,
            **arguments
        )

        return {
            "tool_call_id": tool_call_id,
            "result": result
        }

    except Exception as error:

        return {
            "tool_call_id": tool_call_id,
            "result": {
                "error": str(error)
            }
        }


# ==========================================
# 7. REUSABLE TOOL LOOP
# ==========================================

async def run_tool_loop(client, messages):

    for round_number in range(1, MAX_TOOL_ROUNDS + 1):

        response = await client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            parallel_tool_calls=True,
            max_tokens=TOKEN_BUDGET["output"]
        )

        assistant_message = response.choices[0].message

        if not assistant_message.tool_calls:

            return assistant_message.content

        # Save the assistant tool-call message
        messages.append(
            assistant_message.model_dump(exclude_none=True)
        )

        # Execute every tool call in this round concurrently
        results = await asyncio.gather(
            *[
                execute_tool_call(tool_call)
                for tool_call in assistant_message.tool_calls
            ]
        )

        print(
            f"Tool calls in round {round_number}:",
            len(results)
        )

        # Send every result back with its matching tool_call_id
        for item in results:

            print("Tool result:", item)

            messages.append({
                "role": "tool",
                "tool_call_id": item["tool_call_id"],
                "content": json.dumps(item["result"])
            })

    return "Maximum tool rounds reached."


# ==========================================
# 8. TEST FOUR ERROR CASES
# ==========================================

class MockToolCall:

    def __init__(self, name, arguments, call_id="test_1"):

        self.id = call_id

        self.function = type(
            "Function",
            (),
            {
                "name": name,
                "arguments": json.dumps(arguments)
            }
        )()


async def test_tool_errors():

    print("\n========== FOUR ERROR TESTS ==========")

    test_cases = [

        MockToolCall(
            "get_order_status",
            {"order_id": "9999"},
            "error_1"
        ),

        MockToolCall(
            "calculate_discount",
            {"subtotal": 100, "discount_percent": 150},
            "error_2"
        ),

        MockToolCall(
            "get_customer",
            {"customer_id": "UNKNOWN"},
            "error_3"
        ),

        MockToolCall(
            "unknown_tool",
            {},
            "error_4"
        )
    ]

    for test_case in test_cases:

        result = await execute_tool_call(test_case)

        print(result)

        assert "error" in result["result"]

    print("ALL FOUR ERROR TESTS PASSED!")


# ==========================================
# 9. PROVE LLM IS STATELESS
# ==========================================

async def test_stateless(client):

    print("\n========== STATELESS TEST ==========")

    first_response = await client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "user", "content": "My secret project name is ORBIT-27."}
        ],
        max_tokens=100
    )

    print("First request:")
    print(first_response.choices[0].message.content)

    # A completely separate request with no previous history
    second_response = await client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "user", "content": "What is my secret project name?"}
        ],
        max_tokens=100
    )

    print("\nSecond independent request:")
    print(second_response.choices[0].message.content)

    print("\nThe second request does not receive the first request's history.")


# ==========================================
# 10. CONVERSATION CLASS
# ==========================================

class Conversation:

    def __init__(self, client):

        self.client = client

        self.messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            }
        ]

        self.summary = ""

        self.max_recent_messages = 8

    def get_history_tokens(self):

        return count_tokens(self.messages[1:])

    async def summarize_old_messages(self, old_messages):

        old_text = "\n".join(
            f"{message['role']}: {message['content']}"
            for message in old_messages
        )

        prompt = f"""
        Update the conversation summary.

        Existing summary:
        {self.summary}

        Older conversation:
        {old_text}

        Preserve important facts, names, IDs, dates,
        preferences, decisions and project details.

        Keep the summary concise.
        """

        response = await self.client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You summarize conversation history accurately."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens=500
        )

        self.summary = response.choices[0].message.content

    async def compact_history(self):

        before_tokens = self.get_history_tokens()

        # Keep only the most recent 8 messages in the active history.
        # Summarize older messages instead of deleting their information.
        while len(self.messages) > 1 + self.max_recent_messages:

            old_messages = self.messages[1:3]

            await self.summarize_old_messages(old_messages)

            self.messages = (
                [self.messages[0]]
                + self.messages[3:]
            )

        after_tokens = self.get_history_tokens()

        if before_tokens != after_tokens:

            print(
                f"History tokens: {before_tokens} -> {after_tokens}"
            )

            print("Older messages summarized.")

    async def ask(self, question):

        self.messages.append({
            "role": "user",
            "content": question
        })

        await self.compact_history()

        # Send the summary together with recent conversation history
        request_messages = [self.messages[0]]

        if self.summary:

            request_messages.append({
                "role": "system",
                "content": "Summary of older conversation:\n" + self.summary
            })

        request_messages.extend(self.messages[1:])

        response = await self.client.chat.completions.create(
            model=MODEL,
            messages=request_messages,
            max_tokens=TOKEN_BUDGET["output"]
        )

        answer = response.choices[0].message.content

        self.messages.append({
            "role": "assistant",
            "content": answer
        })

        return answer


# ==========================================
# 11. FIFTEEN-TURN CONVERSATION
# ==========================================

async def test_conversation(client):

    print("\n========== 15-TURN CONVERSATION ==========")

    conversation = Conversation(client)

    questions = [

        "Remember this important fact: my project name is ORBIT-27.",

        "Explain what Python is.",

        "What is machine learning?",

        "Explain artificial intelligence.",

        "What is an API?",

        "What is FastAPI?",

        "Explain SQL.",

        "What is a database?",

        "Explain cloud computing.",

        "What is deep learning?",

        "What is a neural network?",

        "Explain natural language processing.",

        "What is a chatbot?",

        "What is Generative AI?",

        "What is the project name I told you at the beginning?"
    ]

    for turn, question in enumerate(questions, start=1):

        print(f"\nTurn {turn}:")

        answer = await conversation.ask(question)

        print("Question:", question)
        print("Answer:", answer)

    print("\n========== MEMORY VERIFICATION ==========")

    print("Saved summary:")
    print(conversation.summary)

    if "ORBIT-27" in conversation.summary:
        print("EARLY FACT FOUND IN SUMMARY!")
    else:
        print("Check the summary manually for the early fact.")

    print(
        "Final active history tokens:",
        conversation.get_history_tokens()
    )


# ==========================================
# 12. MAIN PROGRAM
# ==========================================

async def main():

    # Offline error tests work without an API key
    await test_tool_errors()

    if not API_KEY or "your" in API_KEY.lower():

        print("\nValid OpenAI API key is required for live tests.")
        print("Offline error tests completed successfully.")

        return

    async with AsyncOpenAI(
        api_key=API_KEY,
        max_retries=0
    ) as client:

        await test_stateless(client)

        print("\n========== TOOL LOOP TEST ==========")

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": (
                    "Check order 1001, get customer C101, "
                    "and calculate a 10 percent discount "
                    "on a subtotal of 500."
                )
            }
        ]

        answer = await run_tool_loop(client, messages)

        print("\nFinal answer:")
        print(answer)

        await test_conversation(client)


if __name__ == "__main__":

    asyncio.run(main())
