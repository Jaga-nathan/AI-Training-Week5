
import os
import time
import asyncio
import logging

from dotenv import load_dotenv
from openai import AsyncOpenAI
from tenacity import (
    retry,
    wait_exponential,
    stop_after_attempt,
    retry_if_exception,
    RetryCallState
)


# =====================================
# 1. LOAD ENVIRONMENT VARIABLES
# =====================================

load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


# =====================================
# 2. LOGGING CONFIGURATION
# =====================================

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s"
)

logger = logging.getLogger(__name__)


# =====================================
# 3. CHECK RETRYABLE ERRORS
# =====================================

def is_retryable(exception):

    status_code = getattr(exception, "status_code", None)

    return (
        status_code == 429
        or (
            status_code is not None
            and 500 <= status_code <= 599
        )
    )


# =====================================
# 4. LOG EVERY RETRY
# =====================================

def log_retry(retry_state: RetryCallState):

    exception = retry_state.outcome.exception()

    logger.warning(
        "Attempt %s failed (%s) -> wait %.0f s",
        retry_state.attempt_number,
        getattr(exception, "status_code", "Unknown"),
        retry_state.next_action.sleep
    )


# =====================================
# 5. RETRY CONFIGURATION
# =====================================

def make_retry(sleep=asyncio.sleep):

    return retry(
        retry=retry_if_exception(is_retryable),
        wait=wait_exponential(
            multiplier=1,
            min=1,
            max=8
        ),
        stop=stop_after_attempt(5),
        before_sleep=log_retry,
        sleep=sleep,
        reraise=True
    )


# =====================================
# 6. MOCK SLEEP (NO REAL WAITING)
# =====================================

async def mock_sleep(seconds):
    pass


# =====================================
# 7. MOCK ERROR TESTING
# =====================================

class FakeAPIError(Exception):

    def __init__(self, status_code):
        self.status_code = status_code
        super().__init__(f"API Error {status_code}")


async def test_retry_behavior():

    print("\n========== MOCK RETRY TEST ==========")

    attempts = 0

    @make_retry(sleep=mock_sleep)
    async def mock_api_call():

        nonlocal attempts
        attempts += 1

        if attempts <= 2:
            raise FakeAPIError(429)

        return "Success!"

    result = await mock_api_call()

    print("Result:", result)
    print("Total attempts:", attempts)

    assert attempts == 3

    print("429 RETRY TEST PASSED!")

    # TEST 401 - SHOULD NOT RETRY

    print("\n========== MOCK 401 TEST ==========")

    unauthorized_attempts = 0

    @make_retry(sleep=mock_sleep)
    async def mock_401_call():

        nonlocal unauthorized_attempts
        unauthorized_attempts += 1

        raise FakeAPIError(401)

    try:
        await mock_401_call()

    except FakeAPIError as error:
        print("Error:", error)
        print("Total attempts:", unauthorized_attempts)

    assert unauthorized_attempts == 1

    print("401 NOT RETRIED - TEST PASSED!")


# =====================================
# 8. ASYNC OPENAI CALL WITH RETRIES
# =====================================

@make_retry()
async def ask_openai_async(client, question):

    response = await client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "user", "content": question}
        ]
    )

    answer = response.choices[0].message.content

    return answer


# =====================================
# 9. TEN QUESTIONS
# =====================================

questions = [
    "What is Artificial Intelligence?",
    "What is Machine Learning?",
    "What is Deep Learning?",
    "Explain Python programming.",
    "What is FastAPI?",
    "What is an API?",
    "What is cloud computing?",
    "What is natural language processing?",
    "Explain neural networks.",
    "What is Generative AI?"
]


# =====================================
# 10. SEQUENTIAL EXECUTION
# =====================================

async def run_sequential(client):

    print("\n========== SEQUENTIAL EXECUTION ==========")

    start = time.time()

    results = []

    for question in questions:

        try:
            answer = await ask_openai_async(client, question)
            results.append(answer)

        except Exception as error:

            print("Question failed:", question)
            print("Error:", error)

            results.append(None)

    sequential_time = time.time() - start

    print("Total questions:", len(questions))
    print("Successful:", sum(x is not None for x in results))
    print("Sequential time:", round(sequential_time, 2), "seconds")

    return sequential_time


# =====================================
# 11. PARALLEL EXECUTION
# =====================================

async def run_parallel(client):

    print("\n========== PARALLEL EXECUTION ==========")

    semaphore = asyncio.Semaphore(3)

    async def process_question(question):

        async with semaphore:

            try:
                answer = await ask_openai_async(client, question)
                return answer

            except Exception as error:

                print("Failed question:", question)
                print("Error:", error)

                return None

    start = time.time()

    results = await asyncio.gather(
        *[
            process_question(question)
            for question in questions
        ]
    )

    parallel_time = time.time() - start

    print("Total questions:", len(questions))
    print("Successful:", sum(x is not None for x in results))
    print("Parallel time:", round(parallel_time, 2), "seconds")

    return parallel_time


# =====================================
# 12. MAIN PROGRAM
# =====================================

async def main():

    # Test retry logic without API calls
    await test_retry_behavior()

    # Check real API key
    if not API_KEY or "your_" in API_KEY.lower():

        print("\nReal API key is not configured.")
        print("Mock tests completed successfully.")
        print("Skipping live API benchmark.")

        return

    async with AsyncOpenAI(
        api_key=API_KEY,
        max_retries=0
    ) as client:

        sequential_time = await run_sequential(client)

        parallel_time = await run_parallel(client)

        print("\n========== FINAL COMPARISON ==========")

        print("Sequential:", round(sequential_time, 2), "seconds")
        print("Parallel:", round(parallel_time, 2), "seconds")


if __name__ == "__main__":

    asyncio.run(main())
