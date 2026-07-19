import os
import time
import platform
import psutil

from importlib.metadata import version

from langchain_community.callbacks import get_openai_callback

from prompt_refiner import chain
from config import llm


def refine_prompt_with_metrics(description):

    process = psutil.Process(os.getpid())

    memory_before = process.memory_info().rss / (1024 * 1024)

    cpu_before = psutil.cpu_percent(interval=None)

    start_time = time.perf_counter()

    with get_openai_callback() as cb:

        response = chain.invoke(
            {
                "description": description
            }
        )

    end_time = time.perf_counter()

    cpu_after = psutil.cpu_percent(interval=None)

    memory_after = process.memory_info().rss / (1024 * 1024)

    response_time = end_time - start_time

    memory_used = memory_after - memory_before

    tokens_per_second = (
        cb.completion_tokens / response_time
        if response_time > 0
        else 0
    )

    model_name = getattr(
        llm,
        "model_name",
        getattr(llm, "model", "Unknown")
    )

    provider = "OpenAI"

    python_version = platform.python_version()

    langchain_version = version("langchain")

    langchain_core_version = version("langchain-core")

    langchain_openai_version = version("langchain-openai")

    operating_system = f"{platform.system()} {platform.release()}"

    processor = platform.processor()

    print("\n" + "=" * 70)
    print("MODEL INFORMATION")
    print("=" * 70)

    print(f"Provider                  : {provider}")
    print(f"Model                     : {model_name}")
    print(f"Python Version            : {python_version}")
    print(f"LangChain Version         : {langchain_version}")
    print(f"LangChain Core Version    : {langchain_core_version}")
    print(f"LangChain OpenAI Version  : {langchain_openai_version}")
    print(f"Operating System          : {operating_system}")
    print(f"Processor                 : {processor}")

    print("\n" + "=" * 70)
    print("TOKEN & COST METRICS")
    print("=" * 70)

    print(f"Prompt Tokens             : {cb.prompt_tokens}")
    print(f"Completion Tokens         : {cb.completion_tokens}")
    print(f"Total Tokens              : {cb.total_tokens}")
    print(f"Successful Requests       : {cb.successful_requests}")
    print(f"Estimated Cost            : ${cb.total_cost:.8f}")

    print("\n" + "=" * 70)
    print("PERFORMANCE METRICS")
    print("=" * 70)

    print(f"Response Time             : {response_time:.3f} sec")
    print(f"Tokens / Second           : {tokens_per_second:.2f}")
    print(f"Memory Consumed           : {memory_used:.2f} MB")
    print(f"\nCPU Before                : {cpu_before:.2f}%")
    print(f"CPU After                 : {cpu_after:.2f}%")

    return response.content