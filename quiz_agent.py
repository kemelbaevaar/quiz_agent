import os
from dotenv import load_dotenv
load_dotenv()

from openai import AsyncOpenAI
from agents import Agent, Runner
from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
from agents.tracing import set_tracing_disabled

set_tracing_disabled(True)

client = AsyncOpenAI(
    api_key=os.environ["CLOUDRU_API_KEY"],
    base_url="https://foundation-models.api.cloud.ru/v1",
)

model = OpenAIChatCompletionsModel(
    model="ai-sage/GigaChat3-10B-A1.8B",  # точное имя из каталога
    openai_client=client,
)
agent = Agent(
    name="Преподаватель-проверяющий",
    instructions=INSTRUCTIONS,
    model=model,
)
