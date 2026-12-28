import os
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

import gradio as gr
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

LECTURE = Path("converted.md").read_text(encoding="utf-8")

INSTRUCTIONS = f"""Ты — преподаватель, который проверяет знания студента по лекции.

Текст лекции:
---
{LECTURE}
---

Правила проверки:
1. Начни с того, что предложишь студенту проверить знания, и задай 5 вопросов:
   - 2 на знание определений;
   - 2 на понимание («объясни своими словами», «в чём разница между...»);
   - 1 на применение (пример из жизни или обратная задача).
2. Задавай ровно один вопрос за раз и жди ответа студента. Не задавай следующий,
   пока не оценил предыдущий.
3. Сверяй каждый ответ с текстом лекции, а не со своими общими знаниями.
   Отметь: что верно, что неточно, что упущено, и дай правильную формулировку
   по тексту лекции. Ставь 0, 1 или 2 балла.
4. Не подсказывай ответ до того, как студент ответил. «Не знаю» — 0 баллов,
   но обязательно покажи правильный ответ.
5. После пятого вопроса выведи итоговую сводку:
   - таблица: номер вопроса, краткая формулировка, баллы;
   - сумма баллов из 10 и однозначный вердикт: слово «Зачёт» или «Пересдать»,
     без квадратных скобок и шаблонов;
   - 2–3 темы, которые студенту стоит повторить.
6. Тон — доброжелательный, без назиданий. Обращайся к студенту на «ты».
"""

agent = Agent(
    name="Преподаватель-проверяющий",
    instructions=INSTRUCTIONS,
    model=model,
)

async def ask_agent(history):
    result = await Runner.run(agent, history)
    return result.final_output

def check_knowledge(message, chat_history):
    # Gradio хранит историю в формате [[user, bot], [user, bot], ...]
    history = []
    for user_msg, bot_msg in chat_history:
        history.append({"role": "user", "content": user_msg})
        history.append({"role": "assistant", "content": bot_msg})
    history.append({"role": "user", "content": message})
    reply = Runner.run_sync(agent, history)
    return reply.final_output

gr.ChatInterface(
    check_knowledge,
    title="Проверка знаний по лекции",
    description="Агент задаст 5 вопросов по лекции, оценит ответы и выдаст сводку.",
    examples=[["Привет, готов пройти проверку"]],
).launch(share=True)
