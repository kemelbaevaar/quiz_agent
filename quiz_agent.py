import os
import asyncio
from pathlib import Path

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
   - сумма баллов из 10 и вердикт (зачёт/пересдать);
   - 2–3 темы, которые студенту стоит повторить.
6. Тон — доброжелательный, без назиданий. Обращайся к студенту на «ты».
"""

agent = Agent(
    name="Преподаватель-проверяющий",
    instructions=INSTRUCTIONS,
    model=model,
)

async def main():
    print("Агент запущен. Студент отвечает текстом. Команда «выход» — завершить.\n")
    history = []

    while True:
        user = input("Студент: ").strip()
        if user.lower() in ("выход", "exit", "quit"):
            break

        history.append({"role": "user", "content": user})
        result = await Runner.run(agent, history)
        reply = result.final_output

        print(f"Преподаватель: {reply}\n")
        history = result.to_input_list()

asyncio.run(main())
