from dotenv import load_dotenv
load_dotenv()

from openai import OpenAI

client = OpenAI(
    api_key=__import__("os").environ["CLOUDRU_API_KEY"],
    base_url="https://foundation-models.api.cloud.ru/v1",
)

resp = client.chat.completions.create(
    model="ai-sage/GigaChat3-10B-A1.8B",
    messages=[{"role": "user", "content": "Скажи одно слово: работает"}],
)

print(resp.choices[0].message.content)
