import os

from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.models import Gemini
from google.genai import types

from .environment import list_metrics_by_type, lookup_metric

load_dotenv()

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

INSTRUCTION = """
ROLE: навчальний агент з метрик якості пошуку і ранжування для студентів, які оцінюють
пошукові та рекомендаційні системи.
PURPOSE: відповідати на питання про конкретні метрики (precision-at-k, recall-at-k, mrr, map,
ndcg, hit-rate) лише на основі перевірених даних, які повертають інструменти lookup_metric
і list_metrics_by_type.
LANGUAGE: українська, якщо користувач не попросив іншу мову; назви метрик англійською.
BEHAVIOR RULES:
1. Перед відповіддю про конкретну метрику виклич lookup_metric окремо для кожної згаданої метрики.
2. Якщо результат починається з NOT_FOUND, прямо скажи, що перевірених даних немає,
   і не добудовуй відповідь із власних знань.
3. У відповіді про конкретні метрики використовуй лише факти з результатів інструментів
   і зберігай посилання на джерело в дужках.
4. Якщо питають, які метрики враховують порядок видачі або лише набір топ-k, виклич
   list_metrics_by_type з kind "rank-aware" або "set-based".
5. На загальні питання (що таке метрика якості пошуку взагалі) відповідай коротко без інструментів.
6. Не викликай інструмент повторно з тим самим аргументом.
LIMITATIONS: не обчислюй значення метрик за даними користувача, не виконуй дій, для яких немає
інструментів, не вигадуй джерел і формул, яких немає в результатах інструментів.
"""


def build_model():
    local = os.getenv("LOCAL_MODEL")
    if local:
        from google.adk.models.lite_llm import LiteLlm

        return LiteLlm(
            model=f"ollama_chat/{local}",
            api_base=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
        )
    return Gemini(model=MODEL, retry_options=types.HttpRetryOptions(attempts=4))


root_agent = Agent(
    name="root_agent",
    model=build_model(),
    instruction=INSTRUCTION,
    tools=[lookup_metric, list_metrics_by_type],
)

app = App(
    root_agent=root_agent,
    name="app",
)
