"""AI-асистент аналітика: Pandas рахує числа, LLM пише до них текст."""
import json
import os
import re
from getpass import getpass

import matplotlib.pyplot as plt
import pandas as pd
from google import genai
from google.genai import types
from IPython.display import Markdown, display
from pydantic import BaseModel

import prompts

# Якщо перша модель недоступна або вичерпано ліміт, пробуємо другу
MODELS = ["gemini-flash-latest", "gemini-flash-lite-latest"]


# ---------- Структура відповідей LLM ----------
class EdaReport(BaseModel):
    quality: list[str]
    insights: list[str]
    next_steps: list[str]


class Hypothesis(BaseModel):
    text: str
    how_to_check: str


class ChangeReport(BaseModel):
    what_happened: str
    main_segments: list[str]
    hypotheses: list[Hypothesis]


class Summary(BaseModel):
    headline: str
    what_happened: str
    why_important: str
    what_to_do: list[str]


# ---------- Робота з LLM ----------
def get_client():
    """Бере ключ зі змінної GEMINI_API_KEY або просить ввести його."""
    key = os.getenv("GEMINI_API_KEY") or getpass("Gemini API key: ")
    if not key.strip():
        raise ValueError("Потрібен ключ Gemini API, див. README.md")
    return genai.Client(api_key=key.strip())


def ask_llm(client, prompt, schema=None):
    """Надсилає промпт. Якщо задано schema, повертає словник, інакше текст."""
    config = types.GenerateContentConfig(temperature=0.2)
    if schema:
        config.response_mime_type = "application/json"
        config.response_schema = schema
    error = None
    for model in MODELS:
        try:
            answer = client.models.generate_content(model=model, contents=prompt, config=config).text
            return schema.model_validate_json(answer).model_dump() if schema else answer
        except Exception as e:
            error = e
    raise RuntimeError(f"LLM не відповіла: {error}")


# ---------- Перевірка на галюцинації ----------
def find_numbers(text):
    """Повертає всі числа з тексту як пари (число, скільки знаків після крапки)."""
    text = re.sub(r"(?<=\d)[ \u00a0\u202f](?=\d{3}(?!\d))", "", text)  # 1 234 -> 1234
    found = re.findall(r"\d+(?:[.,]\d+)?", text)
    return [(float(n.replace(",", ".")), len(re.split("[.,]", n)[1]) if re.search("[.,]", n) else 0) for n in found]


def check_numbers(answer, facts):
    """Шукає у відповіді LLM числа, яких немає серед порахованих фактів."""
    known = [n for n, _ in find_numbers(json.dumps(facts, ensure_ascii=False))]
    text = json.dumps(answer, ensure_ascii=False)
    return sorted({n for n, digits in find_numbers(text) if not any(round(k, digits) == n for k in known)})


def show_check(answer, facts):
    unknown = check_numbers(answer, facts)
    if unknown:
        display(Markdown(f"⚠️ **Перевірте вручну, цих чисел немає в розрахунках:** {unknown}"))
    else:
        display(Markdown("✅ Усі числа в тексті є в розрахунках Pandas."))
    return unknown


def bullets(items):
    return "\n".join(f"- {i}" for i in items)


# ---------- Функція 1. Автоматичний EDA ----------
def eda_facts(df):
    """Рахує типи, пропуски, викиди та розподіли. LLM тут не використовується."""
    if df.empty:
        raise ValueError("Таблиця порожня, аналізувати нічого")
    facts = {"rows": len(df), "columns": df.shape[1], "duplicates": int(df.duplicated().sum()), "fields": {}}
    for col in df.columns:
        s = df[col]
        f = {"type": str(s.dtype), "missing": int(s.isna().sum()), "missing_pct": round(s.isna().mean() * 100, 2), "unique": int(s.nunique())}
        if pd.api.types.is_datetime64_any_dtype(s):
            f.update(min=str(s.min()), max=str(s.max()))
        elif pd.api.types.is_numeric_dtype(s) and not col.endswith("_id"):
            q1, q3 = s.quantile([0.25, 0.75])
            border = 1.5 * (q3 - q1)
            out = int(((s < q1 - border) | (s > q3 + border)).sum())
            f.update(min=round(float(s.min()), 2), mean=round(float(s.mean()), 2), median=round(float(s.median()), 2),
                     max=round(float(s.max()), 2), outliers=out, outliers_pct=round(out / len(s) * 100, 2))
        else:
            f["top_values_pct"] = {str(k): round(float(v) * 100, 2) for k, v in s.value_counts(normalize=True).head(5).items()}
        facts["fields"][col] = f
    return facts


def auto_eda(client, df):
    facts = eda_facts(df)
    display(Markdown(f"### Автоматичний EDA\nРядків: **{facts['rows']}**, колонок: **{facts['columns']}**, дублікатів: **{facts['duplicates']}**"))
    display(pd.DataFrame(facts["fields"]).T.drop(columns="top_values_pct", errors="ignore").astype(object).fillna(""))

    numeric = [c for c, f in facts["fields"].items() if "median" in f]
    if numeric:
        df[numeric].hist(bins=30, figsize=(5 * len(numeric), 3), color="#2F6DB5")
        plt.tight_layout()
        plt.show()

    answer = ask_llm(client, prompts.EDA.format(facts=json.dumps(facts, ensure_ascii=False)), EdaReport)
    display(Markdown(f"**Якість даних**\n{bullets(answer['quality'])}\n\n**Перші висновки**\n{bullets(answer['insights'])}\n\n**Що перевірити далі**\n{bullets(answer['next_steps'])}"))
    show_check(answer, facts)
    return {"facts": facts, "answer": answer}


# ---------- Функція 2. Пояснення аномалій ----------
def change_facts(df, metric, date_col, before, after, dims, top=5):
    """Порівнює суму metric у двох періодах і рахує внесок кожного сегмента у зміну."""
    missing = [c for c in [metric, date_col, *dims] if c not in df.columns]
    if missing:
        raise ValueError(f"Немає колонок: {missing}. Доступні: {list(df.columns)}")
    day = df[date_col].dt.normalize()
    a, b = (df[day.between(*map(pd.Timestamp, period))] for period in (before, after))
    if a.empty or b.empty:
        raise ValueError("В одному з періодів немає даних, перевірте дати")

    total_a, total_b = a[metric].sum(), b[metric].sum()
    diff = total_b - total_a
    if diff == 0:
        raise ValueError("Метрика не змінилася, пояснювати нічого")
    facts = {
        "metric": metric, "period_before": before, "period_after": after,
        "total_before": round(float(total_a), 2), "total_after": round(float(total_b), 2), "change": round(float(diff), 2),
        "change_pct": round(float(diff / total_a * 100), 1), "times": round(float(total_b / total_a), 2),
        "records_before": len(a), "records_after": len(b),
        "average_before": round(float(a[metric].mean()), 2), "average_after": round(float(b[metric].mean()), 2),
        "segments": {},
    }
    for dim in dims:
        t = pd.DataFrame({"before": a.groupby(dim)[metric].sum(), "after": b.groupby(dim)[metric].sum()}).fillna(0)
        t["change"] = t["after"] - t["before"]
        t["contribution_pct"] = t["change"] / diff * 100
        t = t.sort_values("contribution_pct", ascending=False).head(top)
        facts["segments"][dim] = [{"segment": str(i), **{k: round(float(v), 2) for k, v in r.items()}} for i, r in t.iterrows()]
    return facts


def explain_change(client, df, metric, date_col, before, after, dims):
    facts = change_facts(df, metric, date_col, before, after, dims)
    display(Markdown(f"### Чому змінилася метрика {metric}\n{facts['total_before']} → {facts['total_after']} ({facts['change_pct']:+} %)"))
    fig, axes = plt.subplots(1, len(dims), figsize=(5 * len(dims), 3), squeeze=False)
    for ax, dim in zip(axes[0], dims):
        t = pd.DataFrame(facts["segments"][dim]).set_index("segment")
        display(t)
        t["contribution_pct"][::-1].plot.barh(ax=ax, color="#2F6DB5", title=f"Внесок у зміну, %: {dim}")
        ax.set_ylabel("")
    plt.tight_layout()
    plt.show()

    answer = ask_llm(client, prompts.CHANGE.format(facts=json.dumps(facts, ensure_ascii=False)), ChangeReport)
    hyp = bullets(f"{h['text']} *Як перевірити:* {h['how_to_check']}" for h in answer["hypotheses"])
    display(Markdown(f"**Що сталося.** {answer['what_happened']}\n\n**Головні сегменти**\n{bullets(answer['main_segments'])}\n\n**Гіпотези**\n{hyp}"))
    show_check(answer, facts)
    return {"facts": facts, "answer": answer}


# ---------- Функція 3. Executive summary ----------
def executive_summary(client, metrics):
    if not metrics:
        raise ValueError("Немає метрик для підсумку")
    answer = ask_llm(client, prompts.SUMMARY.format(facts=json.dumps(metrics, ensure_ascii=False)), Summary)
    display(Markdown(f"### {answer['headline']}\n**Що сталося.** {answer['what_happened']}\n\n**Чому це важливо.** {answer['why_important']}\n\n**Що робити далі**\n{bullets(answer['what_to_do'])}"))
    show_check(answer, metrics)
    return answer
