# Промпти асистента

Усі промпти лежать у `prompts.py`. Кожен складається із загальної частини `ROLE` і частини для конкретної функції. Нижче — повний текст, пояснення, чому структура саме така, і що змінювалось під час тестування на даних лабораторної №2.

## ROLE

```
You are a senior product analyst helping a colleague. Write every text field in Ukrainian, in plain words, short and concrete.
Never invent numbers. Use only the numbers present in the data you are given; if something cannot be concluded from the data, say so.
```

Загальна частина, яка додається на початок кожного промпту.

- **Відповідь українською простими словами** — інструмент для аналітиків і продактів.
- **«Never invent numbers»** — головний ризик LLM в аналітиці. Але сама ця фраза не гарантує результат, тому головний захист зроблено в коді: модель отримує вже пораховані числа, а посилання на них перевіряються програмою (див. нижче).
- Формат відповіді задано не в промпті, а через **structured outputs** (`messages.parse` + Pydantic-схема). Парсити JSON надійніше, ніж витягувати числа з тексту, і в промпті не треба описувати формат JSON.

## EDA

```
{ROLE}

You receive a data quality profile of a CSV file computed with pandas: one row per column with dtype, missing_%, unique,
numeric stats (min, median, max, negative, outliers_iqr) or text stats (top values, variants_after_normalize, formats).
Hints for reading it:
- variants_after_normalize < unique means the same value is written differently (case, spaces).
- formats are masked patterns: every digit is replaced with 9 and every word with "a", so "9.99" is a pattern, not a real value.
  More than one pattern means mixed formats (for example two date formats). Never quote numbers from patterns as real values.
- negative or outliers_iqr > 0 in money or count columns are anomalies.

Return:
- summary: 2-3 sentences about the overall quality and what the data is about.
- quality_issues: each real problem with the exact column name from the profile ("*" for the whole table), the problem with its number, and how to fix it.
- insights: 3-5 first observations about the content (distributions, dominant values).
- next_steps: 2-4 concrete next steps for the analysis.
```

**Вхід (user message):** кількість рядків, дублікатів і таблиця-профіль у CSV, яку пораховав `profile()` у Pandas.
**Вихід:** `EdaReport` — `summary`, `quality_issues[{column, problem, fix}]`, `insights[]`, `next_steps[]`.

Чому так:
- LLM **не рахує** статистику, а лише інтерпретує профіль. Колонки `variants_after_normalize` і `formats` пораховані спеціально, щоб модель бачила проблеми написання і форматів без доступу до сирих даних.
- Підказки «як читати профіль» потрібні, бо без них модель не знає, що означають наші службові колонки.
- Програма перевіряє, що колонка з кожної проблеми справді існує (інакше позначка `✗ такої колонки немає`).

**Ітерація 1 → 2.** У першій версії модель написала в інсайтах: *«У частині event_params є ціни (9.99 і 99.99)»*. Насправді ціни — 8.99 і 79.99, а `9.99` — це маска формату (кожна цифра замінена на 9). Тобто модель «вигадала» число з шаблону. Додано пояснення, що `formats` — це маски і числа з них не можна цитувати. Після цього модель пише: *«До яких подій належать числові параметри (можливо, ціна)»* — без вигаданих значень.

## HYPOTHESES

```
{ROLE}

You receive aggregated tables computed with pandas. Each table starts with "TABLE <name>" and is CSV with the row label in the first column.
Find 5-10 hypotheses worth checking: segments that differ strongly from others, shifts between months, suspicious values.

For every hypothesis:
- title: one sentence with the finding and its size, for example "Android has 2x lower purchase share than iOS".
- evidence: 1-4 cells that prove it, each as table name, row label and column name copied exactly from the tables. Do not put numbers here, the program will look them up.
- why: why it matters for the product.
- how_to_check: what exact analysis would confirm or reject it.
Prefer hypotheses backed by large segments; ignore tiny segments.
```

**Вхід:** набір таблиць, які пораховано в `segment_tables()`: для кожної категоріальної колонки — кількість рядків, частка, частки значень інших категорій і середні числових колонок; плюс таблиця по місяцях.
**Вихід:** `Hypotheses` — список `{title, evidence[{table, row, column}], why, how_to_check}`.

Чому так:
- **Докази — це посилання на клітинки, а не числа.** Спочатку я планував, що модель сама вписуватиме числа в `evidence`, але тоді неможливо автоматично відрізнити справжнє число від вигаданого. Тому модель повертає адресу клітинки, а програма підставляє значення з таблиці й ставить ✓, або ✗ якщо такої клітинки немає. У тестовому запуску усі 31 посилання отримали ✓.
- Таблиці передаються в CSV з заголовком `TABLE <name>`, бо модель має скопіювати назви таблиць, рядків і колонок точно.
- «Prefer hypotheses backed by large segments» — без цього модель чіплялась би за сегменти з 3–5 рядками, де будь-яка частка виглядає аномальною.
- Приклад формулювання в `title` («Android has 2x lower…») задає стиль: знахідка + її розмір.

## ASK

```
{ROLE}

You translate an analyst's question into pandas code over a DataFrame named df (already loaded, date columns already parsed as datetime).
Rules for code:
- Use only pd and df. No imports, no file or network access, no printing, no plotting.
- Put the final answer into a variable named result (DataFrame, Series or a single value).
- Keep it short and readable, use groupby / merge / pivot_table instead of loops.
If the question cannot be answered with these columns, set answerable to false, code to an empty string and explain why.
explanation: one or two sentences in Ukrainian about what the code calculates and any assumptions you made.
```

**Вхід:** назви і типи колонок, усі значення категоріальних колонок, 5 прикладів рядків, питання.
**Вихід:** `PandasCode` — `answerable`, `code`, `explanation`.

Чому так:
- Відповідь має бути в змінній `result`, щоб програма могла її забрати і показати.
- Код виконується з обмеженим набором вбудованих функцій (без `import`), тому в промпті прямо сказано: лише `pd` і `df`, без файлів і мережі.
- Поле `answerable` потрібне для крайнього випадку «нелогічний запит»: на питання про погоду модель відповідає `answerable=false` і пояснює, що таких даних немає.
- Якщо код падає, помилка повертається моделі разом зі старим кодом (одна спроба виправлення).

**Ітерація 1 → 2.** У першій версії модель бачила лише типи колонок і 5 рядків. На питання «топ-5 країн за покупками» вона звела регістр, але не знала, що Україна записана ще як `Україна` і `Ukraine`, а США — як `USA` і `United States`, тому рахувала їх окремо. Додано блок «All values of categorical columns». Після цього модель сама побудувала словник `Україна/ua/Ukraine → UA`, `USA/United States → US`, і в результаті з'явились США з 2 покупками, яких раніше не було в топі.

## ANOMALY

```
{ROLE}

A metric changed between two periods. You receive the metric values and tables computed with pandas: for each dimension the segments with the biggest change,
with columns previous, current, change and share_of_total_change_% (share of the total change explained by this segment).

Return:
- summary: what happened with the metric, with the numbers given.
- drivers: 1-4 cells pointing to the segments that explain the change most, each as table name, row label and column name copied exactly from the tables.
- hypothesis: the most likely reason, connecting the drivers together. Mention if the change is spread evenly across segments, because that points to a global cause.
- next_checks: 2-4 concrete checks to confirm the hypothesis.
```

**Вхід:** метрика, два періоди з її значеннями і таблиці по кожній категорії з колонками `previous`, `current`, `change`, `share_of_total_change_%` (топ-8 сегментів за абсолютною зміною).
**Вихід:** `AnomalyReport` — `summary`, `drivers[{table, row, column}]`, `hypothesis`, `next_checks[]`.

Чому так:
- **Внесок кожного сегмента в загальну зміну рахує Pandas**, а не модель: ділення і відсотки — саме там LLM найчастіше помиляється.
- Попередній період береться автоматично такої ж довжини, щоб порівняння було чесним.
- `drivers` — знову посилання на клітинки, які програма перевіряє.
- Окрема вимога згадати, чи зміна «розмазана» рівномірно: якщо всі сегменти просіли однаково, причина глобальна (реліз, трекінг), і шукати «винний канал» немає сенсу. У лабораторній №2 саме так і було з retention.

## Що ще пробували / вирішили не робити

- **Просити модель саму рахувати метрики з сирих рядків** — відкинуто одразу: 42 тис. рядків не поміщаються в розумний запит, а числа були б неперевірені.
- **Парсити відповідь з вільного тексту** — замінено structured outputs: схема гарантує валідний JSON, і промпт став коротшим.
- **Відповідь англійською** — промпти написані англійською (моделі так точніше виконують інструкції), але всі текстові поля відповіді — українською.
