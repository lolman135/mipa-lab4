import argparse
import builtins
import os
import sys

import anthropic
import pandas as pd
from pydantic import BaseModel

import prompts

MODEL = "claude-opus-5-5"
HERE = os.path.dirname(os.path.abspath(__file__))
SAFE_BUILTINS = {name: getattr(builtins, name) for name in ["len", "range", "min", "max", "sum", "abs", "round", "sorted", "list", "dict", "str", "int", "float", "bool", "zip", "enumerate"]}
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)


class Cell(BaseModel):
    table: str
    row: str
    column: str


class Issue(BaseModel):
    column: str
    problem: str
    fix: str


class EdaReport(BaseModel):
    summary: str
    quality_issues: list[Issue]
    insights: list[str]
    next_steps: list[str]


class Hypothesis(BaseModel):
    title: str
    evidence: list[Cell]
    why: str
    how_to_check: str


class Hypotheses(BaseModel):
    hypotheses: list[Hypothesis]


class PandasCode(BaseModel):
    answerable: bool
    code: str
    explanation: str


class AnomalyReport(BaseModel):
    summary: str
    drivers: list[Cell]
    hypothesis: str
    next_checks: list[str]


def api_key():
    with open(os.path.join(HERE, ".env")) as file:
        env = dict(line.strip().split("=", 1) for line in file if "=" in line)
    return env["LLM_API_KEY"]


client = anthropic.Anthropic(api_key=api_key())


def ask_llm(system, content, schema):
    response = client.beta.messages.parse(
        model=MODEL,
        max_tokens=16000,
        system=system,
        messages=[{"role": "user", "content": content}],
        output_format=schema,
        output_config={"effort": "medium"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if response.stop_reason == "refusal":
        sys.exit("Модель відмовилась відповідати на цей запит.")
    return response.parsed_output


def load(paths):
    frames = [pd.read_csv(path, dtype=str) for path in paths]
    df = frames[0]
    for other in frames[1:]:
        keys = [c for c in df.columns if c in other.columns]
        df = df.merge(other.drop_duplicates(subset=keys), on=keys, how="left")
    if df.empty:
        sys.exit("Файл порожній — аналізувати нічого.")
    for column in df.columns:
        numbers = pd.to_numeric(df[column], errors="coerce")
        if numbers.notna().sum() >= 0.9 * df[column].notna().sum():
            df[column] = numbers
    return df


def typed(df):
    df = df.copy()
    for column in df.select_dtypes(exclude=["number", "datetime"]).columns:
        dates = pd.to_datetime(df[column], format="mixed", errors="coerce")
        if dates.notna().sum() >= 0.9 * df[column].notna().sum() > 0:
            df[column] = dates
    return df


def is_id(series):
    return series.nunique() > 0.5 * len(series)


def dimensions(df):
    return [c for c in df.select_dtypes(exclude=["number", "datetime"]).columns if 2 <= df[c].nunique() <= 30]


def profile(df):
    rows = []
    for column in df.columns:
        series = df[column]
        row = {"column": column, "dtype": str(series.dtype), "missing_%": round(series.isna().mean() * 100, 2), "unique": series.nunique()}
        if pd.api.types.is_numeric_dtype(series):
            q1, q3 = series.quantile([0.25, 0.75])
            row |= {"min": series.min(), "median": series.median(), "max": series.max(), "negative": int((series < 0).sum()),
                    "outliers_iqr": int(((series < q1 - 1.5 * (q3 - q1)) | (series > q3 + 1.5 * (q3 - q1))).sum())}
        else:
            text = series.dropna().astype(str)
            row |= {"top": text.value_counts().head(5).to_dict(),
                    "variants_after_normalize": text.str.strip().str.lower().nunique(),
                    "formats": text.str.replace(r"[0-9]", "9", regex=True).str.replace(r"[^\W\d_]+", "a", regex=True).value_counts().head(4).to_dict()}
        rows.append(row)
    return pd.DataFrame(rows).set_index("column")


def tables_text(tables):
    return "\n\n".join(f"TABLE {name}\n{table.to_csv()}" for name, table in tables.items())


def lookup(tables, cell):
    try:
        return tables[cell.table].loc[cell.row, cell.column]
    except KeyError:
        return None


def print_cells(tables, cells):
    for cell in cells:
        value = lookup(tables, cell)
        mark = "✓" if value is not None else "✗ немає в даних"
        print(f"     {mark} {cell.table} / {cell.row} / {cell.column} = {value}")


def eda(df):
    stats = profile(df)
    print(f"Рядків: {len(df)}, колонок: {df.shape[1]}, повних дублікатів: {df.duplicated().sum()}\n")
    print(stats.drop(columns=["top", "formats"], errors="ignore").to_string(), "\n")
    report = ask_llm(prompts.EDA, f"Rows: {len(df)}\nDuplicates: {df.duplicated().sum()}\n\n{stats.to_csv()}", EdaReport)
    print("Висновок:", report.summary, "\n\nПроблеми якості:")
    for issue in report.quality_issues:
        mark = "" if issue.column in df.columns or issue.column == "*" else "  [✗ такої колонки немає]"
        print(f" - {issue.column}: {issue.problem} → {issue.fix}{mark}")
    print("\nПерші інсайти:", *[f" - {x}" for x in report.insights], sep="\n")
    print("\nЩо робити далі:", *[f" - {x}" for x in report.next_steps], sep="\n")


def segment_tables(df):
    data = typed(df)
    dims = dimensions(data)
    targets = [c for c in dims if data[c].nunique() <= 12]
    numeric = [c for c in data.select_dtypes("number").columns if not is_id(data[c])]
    tables = {}
    for dim in dims:
        top = data[dim].value_counts().head(15).index
        part = data[data[dim].isin(top)]
        table = part.groupby(dim).size().to_frame("rows")
        table["share_%"] = (table["rows"] / len(data) * 100).round(2)
        for target in [t for t in targets if t != dim]:
            shares = pd.crosstab(part[dim], part[target], normalize="index").mul(100).round(1)
            table = table.join(shares.add_prefix(f"{target}=").add_suffix(" %"))
        for column in numeric:
            table[f"mean {column}"] = part.groupby(dim)[column].mean().round(2)
        tables[f"by_{dim}"] = table
    dates = data.select_dtypes("datetime").columns
    if len(dates):
        month = data[dates[0]].dt.to_period("M").astype(str).rename("month")
        table = data.groupby(month).size().to_frame("rows")
        for target in targets:
            table = table.join(pd.crosstab(month, data[target], normalize="index").mul(100).round(1).add_prefix(f"{target}=").add_suffix(" %"))
        tables[f"by_month_{dates[0]}"] = table
    for table in tables.values():
        table.index = table.index.astype(str)
    return tables


def hypotheses(df):
    tables = segment_tables(df)
    print("Пораховано таблиць для аналізу:", ", ".join(tables), "\n")
    result = ask_llm(prompts.HYPOTHESES, tables_text(tables), Hypotheses)
    for number, hypothesis in enumerate(result.hypotheses, 1):
        print(f"{number}. {hypothesis.title}")
        print_cells(tables, hypothesis.evidence)
        print(f"   Чому варто перевірити: {hypothesis.why}")
        print(f"   Як перевірити: {hypothesis.how_to_check}\n")


def run_code(code, df):
    scope = {"pd": pd, "df": df.copy(), "__builtins__": SAFE_BUILTINS}
    exec(code, scope)
    return scope["result"]


def ask(df, question):
    data = typed(df)
    schema = "\n".join(f"{c}: {t}" for c, t in data.dtypes.astype(str).items())
    values = "\n".join(f"{c}: {sorted(data[c].dropna().unique().tolist())}" for c in dimensions(data))
    content = f"Columns:\n{schema}\n\nAll values of categorical columns:\n{values}\n\nSample rows:\n{data.head(5).to_csv(index=False)}\n\nQuestion: {question}"
    answer = ask_llm(prompts.ASK, content, PandasCode)
    if not answer.answerable:
        print("Не можу відповісти на основі цих даних:", answer.explanation)
        return
    for attempt in range(2):
        print("Згенерований код:\n" + "\n".join("    " + line for line in answer.code.splitlines()), "\n")
        try:
            result = run_code(answer.code, data)
            break
        except Exception as error:
            print(f"Помилка виконання: {error!r}\n")
            if attempt:
                return
            answer = ask_llm(prompts.ASK, f"{content}\n\nYour previous code:\n{answer.code}\n\nIt failed with: {error!r}. Fix it.", PandasCode)
    print("Пояснення:", answer.explanation, "\n")
    print(result.head(30).to_string() if isinstance(result, (pd.DataFrame, pd.Series)) else result)


def metric_value(frame, metric):
    kind, _, column = metric.partition(":")
    return {"count": lambda: len(frame), "nunique": lambda: frame[column].nunique(), "sum": lambda: frame[column].sum()}[kind]()


def anomaly(df, metric, date, period, where):
    data = typed(df)
    if where:
        data = data.query(where)
    start, end = (pd.Timestamp(x) for x in period.split(":"))
    end = end + pd.Timedelta(days=1)
    previous_start = start - (end - start)
    current = data[data[date].between(start, end, inclusive="left")]
    previous = data[data[date].between(previous_start, start, inclusive="left")]
    before, after = metric_value(previous, metric), metric_value(current, metric)
    if before == 0 and after == 0:
        sys.exit("За обидва періоди метрика дорівнює нулю — нема що пояснювати.")
    print(f"Метрика {metric}: попередній період {before}, поточний {after}, зміна {after - before:+} ({(after - before) / max(before, 1) * 100:+.1f}%)\n")
    tables = {}
    for dim in dimensions(data):
        rows = [{"segment": str(value), "previous": metric_value(previous[previous[dim] == value], metric), "current": metric_value(current[current[dim] == value], metric)}
                for value in data[dim].dropna().unique()]
        table = pd.DataFrame(rows).set_index("segment")
        table["change"] = table["current"] - table["previous"]
        table["share_of_total_change_%"] = (table["change"] / ((after - before) or 1) * 100).round(1)
        tables[f"by_{dim}"] = table.reindex(table["change"].abs().sort_values(ascending=False).index).head(8)
    for name, table in tables.items():
        print(name, "\n", table.to_string(), "\n")
    content = f"Metric: {metric}{' where ' + where if where else ''}\nPrevious period: {previous_start.date()} — {start.date()}, value {before}\nCurrent period: {start.date()} — {end.date()}, value {after}\n\n{tables_text(tables)}"
    report = ask_llm(prompts.ANOMALY, content, AnomalyReport)
    print("Що сталось:", report.summary, "\n\nГоловні сегменти:")
    print_cells(tables, report.drivers)
    print("\nГіпотеза:", report.hypothesis, "\n\nЩо перевірити:", *[f" - {x}" for x in report.next_checks], sep="\n")


def main():
    parser = argparse.ArgumentParser(description="AI-асистент аналітика")
    parser.add_argument("command", choices=["eda", "hypotheses", "ask", "anomaly"])
    parser.add_argument("files", nargs="+", help="CSV-файли; наступні приєднуються до першого за спільними колонками")
    parser.add_argument("-q", "--question", help="питання для ask")
    parser.add_argument("--metric", default="count", help="count | nunique:<колонка> | sum:<колонка>")
    parser.add_argument("--date", help="колонка з датою для anomaly")
    parser.add_argument("--period", help="поточний період YYYY-MM-DD:YYYY-MM-DD")
    parser.add_argument("--where", help="фільтр pandas query, наприклад \"event_name == 'purchase'\"")
    args = parser.parse_args()
    df = load(args.files)
    if args.command == "eda":
        eda(df)
    elif args.command == "hypotheses":
        hypotheses(df)
    elif args.command == "ask":
        ask(df, args.question or parser.error("для ask потрібен --question"))
    else:
        anomaly(df, args.metric, args.date or parser.error("для anomaly потрібен --date"), args.period or parser.error("для anomaly потрібен --period"), args.where)


if __name__ == "__main__":
    main()
