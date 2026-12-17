import concurrent.futures
import inspect
import json
import math
import os
import re
import tomllib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union, get_args, get_origin, get_type_hints
import numpy as np
import openai
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
FALLBACK_MODEL_IDS = ("openai/gpt-oss-20b", "qwen/qwen3.8-27b")
PATENT_ID_HINTS = frozenset({"publicationnumber", "publicationno", "patentnumber", "patentno", "patentid", "docid", "documentnumber"})


def get_groq_client() -> Any:
    """Retrieve or initialize Groq or OpenRouter client based on API key format."""
    api_key = None
    try:
        if "GROQ_API_KEY" in st.secrets:
            api_key = st.secrets["GROQ_API_KEY"]
    except Exception:
        pass

    if not api_key:
        api_key = os.getenv("GROQ_API_KEY")

    if not api_key and os.path.exists("secrets.toml"):
        try:
            with open("secrets.toml", "rb") as f:
                secrets_dict = tomllib.load(f)
                api_key = secrets_dict.get("GROQ_API_KEY")
        except Exception:
            pass

    if api_key and str(api_key).strip():
        k = str(api_key).strip()
        base_url = (
            "https://openrouter.ai/api/v1"
            if k.startswith("sk-or-v1")
            else "https://api.groq.com/openai/v1"
        )
        return openai.OpenAI(base_url=base_url, api_key=k)
    return None

groq_client = get_groq_client()

def get_default_model(client) -> str:
    """Select the appropriate default model based on the active client."""
    if client and hasattr(client, 'base_url') and 'openrouter' in str(client.base_url):
        return "openai/gpt-oss-20b"
    return "openai/gpt-oss-20b"

def normalize_organisation(name: Any) -> str:
    """Generic organisation name normalisation."""
    if pd.isna(name):
        return "Unknown"
    name = str(name).upper().strip()
    name = name.replace("&", " AND ")
    name = re.sub(r"[^A-Z0-9\s]", " ", name)
    suffixes = (r"KABUSHIKI\s+KAISHA", r"INCORPORATED", r"CORPORATION", r"COMPANY",
                r"LIMITED", r"PRIVATE\s+LIMITED", r"GMBH", r"SAS", r"SPA", r"PTE",
                r"PLC", r"LLC", r"LP", r"LTD", r"INC", r"CORP", r"CO", r"AB",
                r"OY", r"AG", r"SE", r"KK", r"S\s*A", r"N\s*V", r"B\s*V")
    changed = True
    while changed:
        changed = False
        for suffix in suffixes:
            cleaned, count = re.subn(rf"(?:[,\s]+){suffix}[.]?$", "", name)
            if count:
                name, changed = cleaned.strip(" ,."), True
                break
    name = re.sub(r"^THE\s+", "", name)
    return " ".join(name.split()).strip()


def _owner_correction(name: Any) -> str:
    if pd.isna(name):
        return "Unknown"
    corrections = st.session_state.get("company_name_corrections", {})
    raw = str(name).strip()
    return str(corrections.get(raw, raw))


def _is_company_column(col: Any) -> bool:
    name = re.sub(r"[^a-z]", "", str(col).lower())
    if any(token in name for token in ("type", "country", "city", "region", "address", "status")):
        return False
    return bool(re.search(r"(?:assignees?|applicants?|owners?|companies|company|organisations?|organizations?)(?:(?:full)?names?)?$", name))


def _find_owner_column(df: pd.DataFrame) -> Optional[str]:
    return next((col for col in df.columns if _is_company_column(col)), None)


def _ranking_counts(df: pd.DataFrame, col: str) -> pd.Series:
    """Count values; owner fields are split on multi-owner delimiters without merging names."""
    series = df[col].dropna()
    if not _is_company_column(col):
        return series.value_counts()
    owners = series.map(_split_analysis_values)
    exploded = pd.Series([owner for group in owners for owner in group if owner.strip()])
    exploded = exploded.map(_owner_correction)
    counts = exploded.value_counts()
    counts.index.name = col
    return counts


def company_name_suggestions(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """List possible suffix-based owner-name merges for analyst review only."""
    names = [name for value in df[col].dropna() for name in _split_analysis_values(value) if name.strip()]
    counts = pd.Series(names).value_counts()
    rows = []
    for suggested, group in pd.Series(names).groupby(pd.Series(names).map(normalize_organisation)):
        variants = sorted(group.unique())
        if suggested and len(variants) > 1:
            for variant in variants:
                rows.append({"Original name": variant, "Suggested cleaned name": suggested,
                             "Records": int(counts.get(variant, 0)), "Apply correction": False})
    return pd.DataFrame(rows, columns=["Original name", "Suggested cleaned name", "Records", "Apply correction"])


def classify_column(df: pd.DataFrame, col: str) -> str:
    """
    Classify a column into one of: date, numeric, category, text, id.

    Uses pd.api.types.is_string_dtype() instead of dtype == 'object'
    to correctly handle both legacy object columns AND the modern
    pandas StringDtype ('str') that read_excel now returns.
    """
    series = df[col]
    n = len(df)
    if n == 0:
        return "other"

    # 1. Datetime
    if pd.api.types.is_datetime64_any_dtype(series):
        return "date"
    # 2. Numeric
    if pd.api.types.is_numeric_dtype(series):
        if series.nunique() <= 20:
            return "category"
        if series.nunique() / n > 0.9:
            return "id"
        return "numeric"

    # 3. String-like (handles both object AND StringDtype)
    if pd.api.types.is_string_dtype(series):
        non_null = series.dropna()
        if len(non_null) == 0:
            return "other"

        avg_len = non_null.astype(str).str.len().mean()
        nunique = series.nunique()
        ratio = nunique / n

        # Long text (abstracts, claims, descriptions)
        if avg_len > 80:
            return "text"

        # Almost all unique + short → ID column
        if ratio > 0.9 and avg_len < 40:
            return "id"

        # Low-to-medium cardinality → category (the main workhorse)
        if nunique <= 500 or ratio < 0.4:
            return "category"

        # Higher cardinality but still useful for faceting
        if nunique <= 1500:
            return "category"

        return "text"

    return "other"


# TOOL LAYER: ANALYSIS FUNCTIONS

@dataclass
class ToolResult:
    value: Any
    row_ids: List[int]
    description: str
    chart_type: str
    summary: str
    warnings: List[str] = field(default_factory=list)
    analysis_size: Optional[int] = None
    tool_name: Optional[str] = None
    tool_arguments: Dict[str, Any] = field(default_factory=dict)
    records_by_dataset: Dict[str, List[Any]] = field(default_factory=dict)


def add_small_sample_warning(result: ToolResult, sample_size: int) -> ToolResult:
    """Attach a consistent caution when an analysis uses a very small dataset."""
    if result.analysis_size is not None:
        sample_size = result.analysis_size
    elif result.row_ids and len(result.row_ids) < sample_size:
        sample_size = len(result.row_ids)
    if 0 < sample_size < 30:
        warning = (f"Small sample: this analysis uses {sample_size} record(s). "
                   "Treat rankings and percentages as descriptive, not representative.")
        if warning not in result.warnings:
            result.warnings.append(warning)
    return result


def tool_count_records(df: pd.DataFrame) -> ToolResult:
    n = len(df)
    return ToolResult(n, df.index.tolist(), "Total record count",
                      "metric", f"The dataset contains **{n}** records.")


def tool_distribution(df: pd.DataFrame, col: str) -> ToolResult:
    counts = _ranking_counts(df, col)
    if counts.empty:
        return ToolResult(counts, [], f"Distribution of {col}", "bar",
                          "No data available.")
    top = counts.index[0]
    top_n = counts.iloc[0]
    pct = top_n / len(df) * 100
    return ToolResult(
        counts, df.index.tolist(), f"Distribution of {col}", "bar",
        f"**{top}** is the most common value in **{col}** with **{top_n}** "
        f"records ({pct:.1f}%). There are **{len(counts)}** unique values.")


def tool_top_n(df: pd.DataFrame, col: str, n: int = 10) -> ToolResult:
    top = _ranking_counts(df, col).head(n)
    if top.empty:
        return ToolResult(top, [], f"Top {n} in {col}", "bar", "No data.")
    leader = top.index[0]
    count = top.iloc[0]
    share = count / len(df) * 100 if len(df) > 0 else 0
    return ToolResult(
        top, df.index.tolist(), f"Top {n} in {col}", "bar",
        f"The leader in **{col}** is **{leader}** with **{count}** records "
        f"(**{share:.1f}%** of the dataset).")


def tool_bottom_n(df: pd.DataFrame, col: str, n: int = 10) -> ToolResult:
    bottom = _ranking_counts(df, col).tail(n).sort_values(ascending=True)
    if bottom.empty:
        return ToolResult(bottom, [], f"Bottom {n} in {col}", "bar", "No data.")
    return ToolResult(
        bottom, df.index.tolist(), f"Rarest {n} values in {col}", "bar",
        f"The **{n} least common** values in **{col}** range from "
        f"**{bottom.index[0]}** ({bottom.iloc[0]}) to "
        f"**{bottom.index[-1]}** ({bottom.iloc[-1]}). "
        f"These niche entries may represent emerging players or rare categories.")


def tool_concentration(df: pd.DataFrame, col: str) -> ToolResult:
    counts = _ranking_counts(df, col)
    if counts.empty:
        return ToolResult(counts, [], f"Concentration of {col}", "pie", "No data.")
    top_share = counts.iloc[0] / len(df) * 100
    top5_share = counts.head(5).sum() / len(df) * 100
    if top_share > 50:
        status = "highly concentrated"
    elif top5_share > 50:
        status = "moderately concentrated"
    else:
        status = "well-distributed"
    return ToolResult(
        counts.head(10), df.index.tolist(), f"Concentration in {col}", "pie",
        f"The **{col}** landscape is **{status}**. The top entity holds "
        f"**{top_share:.1f}%**, and the top 5 hold **{top5_share:.1f}%** combined.")


def tool_unique_count(df: pd.DataFrame, col: str) -> ToolResult:
    nu = df[col].nunique()
    nmiss = df[col].isna().sum()
    return ToolResult(
        nu, df.index.tolist(), f"Unique values in {col}", "metric",
        f"**{col}** has **{nu}** unique values across **{len(df)}** records "
        f"(with **{nmiss}** missing).")


def tool_cooccurrence(df: pd.DataFrame, col_a: str, col_b: str) -> ToolResult:
    # Limit to top values for readability
    values_a = df[col_a].map(lambda v: pd.NA if pd.isna(v) else _owner_correction(v)) if _is_company_column(col_a) else df[col_a]
    values_b = df[col_b].map(lambda v: pd.NA if pd.isna(v) else _owner_correction(v)) if _is_company_column(col_b) else df[col_b]
    top_a = values_a.value_counts().head(12).index
    top_b = values_b.value_counts().head(12).index
    mask = values_a.isin(top_a) & values_b.isin(top_b)
    ct = pd.crosstab(values_a[mask], values_b[mask])
    if ct.empty:
        return ToolResult(ct, [], f"Co-occurrence: {col_a} × {col_b}",
                          "heatmap", "No overlapping data.")
    s = ct.stack()
    best = s.idxmax()
    return ToolResult(
        ct, df.index.tolist(), f"Co-occurrence: {col_a} × {col_b}", "heatmap",
        f"The strongest link is between **{best[0]}** ({col_a}) and "
        f"**{best[1]}** ({col_b}) with **{s.max()}** shared records.")


def tool_trend(df: pd.DataFrame, date_col: Optional[str] = None) -> ToolResult:
    if not date_col:
        date_col = _find_date_col(df)
    if not date_col or date_col not in df.columns:
        return ToolResult(pd.DataFrame(), [], "Filing trend", "trend",
                          "No date column found in the dataset.")
    tmp = df.copy()
    tmp['_year'] = _year_values(tmp[date_col])
    tmp = tmp.dropna(subset=['_year'])
    tmp['_year'] = tmp['_year'].astype(int)
    trend = tmp.groupby('_year').size().reset_index(name='count')
    if trend.empty:
        return ToolResult(trend, [], "Filing trend", "trend", "No temporal data.")
    start_year, end_year = int(trend['_year'].min()), int(trend['_year'].max())
    trend = (trend.set_index('_year').reindex(range(start_year, end_year + 1), fill_value=0)
             .rename_axis('_year').reset_index())
    peak = trend.loc[trend['count'].idxmax()]
    return ToolResult(
        trend, tmp.index.tolist(), "Filing trend over time", "trend",
        f"Dataset filing years span **{int(trend['_year'].min())}–{int(trend['_year'].max())}**. "
        f"Latest year shown: **{int(trend.iloc[-1]['_year'])}** with "
        f"**{int(trend.iloc[-1]['count'])}** filings. Peak activity was in "
        f"**{int(peak['_year'])}** with **{int(peak['count'])}** filings.")


def tool_trend_by_facet(df: pd.DataFrame, date_col: str, facet: str) -> ToolResult:
    tmp = df.copy()
    tmp['_year'] = _year_values(tmp[date_col])
    tmp = tmp.dropna(subset=['_year'])
    tmp['_year'] = tmp['_year'].astype(int)
    top_facets = tmp[facet].value_counts().head(5).index.tolist()
    tmp = tmp[tmp[facet].isin(top_facets)]
    trend = tmp.groupby(['_year', facet]).size().reset_index(name='count')
    if trend.empty:
        return ToolResult(trend, [], f"Trend by {facet}", "trend_facet",
                          "No temporal data.")
    all_years = _year_values(df[date_col]).dropna().astype(int)
    start_year, end_year = int(all_years.min()), int(all_years.max())
    full_index = pd.MultiIndex.from_product(
        [range(start_year, end_year + 1), top_facets], names=['_year', facet]
    )
    trend = (trend.set_index(['_year', facet]).reindex(full_index, fill_value=0)
             .reset_index())
    peak_year = trend.groupby('_year')['count'].sum().idxmax()
    return ToolResult(
        trend, tmp.index.tolist(), f"Trend by {facet} over time", "trend_facet",
        f"Dataset filing years span **{int(trend['_year'].min())}–{int(trend['_year'].max())}**. "
        f"Peak year is **{int(peak_year)}**. Showing trends for top 5 "
        f"**{facet}** values.")


def tool_yoy_growth(df: pd.DataFrame, date_col: Optional[str] = None) -> ToolResult:
    if not date_col:
        date_col = _find_date_col(df)
    if not date_col or date_col not in df.columns:
        return ToolResult(pd.DataFrame(), [], "YoY growth", "growth",
                          "No date column found in the dataset.")
    tmp = df.copy()
    tmp['_year'] = _year_values(tmp[date_col])
    tmp = tmp.dropna(subset=['_year'])
    tmp['_year'] = tmp['_year'].astype(int)
    yearly = tmp.groupby('_year').size().reset_index(name='count').sort_values('_year')
    yearly['growth_pct'] = yearly['count'].pct_change() * 100
    if len(yearly) < 2:
        return ToolResult(yearly, [], "YoY growth", "growth",
                          "Not enough data for growth calculation.")
    latest = yearly.iloc[-1]
    prev = yearly.iloc[-2]
    g = latest['growth_pct']
    direction = "increased" if g > 0 else "decreased"
    return ToolResult(
        yearly, tmp.index.tolist(), "Year-over-year growth", "growth",
        f"From **{int(prev['_year'])}** → **{int(latest['_year'])}**, "
        f"filings {direction} by **{abs(g):.1f}%** "
        f"({int(prev['count'])} → {int(latest['count'])}). "
        f"Dataset years span **{int(yearly['_year'].min())}–{int(yearly['_year'].max())}**.")


def categorize_claims(claim_text: str) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], str, str, List[Dict[str, Any]]]:
    """
    Parses patent claims text, identifies individual claims, and divides them
    into Independent Claims and Dependent Claims, and groups them into
    independent claim families (claim trees).

    Returns:
        (independent_claims, dependent_claims, independent_text, dependent_text, claim_trees)
    """
    if not claim_text or not isinstance(claim_text, str) or not claim_text.strip():
        return [], [], "", "", []

    claim_pattern = re.compile(
        r'(?:^|\n)\s*(?:(?:\[?\s*claims?\s*|\(?)\s*(\d+)\s*[\]\)\.\:\-]\s+)',
        re.IGNORECASE
    )

    matches = list(claim_pattern.finditer(claim_text))
    if not matches:
        clean_text = claim_text.strip()
        single_claim = [{"number": 1, "text": clean_text, "parent": None, "full": f"Claim 1: {clean_text}"}]
        tree = [{"indep_num": 1, "indep_text": clean_text, "dep_claims": []}]
        return single_claim, [], f"Claim 1: {clean_text}", "", tree

    claims = []
    for i, m in enumerate(matches):
        c_num = int(m.group(1))
        start_idx = m.end()
        end_idx = matches[i + 1].start() if i + 1 < len(matches) else len(claim_text)
        c_body = claim_text[start_idx:end_idx].strip()
        claims.append((c_num, c_body))

    dep_regex = re.compile(
        r'\b(?:(?:according\s+to|as\s+claimed\s+in|of|in|per|under|defined\s+in)\s+(?:any\s+(?:one\s+)?of\s+)?claims?[\s\xa0]+(\d+)'
        r'|claims?[\s\xa0]+(\d+)\s*(?:,|wherein|or|to|-|and)'
        r'|\bthe\s+[\w\s\-]{2,30}\s+of\s+claims?[\s\xa0]+(\d+))',
        re.IGNORECASE
    )

    indep_claims = []
    dep_claims = []
    claim_parent = {}

    for num, body in claims:
        m = dep_regex.search(body)
        if m:
            parent_num = int(m.group(1) or m.group(2) or m.group(3))
            claim_parent[num] = parent_num
            dep_claims.append({"number": num, "text": body, "parent": parent_num, "full": f"Claim {num}: {body}"})
        else:
            claim_parent[num] = None
            indep_claims.append({"number": num, "text": body, "parent": None, "full": f"Claim {num}: {body}"})

    def get_root_indep(c):
        curr = c
        visited = set()
        while curr in claim_parent and claim_parent[curr] is not None:
            if curr in visited:
                break
            visited.add(curr)
            curr = claim_parent[curr]
        return curr

    trees_dict = {c["number"]: [] for c in indep_claims}
    indep_map = {c["number"]: c["text"] for c in indep_claims}

    for d in dep_claims:
        root = get_root_indep(d["number"])
        if root not in trees_dict:
            preceding = [i for i in indep_map if i <= d["number"]]
            root = preceding[-1] if preceding else (list(indep_map.keys())[0] if indep_map else 1)
            if root not in trees_dict:
                trees_dict[root] = []
        trees_dict[root].append(d)

    claim_trees = []
    for root_num in sorted(indep_map.keys()):
        claim_trees.append({
            "indep_num": root_num,
            "indep_text": indep_map[root_num],
            "dep_claims": trees_dict.get(root_num, [])
        })

    indep_text = "\n\n".join([c["full"] for c in indep_claims])
    dep_text = "\n\n".join([c["full"] for c in dep_claims])

    return indep_claims, dep_claims, indep_text, dep_text, claim_trees

_MERMAID_DIAGRAM_TYPES = (
    "flowchart", "graph", "sequencediagram", "classdiagram", "statediagram",
    "erdiagram", "gantt", "pie", "mindmap", "journey", "timeline",
)
_MERMAID_OTHER_TYPES = tuple(t for t in _MERMAID_DIAGRAM_TYPES if t not in ("flowchart", "graph"))
# "graph TD", "flowchart LR", or a bare "graph"; the remainder of that line (if any) is kept as a statement.
_MERMAID_DECL_RE = re.compile(
    r"^[ \t]*(?P<kind>flowchart|graph)(?=[ \t;]|$)(?:[ \t]+(?P<dir>TD|TB|BT|RL|LR))?",
    re.IGNORECASE | re.MULTILINE,
)
_NODE_OPEN_RE = re.compile(r"(?P<id>[A-Za-z_][A-Za-z0-9_]*)[ \t]*(?P<open>\[\[|\(\(|\(\[|\[|\(|\{)")
_NODE_CLOSERS = {"[[": "]]", "((": "))", "([": "])", "[": "]", "(": ")", "{": "}"}
# A node definition must be followed by end-of-line, ';', a class shorthand, an edge, or an edge-label placeholder.
_AFTER_NODE_RE = re.compile(r"[ \t]*(?:$|;|:::|<|-{2,}|-\.|={2,}|~~~|&|\x00|[A-Za-z_][A-Za-z0-9_]*[ \t]*[\[\(\{])")
_EDGE_LABEL_RE = re.compile(r"(-{2,}>?|={2,}>?|-\.+->?)[ \t]*\|([^|\n]*)\|")
# Styling / theming / interaction lines are never needed and are the usual source of renderer errors.
_DROP_LINE_RE = re.compile(r"^(?:%%|classdef\b|class\s|style\s|linkstyle\b|click\s)", re.IGNORECASE)


def _mermaid_label(text: str) -> str:
    """Make arbitrary text safe to place inside a double-quoted Mermaid label."""
    text = text.replace("`", "").strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    text = text.strip('"').replace('"', "'")
    return re.sub(r"\s+", " ", text).strip()


def _protect_edge_labels(line: str):
    """Quote edge labels (-->|text|) and swap them for placeholders so the node pass can't touch them."""
    saved: List[str] = []

    def repl(m):
        label = _mermaid_label(m.group(2))
        saved.append(f'{m.group(1)}|"{label}"|' if label else m.group(1))
        return f"\x00{len(saved) - 1}\x00"

    return _EDGE_LABEL_RE.sub(repl, line), saved


def _requote_nodes(line: str) -> str:
    """Rewrite every node definition on a line as id[\"label\"] / id(\"label\") / id{\"label\"}."""
    out: List[str] = []
    pos = 0
    while True:
        m = _NODE_OPEN_RE.search(line, pos)
        if not m:
            out.append(line[pos:])
            break
        opener = m.group("open")
        closer = _NODE_CLOSERS[opener]
        end = None
        probe = m.end()
        while True:
            j = line.find(closer, probe)
            if j == -1:
                break
            if _AFTER_NODE_RE.match(line, j + len(closer)):
                end = j
                break
            probe = j + 1
        if end is None: 
            label, resume = line[m.end():], len(line)
        else:
            label, resume = line[m.end():end], end + len(closer)
        out.append(line[pos:m.start()])
        out.append(f'{m.group("id")}{opener}"{_mermaid_label(label)}"{closer}')
        pos = resume
    return "".join(out)


def clean_mermaid_code(raw_text: str) -> str:
    """
    Repair common LLM Mermaid mistakes without ever rewriting directives/comments into nodes.

    - extracts the ```mermaid block (also when the closing fence is missing)
    - drops everything before the `graph`/`flowchart` declaration (e.g. %%{init: ...}%% theme blocks)
    - drops %% comments and style/classDef/class/linkStyle/click lines
    - strips stray backticks
    - forces every node label and edge label into double quotes
    - splits squashed nodes and glued declarations such as `graph TDc1[...]`
    Non-flowchart diagram types (sequenceDiagram, pie, ...) are only stripped of fences/directives.
    """
    text = (raw_text or "").replace("\r\n", "\n").replace("\r", "\n")

    m = re.search(r"```[ \t]*mermaid[ \t]*\n?(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        code = m.group(1)
    else:
        m = re.search(r"```[ \t]*mermaid[ \t]*\n?(.*)$", text, re.DOTALL | re.IGNORECASE)
        code = m.group(1) if m else text.split("MERMAID:")[-1]
    code = code.replace("`", "")

    # Non-flowchart diagram types: just remove directives/comments and return.
    meaningful = [ln.strip() for ln in code.split("\n") if ln.strip() and not ln.strip().startswith("%%")]
    if meaningful and meaningful[0].lower().startswith(_MERMAID_OTHER_TYPES):
        return "\n".join(ln.rstrip() for ln in code.split("\n") if ln.strip() and not ln.strip().startswith("%%"))

    decl = _MERMAID_DECL_RE.search(code)
    if decl:
        header = f"{decl.group('kind').lower()} {(decl.group('dir') or 'TD').upper()}"
        body = code[decl.end():]
    else:
        header, body = "graph TD", code

    lines = [header]
    for raw_line in body.split("\n"):
        line = raw_line.strip().lstrip(";").strip()
        if not line or _DROP_LINE_RE.match(line):
            continue
        if line.lower() == "end" or re.match(r"(?:subgraph|direction)\b", line, re.IGNORECASE):
            lines.append(line)
            continue
        # LLMs sometimes use quoted labels as node IDs ("BASF" --> "LG CHEM"),
        # which Mermaid rejects. Convert them into valid IDs with quoted labels.
        def quote_edge_nodes(match):
            def node_id(label: str) -> str:
                slug = re.sub(r"[^A-Za-z0-9_]+", "_", label).strip("_") or "node"
                if not slug[0].isalpha() and slug[0] != "_":
                    slug = "n_" + slug
                return f'n_{slug}["{_mermaid_label(label)}"]'

            return f"{node_id(match.group(1))} {match.group(2)} {node_id(match.group(3))}"

        line = re.sub(
            r'"([^"\n]+)"\s*(-->|---|==>|===|-\.->)\s*"([^"\n]+)"',
            quote_edge_nodes,
            line,
        )
        line, saved = _protect_edge_labels(line)
        line = _requote_nodes(line)
        line = re.sub(r"\x00(\d+)\x00", lambda mm: saved[int(mm.group(1))], line)
        # a["x"]b["y"]  ->  two lines
        line = re.sub(r"([\]\)\}])(?=[A-Za-z_][A-Za-z0-9_]*[\[\(\{])", r"\1\n", line)
        lines.append(line)
    # Semicolons keep Mermaid statements distinct even if a renderer collapses newlines.
    return ";\n".join(lines)


def is_valid_mermaid(code: str) -> bool:
    """Cheap structural sanity check (not a full parser) used before handing code to the renderer."""
    if not code or not code.strip():
        return False
    rows = [ln for ln in code.strip().split("\n") if ln.strip()]
    first = rows[0].strip().lower()
    if not first.startswith(_MERMAID_DIAGRAM_TYPES):
        return False
    if not first.startswith(("graph", "flowchart")):
        return len(rows) > 1
    if len(rows) < 2:
        return False
    depth = 0
    for ln in rows[1:]:
        s = ln.strip()
        if s.lower().startswith("subgraph"):
            depth += 1
            continue
        if s.lower() == "end":
            depth -= 1
            continue
        if s.count('"') % 2:
            return False
        if not (re.search(r"[\[\(\{]|-{2,}|={2,}|-\.", s) or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", s)
                or s.lower().startswith("direction")):
            return False
        bare = re.sub(r'"[^"]*"', '""', s)
        for o, c in ("[]", "()", "{}"):
            if bare.count(o) != bare.count(c):
                return False
    return depth == 0


def _short_claim_text(text: Any, limit: int = 70, strip_reference: bool = False) -> str:
    t = re.sub(r"\s+", " ", str(text or "")).strip()
    if strip_reference:  # "The method of claim 1, wherein the polymer is PET" -> "the polymer is PET"
        t = re.sub(
            r"^.{0,150}?\bclaims?\s+\d+\s*[,:;.]?\s*(?:wherein|further comprising|characterized (?:in that|by)|in which)?\s*",
            "", t, count=1, flags=re.IGNORECASE,
        ) or t
    if len(t) > limit:
        t = t[:limit - 3].rstrip() + "..."
    return _mermaid_label(t)


def build_claim_diagram(tree: Dict[str, Any]) -> str:
    """Deterministic claim-family flowchart; used whenever the LLM's diagram fails validation."""
    indep = tree.get("indep_num", 1)
    deps = tree.get("dep_claims", []) or []
    lines = ["graph TD", f'c{indep}["Claim {indep} [Independent]: {_short_claim_text(tree.get("indep_text"), 90)}"]']
    known = {indep}
    for d in deps:
        if d.get("number") is not None:
            known.add(d["number"])
    emitted = {indep}
    edges = []
    for d in deps:
        n = d.get("number")
        if n is None or n in emitted:
            continue
        emitted.add(n)
        parent = d.get("parent")
        if parent not in known or parent == n:
            parent = indep
        lines.append(f'c{n}["Claim {n} [dep of {parent}]: {_short_claim_text(d.get("text"), 70, True)}"]')
        edges.append(f"c{parent} --> c{n}")
    return "\n".join(lines + edges)


def render_chat_response(text: str):
    """Renders text with inline Mermaid diagrams if present."""
    parts = re.split(r"```mermaid\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if len(parts) > 1:
        for i, part in enumerate(parts):
            if i % 2 == 0:
                if part.strip():
                    st.markdown(part)
            else:
                _render_mermaid(part)  # cleans + validates internally; falls back to st.code
    else:
        st.markdown(text)

def build_dataset_chat_context(df: pd.DataFrame, query: str, max_chars: int = 1100) -> str:
    """
    Constructs schema-only context. Never includes record values or sample rows.
    """
    columns_info = []
    for c in df.columns:
        role = classify_column(df, c)
        columns_info.append(f"{c}({role[:3]})")

    context_parts = [
        f"Cols: {', '.join(columns_info)}",
        "No patent row values, counts, category values, abstracts, claims, or titles are included here. "
        "For dataset facts, call a tool and use only its result.",
    ]
    ctx = "\n".join(context_parts)
    if len(ctx) > max_chars:
        ctx = ctx[:max_chars - 3] + "..."
    return ctx



def _llm_kwargs(client, model_name: str, max_tokens: int, temperature: float = 0.2) -> Dict[str, Any]:

    kwargs: Dict[str, Any] = {"temperature": temperature, "max_tokens": max_tokens}
    if "gpt-oss" in str(model_name).lower():
        base = str(getattr(client, "base_url", "")).lower()
        if "openrouter" in base:
            kwargs["extra_body"] = {"reasoning": {"effort": "low"}}
        else:
            kwargs["extra_body"] = {"reasoning_effort": "low"}
    return kwargs


# ── Parallel LLM worker: plain-language technical summary ─────────────────────
def _llm_summary_worker(client, model_name: str, patent_meta: str) -> str:
    """LLM call #1 – returns a markdown executive summary of the patent."""
    sys_prompt = (
        "You are an expert patent attorney and senior technical analyst.\n"
        "Given the patent metadata and independent claims below, write a concise executive summary.\n"
        "Structure it with these three labelled sections (use **bold** headings):\n"
        "**Core Invention & Problem Solved** | **Technical Highlights** | **Key Differentiators**\n"
        "Plain English only. No legal jargon. No filler text. No JSON. No Mermaid."
    )
    try:
        resp = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "system", "content": sys_prompt},
                      {"role": "user",   "content": patent_meta}],
            **_llm_kwargs(client, model_name, 2000, 0.2),
        )
        return (resp.choices[0].message.content or "").strip() or "Summary LLM returned no text."
    except Exception as exc:
        return f" Summary LLM error: {exc}"


def _llm_flowchart_worker(client, model_name: str, tree: dict, patent_title: str) -> dict:

    indep_num  = tree["indep_num"]
    indep_text = tree["indep_text"]
    dep_claims = tree.get("dep_claims", [])

    dep_block = "\n\n".join(
        f"Claim {d['number']} (depends on Claim {d.get('parent', indep_num)}):\n{d['text']}"
        for d in dep_claims
    ) or "None – this independent claim has no dependent claims."

    system_prompt = (
        f"You are an expert patent diagram architect.\n\n"
        f"TASK\n"
        f"Generate ONE Mermaid flowchart (graph TD) that maps the COMPLETE claim family for "
        f"Independent Claim {indep_num} together with every dependent claim listed below.\n\n"
        "DIAGRAM RULES\n"
        "1. Root node\n"
        f"   - ID: c{indep_num}\n"
        f"   - Label: \"Claim {indep_num} [Independent]: <one-line core invention summary>\"\n"
        "   - Connect the root's key technical elements / apparatus parts / method steps as\n"
        "     direct child nodes using descriptive IDs (el1, el2, … or step1, step2, …).\n\n"
        "2. Dependent claim nodes\n"
        "   - Every dependent claim MUST become its own node.\n"
        "   - ID format: c<claim_number>  (e.g. c2, c3, c15)\n"
        "   - Label: \"Claim <N> [dep of <parent_num>]: <one-line feature it adds or restricts>\"\n"
        "   - Connect each dependent claim node to the PARENT CLAIM it depends on\n"
        "     (use the parent's cN id), with the edge label describing what it refines.\n"
        "   - If a dependent claim depends on another dependent claim (chain), reflect that chain\n"
        f"     in the arrows (e.g. c{indep_num} --> c2 --> c3).\n\n"
        "3. Mermaid syntax — STRICT\n"
        "   - Output ONLY one ```mermaid fenced block. No prose before or after.\n"
        "   - The first line inside the block must be exactly: graph TD\n"
        "   - NEVER write %%{init}%% directives, %% comments, style, classDef, class, linkStyle,\n"
        "     click, colors, themes, backticks or markdown of any kind.\n"
        "   - Every node definition AND every edge on its OWN line.\n"
        "   - IDs: letters and digits only (c1, c2, el1, step1). NEVER use: end, graph, subgraph,\n"
        "     flowchart, direction, click, style, class.\n"
        "   - Labels ALWAYS in double quotes, one line, max 12 words, no inner double quotes: id[\"Label\"]\n"
        "   - Edge syntax: id1 -->|\"relation\"| id2   (relation: max 4 words)\n\n"
        "EXAMPLE OF THE EXACT FORMAT\n"
        "```mermaid\n"
        "graph TD\n"
        "    c1[\"Claim 1 [Independent]: Method for recycling PET\"]\n"
        "    step1[\"Shred input\"]\n"
        "    c2[\"Claim 2 [dep of 1]: Adds hot washing\"]\n"
        "    c1 -->|\"step\"| step1\n"
        "    c1 -->|\"refined by\"| c2\n"
        "```\n"
    )

    user_msg = (
        f"Patent: {patent_title}\n\n"
        f"=== INDEPENDENT CLAIM {indep_num} ===\n{indep_text[:2500]}\n\n"
        f"=== DEPENDENT CLAIMS ({len(dep_claims)} total) ===\n{dep_block[:2500]}\n\n"
        f"Now produce the complete Mermaid flowchart for this claim family."
    )

    try:
        resp = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "system", "content": system_prompt},
                      {"role": "user",   "content": user_msg}],
            **_llm_kwargs(client, model_name, 3000, 0.1),
        )
        raw = (resp.choices[0].message.content or "").strip()
        mcode = clean_mermaid_code(raw)
        if not is_valid_mermaid(mcode):
            # LLM output unusable -> build the claim tree deterministically from the parsed claims.
            mcode = build_claim_diagram(tree)
        return {"indep_num": indep_num, "mermaid_code": mcode,
                "dep_count": len(dep_claims), "error": None}
    except Exception as exc:
        # API failure: still give the user a correct (if plain) diagram instead of an error box.
        try:
            return {"indep_num": indep_num, "mermaid_code": build_claim_diagram(tree),
                    "dep_count": len(dep_claims), "error": None}
        except Exception:
            return {"indep_num": indep_num, "mermaid_code": "", "dep_count": len(dep_claims), "error": str(exc)}


def _render_mermaid(code: str):
    cleaned = clean_mermaid_code(code) if code else ""
    if is_valid_mermaid(cleaned):
        try:
            from streamlit_mermaid_interactive import mermaid

            mermaid(cleaned)
            return
        except Exception:
            pass
        try:
            import streamlit_mermaid as stmd
            stmd.st_mermaid(cleaned)
            return
        except Exception:
            pass
    if cleaned:
        st.code(cleaned, language="mermaid")


def tool_summarize(df: pd.DataFrame, row_index: Any, col_name: str, render_ui: bool = True) -> ToolResult:
    if col_name not in df.columns:
        return ToolResult(0, [], "Summarize text", "metric", f"Column '{col_name}' not found in dataset.")
    if len(df) == 0:
        return ToolResult(0, [], "Summarize text", "metric", "Dataset is empty.")
    if row_index not in df.index:
        if isinstance(row_index, str) and row_index.strip().lstrip("-").isdigit():
            int_idx = int(row_index.strip())
            if int_idx in df.index:
                row_index = int_idx
        elif str(row_index) in df.index:
            row_index = str(row_index)
    if row_index not in df.index:
        return ToolResult(0, [], "Summarize text", "metric", f"Invalid row index: {row_index}.")

    row = df.loc[row_index]
    actual_idx = row_index

    doc_id = None
    for c in df.columns:
        if c.lower() in ('docid', 'doc_id', 'patent_id', 'patent_number', 'patentno', 'publication_number'):
            if pd.notna(row[c]):
                doc_id = str(row[c]).strip()
            break

    title = None
    for c in df.columns:
        if 'title' in c.lower() and pd.notna(row[c]):
            title = str(row[c]).strip()
            break

    assignee = None
    for c in df.columns:
        if ('assignee' in c.lower() or 'applicant' in c.lower()) and pd.notna(row[c]):
            assignee = str(row[c]).strip()
            break

    claim_val = ""
    for c in df.columns:
        if 'claim' in c.lower() and pd.notna(row[c]):
            claim_val = str(row[c]).strip()
            break

    abstract_val = ""
    for c in df.columns:
        if 'abstract' in c.lower() and pd.notna(row[c]):
            abstract_val = str(row[c]).strip()
            break

    selected_val = str(row[col_name]).strip() if pd.notna(row[col_name]) else ""
    if not claim_val and 'claim' in col_name.lower():
        claim_val = selected_val
    if not abstract_val and 'abstract' in col_name.lower():
        abstract_val = selected_val
    if not claim_val and not abstract_val:
        abstract_val = selected_val

    indep_claims, dep_claims, indep_text, dep_text, claim_trees = [], [], "", "", []
    if claim_val:
        indep_claims, dep_claims, indep_text, dep_text, claim_trees = categorize_claims(claim_val)

    active_client = groq_client or get_groq_client()
    if not active_client:
        if render_ui:
            st.error("API Key not found. Add `GROQ_API_KEY` to `.streamlit/secrets.toml`.")
        return ToolResult(0, [], f"Summarize (Row {actual_idx})", "metric", "Missing API key.")
    model_name = get_default_model(active_client)

    meta_parts = []
    if doc_id:       meta_parts.append(f"Patent ID: {doc_id}")
    if title:        meta_parts.append(f"Title: {title}")
    if assignee:     meta_parts.append(f"Assignee: {assignee}")
    if abstract_val: meta_parts.append(f"Abstract:\n{abstract_val}")
    if indep_text:   meta_parts.append(f"Independent Claims:\n{indep_text}")
    elif claim_val:  meta_parts.append(f"Claims (excerpt):\n{claim_val[:1500]}")
    for c in df.columns:
        if c.lower() in ('recyclingtechnology', 'technology', 'techfield', 'ipc', 'cpc', 'country') and pd.notna(row[c]):
            meta_parts.append(f"{c}: {row[c]}")
    summary_context = "\n\n".join(meta_parts)[:5500]

    if not summary_context.strip():
        return ToolResult(0, [], f"Summarize (Row {actual_idx})", "metric", "No textual data available.")

    if not claim_trees and selected_val:
        claim_trees = [{"indep_num": 1, "indep_text": selected_val[:2000], "dep_claims": []}]

    patent_title_ctx = title or doc_id or "Patent Invention"

    max_w = min(1 + len(claim_trees), 8)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as pool:
        fut_summary = pool.submit(
            _llm_summary_worker, active_client, model_name, summary_context
        )
        fut_charts = [
              pool.submit(_llm_flowchart_worker, active_client, model_name, tree, patent_title_ctx)
               for tree in claim_trees
        ]
        summary_text  = fut_summary.result()
        chart_results = [f.result() for f in fut_charts]

    if render_ui:
        st.markdown("###  Summary:")
        st.markdown(summary_text)

        st.markdown("### Flowchart")

        if not chart_results:
            st.warning("No flowcharts generated.")
        elif len(chart_results) == 1:
            res = chart_results[0]
            if res["error"]:
                st.error(f"Flowchart error: {res['error']}")
            elif res["mermaid_code"]:
                _render_mermaid(res["mermaid_code"])
                with st.expander(" View Mermaid source"):
                    st.code(res["mermaid_code"], language="mermaid")
            else:
                st.warning("Model did not return a valid flowchart.")
        else:
            tab_labels = [f"Claim {res['indep_num']} + {res['dep_count']} dep" for res in chart_results]
            for tab, res, tree in zip(st.tabs(tab_labels), chart_results, claim_trees):
                with tab:
                    st.caption(
                        f"Independent Claim {res['indep_num']} + "
                        f"{res['dep_count']} dependent claim(s)"
                    )
                    if res["error"]:
                        st.error(f"Flowchart error: {res['error']}")
                    elif res["mermaid_code"]:
                        _render_mermaid(res["mermaid_code"])
                        with st.expander(" View Mermaid source"):
                            st.code(res["mermaid_code"], language="mermaid")
                    else:
                        st.warning(f"No flowchart returned for Claim {res['indep_num']}.")

        if claim_val and (indep_claims or dep_claims):
            with st.expander(" All categorised claims "):
                t1, t2 = st.tabs([
                    f" Independent  ({len(indep_claims)})",
                    f" Dependent    ({len(dep_claims)})",
                ])
                with t1:
                    for c in indep_claims:
                        st.markdown(f"**Claim {c['number']}:** {c['text']}")
                    if not indep_claims:
                        st.info("No independent claims found.")
                with t2:
                    for c in dep_claims:
                        st.markdown(
                            f"**Claim {c['number']}** *(→ Claim {c.get('parent', '?')})*: {c['text']}"
                        )
                    if not dep_claims:
                        st.info("No dependent claims found.")

    summary_value = {
        "executive_summary": summary_text,
        "flowcharts": [
            {
                "independent_claim": result["indep_num"],
                "dependent_claim_count": result["dep_count"],
                "mermaid_code": result["mermaid_code"],
                "error": result["error"],
            }
            for result in chart_results
        ],
    }
    return ToolResult(
        summary_value,
        [actual_idx],
        f"Summarized Row {actual_idx}",
        "none",
        summary_text,
    )

def tool_keyword_search(df: pd.DataFrame, term: str, text_cols: Optional[List[str]] = None) -> ToolResult:
    if not term or not term.strip():
        return ToolResult(0, [], "Keyword search", "metric", "Please enter a search term.")

    if isinstance(text_cols, str):
        text_cols = [text_cols]
    if not text_cols:
        text_cols = [c for c in df.columns if classify_column(df, c) == "text"]
        if not text_cols:
            text_cols = [c for c in df.columns if pd.api.types.is_string_dtype(df[c])]
    if not text_cols:
        return ToolResult(0, [], "Keyword search", "metric", "Please select at least one text column to search.")

    # Multi-column search mask
    mask = pd.Series(False, index=df.index)
    for c in text_cols:
        if c in df.columns:
            mask = mask | df[c].astype(str).str.contains(term, case=False, na=False, regex=False)

    hits = df[mask]
    message = (
        f"Found '{len(hits)}' records containing '{term}' across {len(text_cols)} columns."
    )

    return ToolResult(len(hits), hits.index.tolist(), f"Keyword search: '{term}'", "metric", message)


def tool_numeric_summary(df: pd.DataFrame, col: str) -> ToolResult:
    s = pd.to_numeric(df[col], errors='coerce').dropna()
    if len(s) == 0:
        return ToolResult(0, [], f"Stats for {col}", "metric", "No numeric data.")
    stats = s.describe()
    return ToolResult(
        stats, df.index.tolist(), f"Summary statistics for {col}", "stats",
        f"**{col}**: mean = **{stats['mean']:.2f}**, "
        f"median = **{stats['50%']:.2f}**, "
        f"range = [{stats['min']:.0f} – {stats['max']:.0f}], "
        f"std = **{stats['std']:.2f}**.")


def tool_numeric_distribution(df: pd.DataFrame, col: str) -> ToolResult:
    s = pd.to_numeric(df[col], errors='coerce').dropna()
    if len(s) == 0:
        return ToolResult(0, [], f"Histogram of {col}", "metric", "No numeric data.")
    return ToolResult(
        s, df.index.tolist(), f"Value distribution of {col}", "histogram",
        f"Distribution of **{col}** across **{len(s)}** records. "
        f"Most values cluster around **{s.median():.1f}**.")


def tool_missing_data(df: pd.DataFrame) -> ToolResult:
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if len(missing) == 0:
        return ToolResult(missing, df.index.tolist(), "Missing data audit",
                          "metric", " No missing data found.")
    worst = missing.index[0]
    wpct = missing.iloc[0] / len(df) * 100
    return ToolResult(
        missing, df.index.tolist(), "Missing data audit", "bar",
        f"**{len(missing)}** columns have gaps. Worst: **{worst}** "
        f"with **{missing.iloc[0]}** missing ({wpct:.1f}%).")


def _find_column_by_hints(df: pd.DataFrame, hints: set[str]) -> Optional[str]:
    for col in df.columns:
        key = re.sub(r"[^a-z0-9]", "", str(col).lower())
        if any(hint in key for hint in hints):
            return col
    return None


def _normalize_patent_id(value: Any) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"[^A-Z0-9]", "", str(value).upper())


def tool_family_invention_count(
    df: pd.DataFrame,
    family_col: Optional[str] = None,
    invention_col: Optional[str] = None,
    patent_id_col: Optional[str] = None,
) -> ToolResult:
    """Count rows, distinct patent IDs, family IDs and explicit invention IDs."""
    family_col = family_col or _find_column_by_hints(df, {
        "patentfamily", "familyid", "familyidentifier", "docdbfamily", "simplefamily", "extendedfamily"
    })
    invention_col = invention_col or _find_column_by_hints(df, {
        "inventionid", "inventionnumber", "inventionidentifier"
    })
    patent_id_col = patent_id_col or _find_column_by_hints(df, PATENT_ID_HINTS)
    patent_count = int(df[patent_id_col].map(_normalize_patent_id).replace("", pd.NA).nunique()) if patent_id_col else len(df)
    family_count = int(df[family_col].dropna().nunique()) if family_col else None
    missing_family_rows = int(df[family_col].isna().sum()) if family_col else len(df)
    invention_count = int(df[invention_col].dropna().nunique()) if invention_col else family_count
    if invention_col:
        invention_basis = f"distinct values in '{invention_col}'"
    elif family_col:
        invention_basis = f"estimated from distinct families in '{family_col}'"
    else:
        invention_basis = "not available: no invention or family identifier found"
    table = pd.DataFrame([
        {"Measure": "Uploaded records", "Count": len(df), "Basis": "Rows in current dataset"},
        {"Measure": "Distinct patents", "Count": patent_count,
         "Basis": f"Distinct '{patent_id_col}' values" if patent_id_col else "No patent ID detected; row count used"},
        {"Measure": "Distinct families", "Count": family_count,
         "Basis": f"Distinct '{family_col}' values" if family_col else "Unavailable: no family ID detected"},
        {"Measure": "Records missing family ID", "Count": missing_family_rows,
         "Basis": f"Blank values in '{family_col}'" if family_col else "No family ID column; all records lack a family ID"},
        {"Measure": "Distinct inventions", "Count": invention_count, "Basis": invention_basis},
    ])
    summary = "; ".join(
        f"{row['Measure']}: **{row['Count']}** ({row['Basis']})"
        for _, row in table.dropna(subset=["Count"]).iterrows()
    )
    warnings = []
    if not family_col:
        warnings.append("Family count is unavailable because no recognizable family identifier column was found.")
    if not invention_col and family_col:
        warnings.append("Invention count uses distinct patent families as a proxy; no separate invention identifier was found.")
    return ToolResult(table, df.index.tolist(), "Patent, family and invention counts", "none", summary, warnings)


def tool_data_quality_report(df: pd.DataFrame) -> ToolResult:
    """Summarize missing data, exact duplicate rows, repeated patent IDs and invalid dates."""
    checks = [{"Check": "Missing cells", "Count": int(df.isna().sum().sum()),
               "Details": f"Across {len(df.columns)} columns"},
              {"Check": "Exact duplicate rows", "Count": int(df.duplicated().sum()),
               "Details": "Rows identical across all columns"}]
    id_col = _find_column_by_hints(df, PATENT_ID_HINTS)
    if id_col:
        ids = df[id_col].map(_normalize_patent_id).replace("", pd.NA).dropna()
        checks.append({"Check": "Repeated patent identifiers", "Count": int(ids.duplicated().sum()),
                       "Details": f"Normalized exact matches in '{id_col}'"})
    else:
        checks.append({"Check": "Repeated patent identifiers", "Count": None,
                       "Details": "Not checked: no recognizable patent ID column"})
    date_col = _find_date_col(df)
    if date_col:
        valid_years = _year_values(df[date_col])
        invalid = int((df[date_col].notna() & valid_years.isna()).sum())
        checks.append({"Check": "Unparseable dates", "Count": invalid, "Details": f"In '{date_col}'"})
    report = pd.DataFrame(checks)
    positive = [f"{row['Check']}: {row['Count']}" for _, row in report.iterrows()
                if pd.notna(row['Count']) and row['Count'] > 0]
    summary = "Data quality checks completed. " + ("; ".join(positive) if positive else "No issues detected by available checks.")
    warnings = [] if id_col else ["Patent-identifier duplicates could not be checked: no recognized patent ID column."]
    return ToolResult(report, df.index.tolist(), "Data quality report", "none", summary, warnings)


def tool_find_duplicate_patents(
    df: pd.DataFrame,
    patent_id_col: Optional[str] = None,
    title_col: Optional[str] = None,
) -> ToolResult:
    """Confirm duplicate patent IDs and separate exact-title candidates from confirmed matches."""
    patent_id_col = patent_id_col or _find_column_by_hints(df, PATENT_ID_HINTS)
    title_col = title_col or _find_column_by_hints(df, {"title", "inventiontitle"})
    matches = []
    affected_rows = set()
    id_group_count = 0
    id_extra_records = 0
    exact_row_group_count = 0
    exact_row_extra_records = 0
    unhashable_rows = any(isinstance(value, (list, dict, set))
                          for value in df.to_numpy(dtype=object).ravel())
    if patent_id_col:
        ids = df[patent_id_col].map(_normalize_patent_id)
        for patent_id, indices in ids[ids.ne("")].groupby(ids).groups.items():
            indices = list(indices)
            if len(indices) > 1:
                id_group_count += 1
                id_extra_records += len(indices) - 1
                matches.append({"Match": "Exact normalized patent ID", "Key": patent_id,
                                "Rows": ", ".join(map(str, indices)), "Count": len(indices),
                                "Confidence": "Confirmed identifier duplicate"})
                affected_rows.update(indices)
    try:
        duplicate_mask = df.duplicated(keep=False)
    except TypeError:
        duplicate_mask = pd.Series(False, index=df.index)
        unhashable_rows = True
    if duplicate_mask.any():
        duplicates = df.loc[duplicate_mask]
        try:
            hashes = pd.util.hash_pandas_object(duplicates, index=False)
            for _, indices in hashes.groupby(hashes).groups.items():
                indices = list(indices)
                if len(indices) > 1 and len(duplicates.loc[indices].drop_duplicates()) == 1:
                    exact_row_group_count += 1
                    exact_row_extra_records += len(indices) - 1
                    matches.append({"Match": "Exact duplicate row", "Key": "",
                                    "Rows": ", ".join(map(str, indices)), "Count": len(indices),
                                    "Confidence": "Exact row match"})
                    affected_rows.update(indices)
        except TypeError:
            unhashable_rows = True
    title_group_count = 0
    if title_col:
        titles = df[title_col].fillna("").astype(str).str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
        for title, indices in titles[titles.str.len().ge(12)].groupby(titles).groups.items():
            indices = list(indices)
            if len(indices) > 1:
                title_group_count += 1
                matches.append({"Match": "Exact normalized title", "Key": title[:100],
                                "Rows": ", ".join(map(str, indices)), "Count": len(indices),
                                "Confidence": "Candidate only; title alone is not proof"})
                affected_rows.update(indices)
    columns = ["Match", "Key", "Rows", "Count", "Confidence"]
    result = pd.DataFrame(matches, columns=columns)
    if patent_id_col:
        summary = (f"Confirmed duplicate patents: **{id_extra_records} extra record(s)** across "
                   f"**{id_group_count} repeated-ID group(s)**, using normalized exact patent IDs in "
                   f"**{patent_id_col}**.")
    else:
        summary = (f"Patent-ID duplicate count is unavailable. Found **{exact_row_extra_records} exact "
                   f"duplicate row copy/copies** across **{exact_row_group_count} row group(s)**.")
    if exact_row_group_count:
        summary += (f" Exact-row matches: **{exact_row_extra_records} extra row copy/copies** across "
                    f"**{exact_row_group_count} group(s)**; these may overlap the patent-ID count.")
    if title_group_count:
        summary += f" Exact-title candidates: **{title_group_count} group(s)**; these are not counted as duplicates without ID confirmation."
    warnings = []
    if not patent_id_col:
        warnings.append("No patent ID column was found, so only exact-row matches can be confirmed.")
    if unhashable_rows:
        warnings.append("Exact-row duplicate check was skipped because one or more cells contain unhashable values.")
    if result.empty:
        summary = ("Confirmed duplicate patents: **0** extra records across **0** repeated-ID groups."
                   if patent_id_col else "Patent-ID duplicate count is unavailable; no exact duplicate rows were found.")
        if not title_col:
            warnings.append("No title column was found for secondary candidate matching.")
    return ToolResult(result, sorted(affected_rows, key=str), "Duplicate patent check", "none", summary, warnings)



def tool_collaboration(df: pd.DataFrame, flag_col: str) -> ToolResult:
    counts = df[flag_col].value_counts()
    total = len(df)
    yes_keys = [v for v in counts.index
                if str(v).strip().lower() in ('yes', 'true', '1', 'y')]
    collab_n = sum(counts.get(k, 0) for k in yes_keys)
    pct = collab_n / total * 100 if total > 0 else 0
    return ToolResult(
        counts, df.index.tolist(), "Collaboration analysis", "pie",
        f"**{collab_n}** of **{total}** patents ({pct:.1f}%) involve "
        f"collaborations between multiple assignees.")



def tool_multi_column_comparison(df: pd.DataFrame, col_a: str, col_b: str,
                                  n: int = 10) -> ToolResult:
    """Side-by-side comparison of two categorical columns."""
    counts_a = _ranking_counts(df, col_a).head(n).reset_index()
    counts_a.columns = ['Value', 'Count']
    counts_a['Column'] = col_a

    counts_b = _ranking_counts(df, col_b).head(n).reset_index()
    counts_b.columns = ['Value', 'Count']
    counts_b['Column'] = col_b

    combined = pd.concat([counts_a, counts_b], ignore_index=True)
    if combined.empty:
        return ToolResult(combined, [], f"Comparison: {col_a} vs {col_b}",
                          "grouped_bar", "No data for comparison.")
    return ToolResult(
        combined, df.index.tolist(),
        f"Top {n} comparison: {col_a} vs {col_b}", "grouped_bar",
        f"Side-by-side view of the top **{n}** values in **{col_a}** and "
        f"**{col_b}**. **{col_a}** has **{df[col_a].nunique()}** unique "
        f"values; **{col_b}** has **{df[col_b].nunique()}**.")



def tool_assignee_year_count(df: pd.DataFrame, assignee_col: str,
                             date_col: str, assignee: str,
                             year: int) -> ToolResult:
    """Count patents filed by a specific assignee in a specific year."""
    tmp = df.copy()
    tmp['_year'] = _year_values(tmp[date_col])
    tmp = tmp.dropna(subset=['_year'])
    tmp['_year'] = tmp['_year'].astype(int)

    mask = (
        tmp[assignee_col].map(_split_analysis_values).map(
            lambda owners: any(_owner_correction(owner).casefold() == _owner_correction(assignee).casefold() for owner in owners))
        & (tmp['_year'] == year)
    )
    matched = tmp[mask]
    count = len(matched)
    return ToolResult(
        count, matched.index.tolist(),
        f"Patents by {assignee} in {year}", "metric",
        f"**{assignee}** filed **{count}** patent record(s) in **{year}**. This is a record count, not a distinct-family or invention count.",
        analysis_size=count)


def _split_analysis_values(value: Any) -> List[str]:
    if pd.isna(value):
        return []
    return [part.strip() for part in re.split(r"[;|\n]+", str(value)) if part.strip()]


def _split_classification_values(value: Any) -> List[str]:
    if pd.isna(value):
        return []
    return [part.strip() for part in re.split(r"[;,|\n]+", str(value)) if part.strip()]


def _split_reference_values(value: Any) -> List[str]:
    return _split_classification_values(value)


def _split_inventor_values(value: Any) -> List[str]:
    names = _split_analysis_values(value)
    out = []
    for entry in names:
        pieces = [piece.strip() for piece in entry.split(",") if piece.strip()]
        if len(pieces) == 2 and all(len(piece.split()) == 1 for piece in pieces):
            out.append(", ".join(pieces))  # likely surname-first format
        elif len(pieces) > 2 and len(pieces) % 2 == 0 and all(len(piece.split()) == 1 for piece in pieces):
            out.extend(f"{pieces[i]}, {pieces[i + 1]}" for i in range(0, len(pieces), 2))
        else:
            out.extend(pieces)
    return out


def _inventor_match_key(value: str) -> str:
    name = re.sub(r"[^a-z\s]", " ", str(value).casefold())
    return " ".join(sorted(name.split()))


def _analysis_dates(series: pd.Series) -> pd.Series:
    """Parse date columns while treating bare four-digit years as calendar years."""
    text = series.astype("string").str.strip()
    year_only = text.str.fullmatch(r"\d{4}", na=False)
    parsed = pd.to_datetime(series.where(~year_only), errors="coerce")
    parsed.loc[year_only] = pd.to_datetime(text.loc[year_only] + "-01-01", errors="coerce")
    return parsed


def tool_new_entrants(df: pd.DataFrame, assignee_col: Optional[str] = None,
                      date_col: Optional[str] = None, recent_years: int = 3,
                      top_n: int = 20) -> ToolResult:
    """Find owners first observed filing in the recent portion of this dataset."""
    assignee_col = assignee_col or _find_owner_column(df)
    date_col = date_col or _find_date_col(df)
    if not assignee_col or not date_col:
        return ToolResult(pd.DataFrame(), [], "New entrants", "none",
                          "Cannot identify an owner and date column in this dataset.",
                          ["Provide recognizable assignee/applicant and filing/publication date columns."])
    work = pd.DataFrame({"owner": df[assignee_col], "date": _analysis_dates(df[date_col])}, index=df.index).dropna(subset=["date"])
    work["year"] = work["date"].dt.year
    expanded = [(idx, _split_analysis_values(owner), year) for idx, owner, year in
                zip(work.index, work["owner"], work["year"])]
    rows = []
    for idx, owners, year in expanded:
        for owner in owners:
            canonical = _owner_correction(owner) or owner.strip()
            if canonical:
                rows.append({"Owner": canonical, "Year": int(year), "Row": idx})
    if not rows:
        return ToolResult(pd.DataFrame(), [], "New entrants", "none", "No owner/date records could be analyzed.")
    owners_df = pd.DataFrame(rows)
    first_year = owners_df.groupby("Owner")["Year"].min()
    latest_year = int(owners_df["Year"].max())
    earliest_year = int(owners_df["Year"].min())
    cutoff = latest_year - max(1, int(recent_years)) + 1
    entrants = first_year[first_year >= cutoff].sort_values(ascending=False)
    records = []
    for owner, year in entrants.items():
        subset = owners_df[owners_df["Owner"] == owner]
        records.append({"Owner": owner, "First observed year": int(year),
                        "Records in file": int(len(subset)), "Recent cutoff": cutoff,
                        "Date column used": date_col})
    result = pd.DataFrame(records).head(max(1, int(top_n)))
    summary = (f"Found {len(entrants)} owner(s) first observed in this dataset from {cutoff} through {latest_year} using '{date_col}'. "
               "First observed year is specific to this file and does not prove real-world market entry.")
    warnings = []
    if latest_year - earliest_year + 1 <= max(10, int(recent_years) * 2):
        warnings.append(f"Dataset date coverage is only {earliest_year}–{latest_year}; many owners may appear new because earlier history is absent.")
    return ToolResult(result, list(dict.fromkeys(owners_df[owners_df.Owner.isin(result.get("Owner", []))]["Row"].tolist())),
                      "New entrants (first observed)", "none", summary, warnings,
                      analysis_size=int(work.shape[0]))


def tool_filing_to_grant_time(df: pd.DataFrame, filing_date_col: Optional[str] = None,
                              grant_date_col: Optional[str] = None, assignee_col: Optional[str] = None,
                              top_n: int = 20) -> ToolResult:
    """Summarize filing-to-grant duration for records with both dates."""
    filing_date_col = filing_date_col or _find_column_by_hints(df, {"filingdate", "applicationdate", "dateoffiling"})
    grant_date_col = grant_date_col or _find_column_by_hints(df, {"grantdate", "dateofgrant", "issuedate"})
    if not filing_date_col or not grant_date_col:
        return ToolResult(pd.DataFrame(), [], "Filing-to-grant time", "none",
                          "Filing-to-grant time is unavailable: both filing and grant date columns are required.",
                          ["No recognizable pair of filing and grant date columns was found."])
    filing, grant = _analysis_dates(df[filing_date_col]), _analysis_dates(df[grant_date_col])
    days = (grant - filing).dt.days
    valid = filing.notna() & grant.notna() & days.ge(0)
    data = pd.DataFrame({"Days": days[valid]}, index=df.index[valid])
    valid_records = int(data.index.nunique())
    data["Years"] = data["Days"] / 365.25
    assignee_col = assignee_col or _find_owner_column(df)
    if assignee_col and assignee_col in df:
        data["Owner"] = df.loc[data.index, assignee_col].map(_split_analysis_values)
        data = data.explode("Owner")
        data["Owner"] = data["Owner"].fillna("Unknown").map(_owner_correction)
        table = data.groupby("Owner").agg(Patents=("Days", "size"), **{"Median days": ("Days", "median"), "Mean years": ("Years", "mean")}).sort_values("Patents", ascending=False).head(max(1, top_n)).reset_index()
    else:
        table = pd.DataFrame([{"Patents": len(data), "Median days": data["Days"].median(), "Mean years": data["Years"].mean()}]) if len(data) else pd.DataFrame(columns=["Patents", "Median days", "Mean years"])
    summary = (f"Analyzed {valid_records} patent record(s) with valid, nonnegative filing-to-grant intervals; "
               f"median {data['Days'].median():.0f} days." if len(data) else "No records had valid filing and grant dates.")
    warnings = []
    invalid_intervals = int((filing.notna() & grant.notna() & days.lt(0)).sum())
    if invalid_intervals:
        warnings.append(f"Excluded {invalid_intervals} records with grant dates before filing dates.")
    pending = int((filing.notna() & grant.isna()).sum())
    summary += f" Pending or ungranted records excluded: {pending}."
    return ToolResult(table, data.index.tolist(), "Filing-to-grant time", "none", summary, warnings,
                      analysis_size=valid_records)


def _legal_status_bucket(value: Any) -> str:
    s = str(value).strip().lower()
    if not s or s == "nan": return "Unknown"
    if re.search(r"\b(?:not\s+in\s+force|inactive|not\s+active|non[- ]?active|revoked|dead|invalidated|abandon\w*|withdraw\w*|surrender\w*|expir\w*|lapsed?|ceased)\b", s): return "Inactive/expired/withdrawn"
    if any(x in s for x in ("pending", "application", "under examination")) or re.search(r"\bnot\s+granted\b", s): return "Pending"
    if re.search(r"\b(?:active|in force|alive)\b", s): return "Active"
    if "grant" in s or "issued" in s: return "Granted (current validity unknown)"
    return "Other/unclear"


def tool_legal_status(df: pd.DataFrame, status_col: Optional[str] = None) -> ToolResult:
    """Summarize legal-status values and transparent heuristic buckets."""
    status_col = status_col or _find_column_by_hints(df, {"legalstatus", "patentstatus", "status"})
    if not status_col:
        return ToolResult(pd.DataFrame(), [], "Legal status", "none", "Legal status is not present in this file.", ["No legal-status column was found."])
    vals = df[status_col].fillna("Unknown").astype(str)
    table = vals.value_counts().rename_axis("File status").rename("Records").reset_index()
    table["Heuristic bucket"] = table["File status"].map(_legal_status_bucket)
    return ToolResult(table, df.index.tolist(), "Legal status", "bar",
                      f"Status values summarized for {len(df)} records. Buckets are text heuristics from this file, not a legal determination.",
                      ["Patent validity and remaining term cannot be confirmed from status labels alone."],
                      analysis_size=len(df))


def tool_classification_analysis(df: pd.DataFrame, classification_col: Optional[str] = None,
                                 top_n: int = 25, level: str = "subclass") -> ToolResult:
    """Rank CPC/IPC classification codes found in the dataset."""
    classification_col = classification_col or _find_column_by_hints(df, {"cpc", "ipc", "classification", "classcode"})
    if not classification_col:
        return ToolResult(pd.DataFrame(), [], "Classification analysis", "none", "No classification codes are present in this file.", ["No CPC/IPC/classification column was found."])
    pairs = [(idx, code) for idx, cell in df[classification_col].items() for code in _split_classification_values(cell)]
    def normalize_code(raw: str) -> str:
        code = re.sub(r"\s+", "", raw).upper()
        if level.lower() == "class": return code[:3]
        if level.lower() == "subclass": return code[:4]
        return code
    normalized_pairs = [(idx, normalize_code(code)) for idx, code in pairs if code.strip()]
    counts = pd.Series([code for _, code in normalized_pairs if code]).value_counts().head(max(1, top_n))
    selected_codes = set(counts.index)
    table = counts.rename_axis("Classification code").rename("Record-code occurrences").reset_index()
    return ToolResult(table, [idx for idx, code in normalized_pairs if code in selected_codes],
                      "Classification code analysis", "bar", f"Ranked {len(counts)} {level}-level codes from '{classification_col}'. These are record-code occurrences, not patent counts. Multi-code cells are split on semicolons and pipes; spaces are normalized.",
                      analysis_size=len({idx for idx, code in normalized_pairs}))


def tool_inventor_analysis(df: pd.DataFrame, inventor_col: Optional[str] = None,
                           top_n: int = 25) -> ToolResult:
    """Rank inventor names, splitting common multi-name delimiters."""
    inventor_col = inventor_col or _find_column_by_hints(df, {"inventor", "inventedby"})
    if not inventor_col:
        return ToolResult(pd.DataFrame(), [], "Inventor analysis", "none", "Inventor names are not present in this file.", ["No inventor column was found."])
    rows = [(idx, name) for idx, cell in df[inventor_col].items() for name in _split_inventor_values(cell)]
    if not rows:
        return ToolResult(pd.DataFrame(), [], "Inventor analysis", "none", "No inventor names were available.")
    data = pd.DataFrame(rows, columns=["Row", "Inventor"])
    data["key"] = data["Inventor"].map(_inventor_match_key)
    result = (data.groupby("key").agg(**{"Inventor": ("Inventor", "first"), "Patent records": ("Row", "nunique"),
                                          "Name occurrences": ("Row", "size")}).sort_values("Patent records", ascending=False)
              .head(max(1, top_n)).reset_index())
    winner_keys = set(result["key"])
    result = result.drop(columns="key")
    return ToolResult(result, data[data.key.isin(winner_keys)]["Row"].drop_duplicates().tolist(),
                      "Inventor analysis", "bar", f"Counted inventor names in '{inventor_col}'. Comma lists and surname-first forms are split heuristically; name-order variants are normalized. Same-name inventors may still be different people.",
                      ["Inventor identity is uncertain: same-name people may be distinct, and name-order normalization is heuristic."],
                      analysis_size=int(data["Row"].nunique()))


def _inventor_column(df: pd.DataFrame, inventor_col: Optional[str] = None) -> Optional[str]:
    if inventor_col:
        return inventor_col if inventor_col in df.columns else None
    excluded = ("country", "gender", "education", "birth", "age", "count", "number", "citation", "technology", "class", "family", "patent", "date", "status")
    candidates = [c for c in df.columns if "inventor" in re.sub(r"[^a-z]", "", str(c).lower())
                  and not any(term in re.sub(r"[^a-z]", "", str(c).lower()) for term in excluded)]
    return next((c for c in candidates if any(k in re.sub(r"[^a-z]", "", str(c).lower()) for k in ("inventorname", "inventors", "inventedby"))), candidates[0] if candidates else None)


def _inventor_rows(df: pd.DataFrame, inventor_col: Optional[str] = None) -> pd.DataFrame:
    col = _inventor_column(df, inventor_col)
    if not col:
        return pd.DataFrame(columns=["Inventor", "Key", "Record"])
    rows = [{"Inventor": name, "Key": _inventor_match_key(name), "Record": idx}
            for idx, cell in df[col].items() for name in _split_inventor_values(cell)]
    return pd.DataFrame(rows, columns=["Inventor", "Key", "Record"]).drop_duplicates(["Key", "Record"])


def _inventor_missing(title: str, reason: str) -> ToolResult:
    return ToolResult(pd.DataFrame(), [], title, "none", reason, [reason])


def _inventor_ranked_join(df: pd.DataFrame, value_col: str, inventor_col: Optional[str],
                          top_n: int, title: str, value_label: str,
                          agg: str = "count", numeric: bool = False) -> ToolResult:
    if value_col not in df.columns:
        return _inventor_missing(title, f"Required field '{value_col}' is not present in this file.")
    people = _inventor_rows(df, inventor_col)
    if people.empty:
        return _inventor_missing(title, "No recognizable inventor-name field is present in this file.")
    values = df[value_col]
    if numeric:
        values = pd.to_numeric(values, errors="coerce")
    joined = people.join(values.rename("_value"), on="Record").dropna(subset=["_value"])
    if joined.empty:
        return _inventor_missing(title, f"No usable values were found in '{value_col}'.")
    grouped = joined.groupby("Key").agg(Inventor=("Inventor", "first"),
                                          **{value_label: ("_value", agg), "Patent records": ("Record", "nunique")})
    grouped = grouped.sort_values(value_label, ascending=False).head(max(1, int(top_n))).reset_index(drop=True)
    row_ids = joined[joined["Key"].isin(set(people["Key"]))]["Record"].drop_duplicates().tolist()
    return ToolResult(grouped, row_ids, title, "none",
                      f"Ranked {len(grouped)} inventor(s) using {value_label.lower()} from '{value_col}'. Counts are patent records unless stated otherwise.",
                      ["Inventor identity is matched by normalized name text; same-name people may be different individuals."],
                      analysis_size=int(joined["Record"].nunique()))


def tool_inventor_collaboration(df: pd.DataFrame, inventor_col: Optional[str] = None,
                                patent_id_col: Optional[str] = None, top_n: int = 20) -> ToolResult:
    """Count inventors per patent and rank co-inventor pairs."""
    people = _inventor_rows(df, inventor_col)
    if people.empty:
        return _inventor_missing("Inventor collaboration", "No inventor-name field is available.")
    pairs = []
    patent_rows = []
    for record, group in people.groupby("Record", sort=False):
        unique = group.drop_duplicates("Key")
        names = sorted(unique["Inventor"].tolist())
        patent_rows.append({"Record": record, "Distinct inventors": len(unique),
                            "Patent ID": str(df.loc[record, patent_id_col]) if patent_id_col in df and pd.notna(df.loc[record, patent_id_col]) else str(record)})
        for i, left in enumerate(sorted(unique["Key"].tolist())):
            for right in sorted(unique["Key"].tolist())[i + 1:]:
                left_name = unique.loc[unique.Key == left, "Inventor"].iloc[0]
                right_name = unique.loc[unique.Key == right, "Inventor"].iloc[0]
                pairs.append((left_name, right_name))
    collaborator_counts = pd.DataFrame(patent_rows)
    frequent = (pd.DataFrame(pairs, columns=["Inventor A", "Inventor B"]).value_counts()
                .rename("Shared patent records").reset_index().head(max(1, top_n))) if pairs else pd.DataFrame(columns=["Inventor A", "Inventor B", "Shared patent records"])
    return ToolResult({"patent_collaborators": collaborator_counts, "frequent_pairs": frequent},
                      collaborator_counts["Record"].tolist(), "Inventor collaboration", "none",
                      f"Counted distinct inventor names for {len(collaborator_counts)} patent record(s); found {len(pairs)} co-inventor-pair occurrence(s).",
                      ["Inventor matching uses normalized names; same-name people may be distinct."],
                      analysis_size=len(collaborator_counts))


def tool_inventor_country_distribution(df: pd.DataFrame, inventor_country_col: Optional[str] = None,
                                       inventor_col: Optional[str] = None, top_n: int = 20) -> ToolResult:
    """Aggregate inventor-country metadata and calculate its share."""
    inventor_country_col = inventor_country_col or _find_column_by_hints(df, {"inventorcountry", "countryofinventor", "inventorlocationcountry"})
    if not inventor_country_col:
        return _inventor_missing("Inventor country distribution", "No inventor-specific country field is present; patent publication country is not a substitute.")
    values = df[inventor_country_col].fillna("").astype(str).str.split(r"[;|\n]+", regex=True).explode().str.strip()
    all_counts = values[values.ne("")].value_counts()
    counts = all_counts.head(max(1, int(top_n)))
    table = counts.rename_axis("Inventor country").rename("Inventor-country records").reset_index()
    total = int(all_counts.sum())
    table["Share of all inventor-country entries (%)"] = (table["Inventor-country records"] / total * 100).round(2) if total else 0
    return ToolResult(table, df.index[df[inventor_country_col].notna()].tolist(), "Inventor country distribution", "bar",
                      f"Country shares use inventor-country entries from '{inventor_country_col}', not patent filing jurisdiction.",
                      analysis_size=int(df[inventor_country_col].notna().sum()))


def tool_inventor_family_overlap(df: pd.DataFrame, inventor_col: Optional[str] = None,
                                 family_col: Optional[str] = None, top_n: int = 100) -> ToolResult:
    """Find inventor names observed in multiple patent families."""
    family_col = family_col or _find_column_by_hints(df, {"patentfamily", "familyid", "familyidentifier", "docdbfamily", "simplefamily", "extendedfamily"})
    people = _inventor_rows(df, inventor_col)
    if not family_col:
        return _inventor_missing("Inventor family overlap", "No family identifier is present in this file.")
    if people.empty:
        return _inventor_missing("Inventor family overlap", "No inventor-name field is present in this file.")
    people["Family"] = people["Record"].map(df[family_col])
    people = people.dropna(subset=["Family"])
    group = people.groupby("Key").agg(Inventor=("Inventor", "first"), Families=("Family", lambda s: sorted(set(map(str, s)))),
                                       Family_count=("Family", "nunique"), Patent_records=("Record", "nunique"))
    table = group[group.Family_count.gt(1)].sort_values(["Family_count", "Patent_records"], ascending=False).head(max(1, int(top_n))).reset_index(drop=True)
    return ToolResult(table, people[people.Key.isin(set(group[group.Family_count.gt(1)].index))]["Record"].drop_duplicates().tolist(),
                      "Inventor family overlap", "none", f"Found {len(table)} inventor(s) appearing across more than one family.",
                      ["Inventor identity is inferred from normalized name text."], analysis_size=len(people["Record"].unique()))


def tool_inventor_citation_analysis(df: pd.DataFrame, citation_count_col: Optional[str] = None,
                                    inventor_col: Optional[str] = None, top_n: int = 20) -> ToolResult:
    citation_count_col = citation_count_col or _find_column_by_hints(df, {"forwardcitation", "citationcount", "citedbycount", "timescited"})
    if not citation_count_col:
        return _inventor_missing("Inventor citation analysis", "No numeric patent citation-count field is present.")
    return _inventor_ranked_join(df, citation_count_col, inventor_col, top_n,
                                 "Inventor citation analysis", "Total citations", agg="sum", numeric=True)


def tool_inventor_assignee_overlap(df: pd.DataFrame, inventor_col: Optional[str] = None,
                                   assignee_col: Optional[str] = None, top_n: int = 100) -> ToolResult:
    assignee_col = assignee_col or _find_owner_column(df)
    people = _inventor_rows(df, inventor_col)
    if not assignee_col or people.empty:
        return _inventor_missing("Inventor-assignee overlap", "Inventor names and owner names are both required in the file.")
    rows = []
    for _, person in people.iterrows():
        owners = _split_analysis_values(df.loc[person.Record, assignee_col])
        for owner in owners:
            rows.append({"Key": person.Key, "Inventor": person.Inventor, "Assignee": _owner_correction(owner), "Record": person.Record})
    data = pd.DataFrame(rows)
    if data.empty:
        return _inventor_missing("Inventor-assignee overlap", "No inventor-assignee associations were available.")
    grouped = data.groupby("Key").agg(Inventor=("Inventor", "first"), Assignees=("Assignee", lambda s: sorted(set(s))),
                                       Assignee_count=("Assignee", "nunique"), Patent_records=("Record", "nunique"))
    table = grouped[grouped.Assignee_count.gt(1)].sort_values(["Assignee_count", "Patent_records"], ascending=False).head(max(1, int(top_n))).reset_index(drop=True)
    return ToolResult(table, data[data.Key.isin(set(grouped[grouped.Assignee_count.gt(1)].index))]["Record"].drop_duplicates().tolist(),
                      "Inventor-assignee overlap", "none", f"Found {len(table)} inventor(s) associated with multiple assignees in this file.",
                      ["Owner labels are file-derived and only approved saved name corrections are applied."], analysis_size=int(data.Record.nunique()))


def tool_inventor_age_analysis(df: pd.DataFrame, birth_date_col: Optional[str] = None,
                               filing_date_col: Optional[str] = None, inventor_col: Optional[str] = None,
                               top_n: int = 20) -> ToolResult:
    birth_date_col = birth_date_col or _find_column_by_hints(df, {"inventorbirthdate", "birthdateinventor", "dateofbirthinventor", "dateofbirth", "birthdate", "dob"})
    filing_date_col = filing_date_col or _find_column_by_hints(df, {"filingdate", "applicationdate", "dateoffiling"})
    if not birth_date_col or not filing_date_col:
        return _inventor_missing("Inventor age analysis", "Inventor birth dates and filing dates are both required; birth-date metadata is not available in this file.")
    birth, filing = _analysis_dates(df[birth_date_col]), _analysis_dates(df[filing_date_col])
    age = (filing - birth).dt.days / 365.2425
    people = _inventor_rows(df, inventor_col)
    if people.empty:
        return _inventor_missing("Inventor age analysis", "No inventor-name field is present.")
    people["Age at filing"] = people["Record"].map(age)
    invalid_age_rows = int(people["Age at filing"].lt(0).sum())
    data = people[people["Age at filing"].ge(0)].dropna(subset=["Age at filing"])
    table = data.groupby("Key").agg(Inventor=("Inventor", "first"), Patent_records=("Record", "nunique"),
                                     Mean_age_at_filing=("Age at filing", "mean"), Median_age_at_filing=("Age at filing", "median")).sort_values("Patent_records", ascending=False).head(max(1, int(top_n))).reset_index(drop=True)
    warnings = ["Age results depend on accurate birth-date metadata."]
    approximate_birth_years = int((df[birth_date_col].astype("string").str.fullmatch(r"\d{4}", na=False)).sum())
    if approximate_birth_years:
        warnings.append(f"{approximate_birth_years} birth-date value(s) contain only a year, so those ages are approximate.")
    if invalid_age_rows:
        warnings.append(f"Excluded {invalid_age_rows} inventor-record pair(s) with birth dates after filing dates.")
    return ToolResult(table, data.Record.drop_duplicates().tolist(), "Inventor age at filing", "none",
                      f"Calculated age from '{birth_date_col}' and '{filing_date_col}' for {len(data)} inventor-record pair(s). Invalid or partial dates are excluded.",
                      warnings, analysis_size=int(data.Record.nunique()))


def _inventor_metadata_distribution(df: pd.DataFrame, metadata_col: Optional[str], hints: set[str],
                                    inventor_col: Optional[str], title: str, label: str,
                                    top_n: int = 20) -> ToolResult:
    metadata_col = metadata_col or _find_column_by_hints(df, hints)
    if not metadata_col:
        return _inventor_missing(title, f"No inventor {label.lower()} metadata field is present in this file.")
    people = _inventor_rows(df, inventor_col)
    if people.empty:
        return _inventor_missing(title, "No inventor-name field is present.")
    people[label] = people.Record.map(df[metadata_col])
    data = people.dropna(subset=[label])
    counts = data.groupby(label).agg(Inventors=("Key", "nunique"), Patent_records=("Record", "nunique")).sort_values("Inventors", ascending=False).head(max(1, int(top_n))).reset_index()
    return ToolResult(counts, data.Record.drop_duplicates().tolist(), title, "bar",
                      f"Grouped inventor records by the file-provided '{metadata_col}' field. This is metadata coverage, not inferred demographic information.",
                      analysis_size=int(data.Record.nunique()))


def tool_inventor_gender_distribution(df: pd.DataFrame, gender_col: Optional[str] = None,
                                      inventor_col: Optional[str] = None, top_n: int = 20) -> ToolResult:
    return _inventor_metadata_distribution(df, gender_col, {"inventorgender", "genderofinventor"}, inventor_col,
                                           "Inventor gender distribution", "Gender", top_n)


def tool_inventor_education_level(df: pd.DataFrame, education_col: Optional[str] = None,
                                  inventor_col: Optional[str] = None, top_n: int = 20) -> ToolResult:
    return _inventor_metadata_distribution(df, education_col, {"inventoreducation", "educationlevelinventor", "inventoreducationlevel"}, inventor_col,
                                           "Inventor education level", "Education level", top_n)


def tool_inventor_employment_history(df: pd.DataFrame, inventor_col: Optional[str] = None,
                                     assignee_col: Optional[str] = None, date_col: Optional[str] = None,
                                     top_n: int = 500) -> ToolResult:
    assignee_col = assignee_col or _find_owner_column(df)
    date_col = date_col or _find_date_col(df)
    if not assignee_col or not date_col:
        return _inventor_missing("Inventor employment history", "Inventor history requires owner and date columns in this file.")
    people = _inventor_rows(df, inventor_col)
    if people.empty:
        return _inventor_missing("Inventor employment history", "No inventor-name field is present.")
    people["Assignee"] = people.Record.map(df[assignee_col]).map(lambda x: "; ".join(_owner_correction(v) for v in _split_analysis_values(x)))
    people["Year"] = people.Record.map(_year_values(df[date_col]))
    table = people.dropna(subset=["Year"]).drop_duplicates(["Key", "Assignee", "Year"]).sort_values(["Key", "Year"]).head(max(1, int(top_n)))
    table = table[["Inventor", "Assignee", "Year", "Record"]].reset_index(drop=True)
    return ToolResult(table, people.Record.drop_duplicates().tolist(), "Inventor employment timeline", "none",
                      f"Timeline is inferred from assignee and '{date_col}' values on patent records; it does not prove employment dates.",
                      ["Patent co-inventorship/assignee data is not a verified employment history."], analysis_size=int(people.Record.nunique()))


def tool_inventor_patent_lifecycle(df: pd.DataFrame, inventor_col: Optional[str] = None,
                                   filing_date_col: Optional[str] = None,
                                   grant_date_col: Optional[str] = None,
                                   expiration_date_col: Optional[str] = None,
                                   top_n: int = 100) -> ToolResult:
    filing_date_col = filing_date_col or _find_column_by_hints(df, {"filingdate", "applicationdate", "dateoffiling"})
    grant_date_col = grant_date_col or _find_column_by_hints(df, {"grantdate", "dateofgrant", "issuedate"})
    expiration_date_col = expiration_date_col or _find_column_by_hints(df, {"expirationdate", "expirydate", "expiration", "expiry"})
    if not any((filing_date_col, grant_date_col, expiration_date_col)):
        return _inventor_missing("Inventor patent lifecycle", "No filing, grant, or expiry date fields are available.")
    people = _inventor_rows(df, inventor_col)
    if people.empty:
        return _inventor_missing("Inventor patent lifecycle", "No inventor-name field is present.")
    for label, col in (("Filing date", filing_date_col), ("Grant date", grant_date_col), ("Expiry date", expiration_date_col)):
        if col and col in df:
            people[label] = people.Record.map(_analysis_dates(df[col]))
    agg = {"Patent records": ("Record", "nunique")}
    for label in ("Filing date", "Grant date", "Expiry date"):
        if label in people:
            agg[f"Records with {label.lower()}"] = (label, "count")
    table = people.groupby("Key").agg(Inventor=("Inventor", "first"), **agg).sort_values("Patent records", ascending=False).head(max(1, int(top_n))).reset_index(drop=True)
    return ToolResult(table, people.Record.drop_duplicates().tolist(), "Inventor patent lifecycle", "none",
                      "Lifecycle milestones are limited to dates recorded in this file; expiry does not establish current legal status.",
                      analysis_size=int(people.Record.nunique()))


def tool_inventor_patent_citations_over_time(df: pd.DataFrame, citation_date_col: Optional[str] = None,
                                             inventor_col: Optional[str] = None, top_n: int = 100) -> ToolResult:
    citation_date_col = citation_date_col or _find_column_by_hints(df, {"citationdate", "dateofcitation", "citedate", "citationeventdate"})
    if not citation_date_col:
        return _inventor_missing("Inventor citations over time", "Citation event dates are not present; patent publication dates cannot show when citations occurred.")
    people = _inventor_rows(df, inventor_col)
    if people.empty:
        return _inventor_missing("Inventor citations over time", "No inventor-name field is present.")
    event_date = _analysis_dates(df[citation_date_col])
    people["Citation year"] = people.Record.map(event_date.dt.year)
    table = people.dropna(subset=["Citation year"]).groupby(["Inventor", "Citation year"]).agg(Citation_events=("Record", "size"), Patent_records=("Record", "nunique")).sort_values(["Citation year", "Citation_events"], ascending=[True, False]).head(max(1, int(top_n))).reset_index()
    return ToolResult(table, people.Record.drop_duplicates().tolist(), "Inventor patent citations over time", "none",
                      f"Citation events are grouped by year from '{citation_date_col}'.", analysis_size=int(people.Record.nunique()))


def tool_inventor_patent_type_distribution(df: pd.DataFrame, patent_type_col: Optional[str] = None,
                                           inventor_col: Optional[str] = None, top_n: int = 20) -> ToolResult:
    patent_type_col = patent_type_col or _find_column_by_hints(df, {"patenttype", "documenttype", "inventiontype", "applicationtype"})
    if not patent_type_col:
        return _inventor_missing("Inventor patent type distribution", "No patent type field is present in this file.")
    people = _inventor_rows(df, inventor_col)
    if people.empty:
        return _inventor_missing("Inventor patent type distribution", "No inventor-name field is present.")
    people["Patent type"] = people.Record.map(df[patent_type_col])
    data = people.dropna(subset=["Patent type"])
    table = data.groupby(["Inventor", "Patent type"]).agg(Patent_records=("Record", "nunique")).sort_values("Patent_records", ascending=False).head(max(1, int(top_n))).reset_index()
    return ToolResult(table, data.Record.drop_duplicates().tolist(), "Inventor patent type distribution", "none",
                      f"Patent types are counted per inventor from '{patent_type_col}'.", analysis_size=int(data.Record.nunique()))


def tool_inventor_patent_technology_overlap(df: pd.DataFrame, classification_col: Optional[str] = None,
                                            inventor_col: Optional[str] = None, top_n: int = 20) -> ToolResult:
    classification_col = classification_col or _find_column_by_hints(df, {"cpc", "ipc", "classification", "classcode"})
    if not classification_col:
        return _inventor_missing("Inventor technology overlap", "No CPC/IPC classification field is present.")
    people = _inventor_rows(df, inventor_col)
    if people.empty:
        return _inventor_missing("Inventor technology overlap", "No inventor-name field is present.")
    people["Codes"] = people.Record.map(df[classification_col]).map(_split_classification_values)
    data = people.explode("Codes").dropna(subset=["Codes"])
    table = data.groupby("Key").agg(Inventor=("Inventor", "first"),
                                     Classifications=("Codes", lambda x: sorted(set(re.sub(r"\s+", "", str(v)).upper() for v in x))),
                                     Classification_count=("Codes", "nunique"), Patent_records=("Record", "nunique")).sort_values(["Classification_count", "Patent_records"], ascending=False).head(max(1, int(top_n))).reset_index(drop=True)
    return ToolResult(table, data.Record.drop_duplicates().tolist(), "Inventor technology overlap", "none",
                      f"Lists distinct classification codes per inventor from '{classification_col}'.", analysis_size=int(data.Record.nunique()))


def tool_inventor_patent_impact_factor(df: pd.DataFrame, citation_count_col: Optional[str] = None,
                                       filing_date_col: Optional[str] = None,
                                       inventor_col: Optional[str] = None, top_n: int = 20) -> ToolResult:
    citation_count_col = citation_count_col or _find_column_by_hints(df, {"forwardcitation", "citationcount", "citedbycount", "timescited"})
    filing_date_col = filing_date_col or _find_column_by_hints(df, {"publicationdate", "filingdate", "applicationdate", "dateoffiling"})
    if not citation_count_col or not filing_date_col:
        return _inventor_missing("Inventor patent impact factor", "Citation counts and a filing/publication date are both required.")
    people = _inventor_rows(df, inventor_col)
    if people.empty:
        return _inventor_missing("Inventor patent impact factor", "No inventor-name field is present.")
    citations = pd.to_numeric(df[citation_count_col], errors="coerce")
    years = _year_values(df[filing_date_col])
    exposure = (pd.Timestamp.now().year - years + 1).clip(lower=1)
    people["Citations"] = people.Record.map(citations)
    people["Exposure years"] = people.Record.map(exposure)
    people["Citations per year"] = people["Citations"] / people["Exposure years"]
    valid_people = people.dropna(subset=["Citations", "Exposure years"])
    table = valid_people.groupby("Key").agg(Inventor=("Inventor", "first"), Patent_records=("Record", "nunique"),
                                       Total_citations=("Citations", "sum"), Mean_citations_per_year=("Citations per year", "mean")).sort_values("Mean_citations_per_year", ascending=False).head(max(1, int(top_n))).reset_index(drop=True)
    return ToolResult(table, valid_people.Record.drop_duplicates().tolist(), "Inventor citation impact factor", "none",
                      "Simple age-normalized metric: patent citation count divided by years since filing/publication, averaged per inventor. Not a standardized bibliometric impact factor.",
                      ["Citation counts are time-dependent, and this simple normalization does not adjust for field or patent age distributions."], analysis_size=int(valid_people.Record.nunique()))


def tool_inventor_patent_collaboration_network(df: pd.DataFrame, inventor_col: Optional[str] = None,
                                               top_n: int = 200) -> ToolResult:
    result = tool_inventor_collaboration(df, inventor_col=inventor_col, top_n=top_n)
    if not isinstance(result.value, dict):
        return result
    pairs = result.value["frequent_pairs"]
    if pairs.empty:
        nodes = pd.DataFrame(columns=["Inventor", "Collaborators", "Pair records"])
    else:
        edges = pairs.rename(columns={"Inventor A": "Source", "Inventor B": "Target", "Shared patent records": "Weight"})
        nodes = pd.concat([edges[["Source", "Weight"]].rename(columns={"Source": "Inventor"}),
                           edges[["Target", "Weight"]].rename(columns={"Target": "Inventor"})]).groupby("Inventor").agg(Collaborators=("Inventor", "size"), Pair_records=("Weight", "sum")).sort_values("Collaborators", ascending=False).reset_index()
        result.value = {"edges": edges, "nodes": nodes}
    result.description = "Inventor patent collaboration network"
    return result


def tool_inventor_patent_renewal_rate(df: pd.DataFrame, renewal_col: Optional[str] = None,
                                      inventor_col: Optional[str] = None, top_n: int = 20) -> ToolResult:
    renewal_col = renewal_col or _find_column_by_hints(df, {"renewal", "renewed", "annuitypaid", "maintenancefee"})
    if not renewal_col:
        return _inventor_missing("Inventor patent renewal rate", "No renewal, annuity, or maintenance-fee field is present; renewal cannot be inferred from grant status.")
    people = _inventor_rows(df, inventor_col)
    if people.empty:
        return _inventor_missing("Inventor patent renewal rate", "No inventor-name field is present.")
    values = df[renewal_col].astype("string").str.strip().str.lower()
    truthy = values.isin({"yes", "true", "1", "renewed", "paid", "active"})
    falsey = values.isin({"no", "false", "0", "not renewed", "unpaid", "inactive"})
    known = truthy | falsey
    people["Renewed"] = people.Record.map(truthy)
    people["Known renewal status"] = people.Record.map(known).fillna(False)
    data = people[people["Known renewal status"]]
    table = data.groupby("Key").agg(Inventor=("Inventor", "first"), Patent_records=("Record", "nunique"), Renewed_records=("Renewed", "sum")).reset_index(drop=True)
    table["Renewal rate (%)"] = (table.Renewed_records / table.Patent_records * 100).round(2)
    table = table.sort_values("Renewal rate (%)", ascending=False).head(max(1, int(top_n)))
    return ToolResult(table, data.Record.drop_duplicates().tolist(), "Inventor patent renewal rate", "none",
                      f"Renewal rate uses explicit positive/negative renewal values in '{renewal_col}'; unrecognized values are excluded.", analysis_size=int(data.Record.nunique()))


def tool_inventor_patent_licensing_activity(df: pd.DataFrame, license_col: Optional[str] = None,
                                            inventor_col: Optional[str] = None, top_n: int = 20) -> ToolResult:
    license_col = license_col or _find_column_by_hints(df, {"license", "licensed", "licensing", "licensee"})
    if not license_col:
        return _inventor_missing("Inventor patent licensing activity", "No licensing field is present; licensing activity cannot be inferred from citations or assignee data.")
    people = _inventor_rows(df, inventor_col)
    if people.empty:
        return _inventor_missing("Inventor patent licensing activity", "No inventor-name field is present.")
    values = df[license_col].astype("string").str.strip().str.lower()
    negative = values.str.contains(r"not licen[cs]ed|unlicensed|no license|no licence", regex=True, na=False) | values.isin({"no", "false", "0"})
    positive = values.isin({"yes", "true", "1", "licensed", "active", "executed"}) | (values.str.contains(r"licen[cs]ed|licensee|licencee", regex=True, na=False) & ~negative)
    known = positive | negative
    people["Licensed"] = people.Record.map(positive)
    people["Known licensing status"] = people.Record.map(known).fillna(False)
    data = people[people["Known licensing status"]]
    table = data.groupby("Key").agg(Inventor=("Inventor", "first"), Patent_records=("Record", "nunique"), Licensed_records=("Licensed", "sum")).sort_values("Licensed_records", ascending=False).head(max(1, int(top_n))).reset_index(drop=True)
    return ToolResult(table, data.Record.drop_duplicates().tolist(), "Inventor patent licensing activity", "none",
                      f"Counts are based on explicit positive/negative license data in '{license_col}'; unrecognized values are excluded.", analysis_size=int(data.Record.nunique()))


def tool_inventor_patent_legal_status(df: pd.DataFrame, status_col: Optional[str] = None,
                                      inventor_col: Optional[str] = None, top_n: int = 100) -> ToolResult:
    status_col = status_col or _find_column_by_hints(df, {"legalstatus", "patentstatus", "status"})
    if not status_col:
        return _inventor_missing("Inventor patent legal status", "No legal-status field is present.")
    people = _inventor_rows(df, inventor_col)
    if people.empty:
        return _inventor_missing("Inventor patent legal status", "No inventor-name field is present.")
    people["Legal status"] = people.Record.map(df[status_col]).fillna("Unknown").astype(str)
    table = people.groupby(["Key", "Legal status"]).agg(Inventor=("Inventor", "first"), Patent_records=("Record", "nunique")).reset_index().sort_values("Patent_records", ascending=False).head(max(1, int(top_n))).drop(columns="Key")
    return ToolResult(table, people.Record.drop_duplicates().tolist(), "Inventor patent legal status", "none",
                      f"Groups patent-record status labels from '{status_col}'; labels are not a current legal determination.",
                      ["Status categories are as reported in the uploaded file."], analysis_size=int(people.Record.nunique()))


def tool_inventor_patent_family_size(df: pd.DataFrame, family_col: Optional[str] = None,
                                    patent_id_col: Optional[str] = None,
                                    inventor_col: Optional[str] = None, top_n: int = 100) -> ToolResult:
    family_col = family_col or _find_column_by_hints(df, {"patentfamily", "familyid", "familyidentifier", "docdbfamily", "simplefamily", "extendedfamily"})
    if not family_col:
        return _inventor_missing("Inventor patent family size", "No patent-family identifier field is present.")
    people = _inventor_rows(df, inventor_col)
    if people.empty:
        return _inventor_missing("Inventor patent family size", "No inventor-name field is present.")
    people["Family"] = people.Record.map(df[family_col])
    patent_id_col = patent_id_col or _find_column_by_hints(df, PATENT_ID_HINTS)
    if patent_id_col:
        people["Patent ID"] = people.Record.map(df[patent_id_col]).map(_normalize_patent_id)
    else:
        people["Patent ID"] = people["Record"].astype(str)
    data = people.dropna(subset=["Family"]).copy()
    family_sizes = data.groupby("Family")["Patent ID"].nunique()
    data["Family size"] = data["Family"].map(family_sizes)
    table = data.groupby("Key").agg(Inventor=("Inventor", "first"), Families=("Family", "nunique"),
                                     Mean_family_size=("Family size", "mean"), Max_family_size=("Family size", "max"), Patent_records=("Record", "nunique")).sort_values(["Families", "Mean_family_size"], ascending=False).head(max(1, int(top_n))).reset_index(drop=True)
    return ToolResult(table, data.Record.drop_duplicates().tolist(), "Inventor patent family size", "none",
                      f"Family size counts distinct patent IDs in each family; row count is used when no patent ID field exists.",
                      analysis_size=int(data.Record.nunique()))


def tool_inventor_patent_family_citations(df: pd.DataFrame, family_col: Optional[str] = None,
                                          citation_count_col: Optional[str] = None,
                                          inventor_col: Optional[str] = None, top_n: int = 100) -> ToolResult:
    family_col = family_col or _find_column_by_hints(df, {"patentfamily", "familyid", "familyidentifier", "docdbfamily", "simplefamily", "extendedfamily"})
    citation_count_col = citation_count_col or _find_column_by_hints(df, {"forwardcitation", "citationcount", "citedbycount", "timescited"})
    if not family_col or not citation_count_col:
        return _inventor_missing("Inventor family citations", "Both family IDs and patent-level citation counts are required.")
    people = _inventor_rows(df, inventor_col)
    if people.empty:
        return _inventor_missing("Inventor family citations", "No inventor-name field is present.")
    people["Family"] = people.Record.map(df[family_col])
    people["Citations"] = people.Record.map(pd.to_numeric(df[citation_count_col], errors="coerce"))
    data = people.dropna(subset=["Family"]).copy()
    family_cites = data.groupby(["Key", "Family"]).agg(Inventor=("Inventor", "first"), Family_citations=("Citations", "sum"), Patent_records=("Record", "nunique")).reset_index()
    table = family_cites.groupby("Key").agg(Inventor=("Inventor", "first"), Families=("Family", "nunique"),
                                             Family_citations=("Family_citations", "sum"), Mean_citations_per_family=("Family_citations", "mean")).sort_values("Family_citations", ascending=False).head(max(1, int(top_n))).reset_index(drop=True)
    return ToolResult(table, data.Record.drop_duplicates().tolist(), "Inventor patent family citations", "none",
                      "Sums supplied patent-level citation counts within each inventor-family pair; citations are not deduplicated across patents unless the source values are already family-level.",
                      analysis_size=int(data.Record.nunique()))


def tool_compare_datasets(df: pd.DataFrame, other_dataset: str,
                         other_df: Optional[pd.DataFrame] = None) -> ToolResult:
    """Compare high-level coverage and schema for two separately loaded datasets."""
    if other_df is None:
        return _inventor_missing("Dataset comparison", f"Dataset '{other_dataset}' is not available for comparison.")
    columns_a, columns_b = set(map(str, df.columns)), set(map(str, other_df.columns))
    common = sorted(columns_a & columns_b)
    only_a, only_b = sorted(columns_a - columns_b), sorted(columns_b - columns_a)
    date_a, date_b = _find_date_col(df), _find_date_col(other_df)
    id_a, id_b = _find_column_by_hints(df, PATENT_ID_HINTS), _find_column_by_hints(other_df, PATENT_ID_HINTS)
    rows = [
        {"Measure": "Record rows", "Active dataset": len(df), other_dataset: len(other_df)},
        {"Measure": "Columns", "Active dataset": len(columns_a), other_dataset: len(columns_b)},
        {"Measure": "Common column names", "Active dataset": len(common), other_dataset: len(common)},
        {"Measure": "Dataset-specific columns", "Active dataset": len(only_a), other_dataset: len(only_b)},
    ]
    if date_a or date_b:
        def date_span(frame, col):
            if not col: return "Unavailable"
            years = _year_values(frame[col]).dropna()
            return f"{int(years.min())}–{int(years.max())}" if len(years) else "No valid dates"
        rows.append({"Measure": "Date coverage", "Active dataset": date_span(df, date_a), other_dataset: date_span(other_df, date_b)})
    if id_a and id_b:
        ids_a = set(df[id_a].map(_normalize_patent_id)) - {""}
        ids_b = set(other_df[id_b].map(_normalize_patent_id)) - {""}
        rows.append({"Measure": "Distinct patent IDs", "Active dataset": len(ids_a), other_dataset: len(ids_b)})
        rows.append({"Measure": "Shared patent IDs", "Active dataset": len(ids_a & ids_b), other_dataset: len(ids_a & ids_b)})
    table = pd.DataFrame(rows)
    return ToolResult({"summary": table, "common_columns": common,
                       "active_only_columns": only_a, "other_only_columns": only_b}, df.index.tolist(),
                      "Dataset comparison", "none",
                      f"Compared the active dataset ({len(df)} records) with '{other_dataset}' ({len(other_df)} records). Files remain separate; only identically named fields are treated as common.",
                      analysis_size=len(df))


def tool_compare_dataset_column(df: pd.DataFrame, other_dataset: str, column: str,
                                other_df: Optional[pd.DataFrame] = None,
                                top_n: int = 30) -> ToolResult:
    """Compare counts or numeric summaries for a same-named field across datasets."""
    if other_df is None:
        return _inventor_missing("Cross-dataset field comparison", f"Dataset '{other_dataset}' is not available.")
    if column not in df.columns or column not in other_df.columns:
        return ToolResult(pd.DataFrame(), [], "Cross-dataset field comparison", "none",
                          f"Column '{column}' must exist in both datasets; it does not.",
                          ["Use the dataset comparison tool to inspect common and dataset-specific columns."])
    left, right = df[column], other_df[column]
    if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
        rows = []
        for label, series in (("Active dataset", left), (other_dataset, right)):
            values = pd.to_numeric(series, errors="coerce").dropna()
            rows.append({"Dataset": label, "Records": int(values.size), "Missing": int(series.isna().sum()),
                         "Mean": values.mean(), "Median": values.median(), "Minimum": values.min(), "Maximum": values.max()})
        table = pd.DataFrame(rows)
        summary = f"Compared numeric summaries for '{column}' across two datasets."
    else:
        a = _ranking_counts(df, column) if _is_company_column(column) else left.dropna().astype(str).value_counts()
        b = _ranking_counts(other_df, column) if _is_company_column(column) else right.dropna().astype(str).value_counts()
        table = pd.concat([a.rename("Active count"), b.rename(f"{other_dataset} count")], axis=1).fillna(0)
        table.index.name = column
        table[f"Active share (%)"] = (table["Active count"] / max(1, int(left.notna().sum())) * 100).round(2)
        table[f"{other_dataset} share (%)"] = (table[f"{other_dataset} count"] / max(1, int(right.notna().sum())) * 100).round(2)
        table = table.sort_values(["Active count", f"{other_dataset} count"], ascending=False).head(max(1, int(top_n))).reset_index()
        summary = f"Compared the value distribution of '{column}' by record count and share; results use only identically named columns."
    return ToolResult(table, df.index.tolist(), f"Compare field: {column}", "none", summary,
                      warnings=["Counts describe records, not distinct inventions or patent families."], analysis_size=len(df))


def tool_compare_dataset_patent_ids(df: pd.DataFrame, other_dataset: str,
                                    patent_id_col: Optional[str] = None,
                                    other_df: Optional[pd.DataFrame] = None) -> ToolResult:
    """Compare normalized patent-ID sets across two datasets."""
    if other_df is None:
        return _inventor_missing("Cross-dataset patent ID comparison", f"Dataset '{other_dataset}' is not available.")
    patent_id_col = patent_id_col or _find_column_by_hints(df, PATENT_ID_HINTS)
    other_id_col = _find_column_by_hints(other_df, PATENT_ID_HINTS)
    if not patent_id_col or not other_id_col:
        return ToolResult(pd.DataFrame(), [], "Cross-dataset patent ID comparison", "none",
                          "Both datasets need a recognizable patent identifier column to compare overlap.",
                          [f"Active ID field: {patent_id_col or 'not found'}; '{other_dataset}' ID field: {other_id_col or 'not found'}."])
    def mapping(frame, col):
        result = {}
        for value in frame[col].dropna():
            token = _normalize_patent_id(value)
            if token: result.setdefault(token, str(value))
        return result
    a, b = mapping(df, patent_id_col), mapping(other_df, other_id_col)
    shared = sorted(a.keys() & b.keys())
    only_a, only_b = sorted(a.keys() - b.keys()), sorted(b.keys() - a.keys())
    metrics = pd.DataFrame([
        {"Measure": "Distinct IDs", "Active dataset": len(a), other_dataset: len(b)},
        {"Measure": "Shared IDs", "Active dataset": len(shared), other_dataset: len(shared)},
        {"Measure": "IDs only in dataset", "Active dataset": len(only_a), other_dataset: len(only_b)},
    ])
    detail_rows = ([{"Match": "Shared", "Normalized ID": token, "Active ID": a[token], f"{other_dataset} ID": b[token]} for token in shared[:500]]
                   + [{"Match": "Active only", "Normalized ID": token, "Active ID": a[token], f"{other_dataset} ID": ""} for token in only_a[:500]]
                   + [{"Match": f"{other_dataset} only", "Normalized ID": token, "Active ID": "", f"{other_dataset} ID": b[token]} for token in only_b[:500]])
    detail = pd.DataFrame(detail_rows, columns=["Match", "Normalized ID", "Active ID", f"{other_dataset} ID"])
    return ToolResult({"metrics": metrics, "overlap_and_unique_ids": detail}, df.index.tolist(),
                      "Cross-dataset patent ID overlap", "none",
                      f"Found {len(shared)} shared normalized patent IDs ({len(only_a)} only in the active dataset; {len(only_b)} only in '{other_dataset}').",
                      analysis_size=len(df))


def tool_compare_dataset_trends(df: pd.DataFrame, other_dataset: str,
                                date_col: Optional[str] = None,
                                other_df: Optional[pd.DataFrame] = None) -> ToolResult:
    """Compare zero-filled yearly record trends between two datasets."""
    if other_df is None:
        return _inventor_missing("Cross-dataset yearly trend", f"Dataset '{other_dataset}' is not available.")
    date_col = date_col or _find_date_col(df)
    other_date_col = _find_date_col(other_df)
    if not date_col or not other_date_col:
        return ToolResult(pd.DataFrame(), [], "Cross-dataset yearly trend", "none",
                          "Both datasets need a usable date column for trend comparison.",
                          [f"Active date field: {date_col or 'not found'}; '{other_dataset}' date field: {other_date_col or 'not found'}."])
    years_a, years_b = _year_values(df[date_col]).dropna().astype(int), _year_values(other_df[other_date_col]).dropna().astype(int)
    observed_years = set(years_a.tolist()) | set(years_b.tolist())
    if not observed_years:
        return ToolResult(pd.DataFrame(), [], "Cross-dataset yearly trend", "none", "No valid years found in either dataset.")
    all_years = list(range(min(observed_years), max(observed_years) + 1))
    table = pd.DataFrame({"Year": all_years,
                          "Active dataset": [int(years_a.eq(year).sum()) for year in all_years],
                          other_dataset: [int(years_b.eq(year).sum()) for year in all_years]})
    table["Difference (active - other)"] = table["Active dataset"] - table[other_dataset]
    return ToolResult(table, df.index.tolist(), "Cross-dataset yearly trend", "none",
                      f"Compared zero-filled yearly record counts using '{date_col}' and '{other_date_col}'.",
                      analysis_size=len(df))


def tool_compare_selected_datasets(
    df: pd.DataFrame,
    dataset_names: List[str],
    analysis: str = "overview",
    column: Optional[str] = None,
    date_col: Optional[str] = None,
    comparison_datasets: Optional[Dict[str, pd.DataFrame]] = None,
) -> ToolResult:
    """Compare every dataset selected for this chat question without a primary file."""
    available = comparison_datasets or {}
    names = list(dict.fromkeys(str(name) for name in dataset_names))
    missing_names = [name for name in names if name not in available]
    if missing_names:
        return ToolResult(pd.DataFrame(), [], "Selected dataset comparison", "none",
                          "Some selected datasets are no longer available.",
                          [f"Unavailable: {', '.join(missing_names)}"])
    if len(names) < 2:
        return ToolResult(pd.DataFrame(), [], "Selected dataset comparison", "none",
                          "Select at least two datasets to compare.")
    frames = {name: available[name] for name in names}
    analysis = str(analysis).strip().lower().replace("-", "_").replace(" ", "_")

    if analysis in {"overview", "coverage"}:
        common_cols = set(map(str, next(iter(frames.values())).columns))
        for frame in list(frames.values())[1:]:
            common_cols &= set(map(str, frame.columns))
        rows = []
        for name, frame in frames.items():
            date = _find_date_col(frame)
            years = _year_values(frame[date]).dropna() if date else pd.Series(dtype=float)
            patent_id = _find_column_by_hints(frame, PATENT_ID_HINTS)
            patent_ids = frame[patent_id].map(_normalize_patent_id).replace("", pd.NA).nunique() if patent_id else None
            rows.append({"Dataset": name, "Records": len(frame), "Columns": len(frame.columns),
                         "Distinct patent IDs": patent_ids,
                         "Date field": date or "Unavailable",
                         "Date coverage": f"{int(years.min())}–{int(years.max())}" if len(years) else "Unavailable"})
        value = {"dataset_summary": pd.DataFrame(rows), "common_columns": sorted(common_cols)}
        summary = f"Compared coverage for {len(frames)} selected datasets; {len(common_cols)} column names are common to every file."
    elif analysis in {"field", "column", "distribution", "numeric"}:
        if not column:
            return ToolResult(pd.DataFrame(), [], "Selected dataset field comparison", "none",
                              "Provide a shared column name to compare.")
        if any(column not in frame.columns for frame in frames.values()):
            return ToolResult(pd.DataFrame(), [], "Selected dataset field comparison", "none",
                              f"Column '{column}' must exist in every selected dataset.",
                              ["Use analysis='overview' to inspect columns shared by all selected files."])
        numeric = all(pd.api.types.is_numeric_dtype(frame[column]) for frame in frames.values())
        if numeric:
            rows = []
            for name, frame in frames.items():
                series = pd.to_numeric(frame[column], errors="coerce")
                values = series.dropna()
                rows.append({"Dataset": name, "Records": int(values.size), "Missing": int(series.isna().sum()),
                             "Mean": values.mean(), "Median": values.median(),
                             "Minimum": values.min(), "Maximum": values.max()})
            value = pd.DataFrame(rows)
            summary = f"Compared numeric summaries for '{column}' across {len(frames)} datasets."
        else:
            rows = []
            for name, frame in frames.items():
                counts = (_ranking_counts(frame, column) if _is_company_column(column)
                          else frame[column].dropna().astype(str).value_counts())
                denominator = max(1, int(frame[column].notna().sum()))
                rows.extend({"Dataset": name, "Value": str(label), "Records": int(count),
                             "Share (%)": round(float(count) / denominator * 100, 2)}
                            for label, count in counts.items())
            value = pd.DataFrame(rows).sort_values(["Value", "Dataset"]).reset_index(drop=True)
            summary = f"Compared record counts and shares for values in '{column}' across {len(frames)} datasets."
    elif analysis in {"patent_ids", "ids", "overlap"}:
        id_cols = {name: _find_column_by_hints(frame, PATENT_ID_HINTS) for name, frame in frames.items()}
        if any(col is None for col in id_cols.values()):
            unavailable = [name for name, col in id_cols.items() if col is None]
            return ToolResult(pd.DataFrame(), [], "Selected dataset patent ID comparison", "none",
                              "A recognizable patent ID column is required in every dataset.",
                              [f"ID column not found in: {', '.join(unavailable)}"])
        id_sets = {name: set(frame[col].map(_normalize_patent_id)) - {""}
                   for name, (frame, col) in ((name, (frames[name], id_cols[name])) for name in names)}
        metrics = [{"Dataset": name, "Distinct patent IDs": len(values),
                    "IDs shared with another selected dataset": len(values & set().union(*(other for other_name, other in id_sets.items() if other_name != name)))}
                   for name, values in id_sets.items()]
        overlaps = []
        for i, left_name in enumerate(names):
            for right_name in names[i + 1:]:
                shared = id_sets[left_name] & id_sets[right_name]
                overlaps.append({"Dataset A": left_name, "Dataset B": right_name,
                                 "Shared patent IDs": len(shared)})
        value = {"dataset_metrics": pd.DataFrame(metrics), "pairwise_overlap": pd.DataFrame(overlaps)}
        summary = f"Compared normalized patent ID sets across {len(frames)} datasets. IDs are normalized by removing punctuation and spaces."
    elif analysis in {"trend", "trends", "yearly_trend"}:
        years_by_dataset = {}
        date_cols = {}
        for name, frame in frames.items():
            chosen_col = date_col if date_col in frame.columns else _find_date_col(frame)
            date_cols[name] = chosen_col
            years_by_dataset[name] = (_year_values(frame[chosen_col]).dropna().astype(int)
                                      if chosen_col else pd.Series(dtype=int))
        observed = set().union(*(set(years.tolist()) for years in years_by_dataset.values()))
        if not observed:
            return ToolResult(pd.DataFrame(), [], "Selected dataset yearly trends", "none",
                              "No usable date values were found in the selected datasets.",
                              [f"Date fields used: {date_cols}"])
        all_years = list(range(min(observed), max(observed) + 1))
        value = pd.DataFrame({"Year": all_years, **{
            name: [int(years.eq(year).sum()) for year in all_years]
            for name, years in years_by_dataset.items()
        }})
        summary = f"Compared zero-filled yearly record counts across {len(frames)} datasets. Date fields used: {date_cols}."
    else:
        return ToolResult(pd.DataFrame(), [], "Selected dataset comparison", "none",
                          "Choose analysis='overview', 'field', 'patent_ids', or 'trend'.")

    return ToolResult(value, [], f"Selected dataset comparison: {analysis}", "none", summary,
                      warnings=["Datasets were analyzed separately; counts describe records unless labeled patent IDs."],
                      analysis_size=sum(len(frame) for frame in frames.values()),
                      records_by_dataset={name: frame.index.tolist() for name, frame in frames.items()})


def tool_citation_analysis(df: pd.DataFrame, citation_count_col: Optional[str] = None,
                           references_col: Optional[str] = None, top_n: int = 10) -> ToolResult:
    """Summarize forward citation counts and/or listed backward references."""
    citation_count_col = citation_count_col or _find_column_by_hints(df, {"forwardcitation", "citationcount", "citedbycount", "timescited"})
    references_col = references_col or _find_column_by_hints(df, {"backwardcitation", "references", "citedpatents", "priorart"})
    rows = []
    if citation_count_col:
        vals = pd.to_numeric(df[citation_count_col], errors="coerce")
        rows.append({"Measure": "Forward citation count", "Column": citation_count_col,
                     "Records": int(vals.notna().sum()), "Total": float(vals.sum()),
                     "Mean": float(vals.mean()) if vals.notna().any() else None,
                     "Median": float(vals.median()) if vals.notna().any() else None})
    if references_col:
        counts = df[references_col].map(lambda x: len(_split_reference_values(x)))
        rows.append({"Measure": "Listed backward references per record", "Column": references_col,
                     "Records": int(counts.gt(0).sum()), "Total": int(counts.sum()),
                     "Mean": float(counts.mean()) if len(counts) else None,
                     "Median": float(counts.median()) if len(counts) else None})
    if not rows:
        return ToolResult(pd.DataFrame(), [], "Citation analysis", "none", "Citation data is not present in this file.", ["No recognizable citation-count or reference-list column was found."])
    table = pd.DataFrame(rows)
    top = pd.DataFrame()
    if citation_count_col:
        patent_col = _find_column_by_hints(df, PATENT_ID_HINTS)
        title_col = _find_column_by_hints(df, {"title", "inventiontitle"})
        keep = [c for c in (patent_col, title_col, citation_count_col) if c]
        top = df[keep].copy()
        if patent_col is None:
            top.insert(0, "Record", df.index)
        top["Citation count"] = pd.to_numeric(top[citation_count_col], errors="coerce")
        top = top.nlargest(max(1, top_n), "Citation count")
    return ToolResult({"summary": table, "top_cited_records": top}, df.index.tolist(), "Citation analysis", "none",
                      "Citation metrics are record-level counts based only on citation fields supplied in this file; backward references are counted from delimited entries.",
                      analysis_size=len(df))


def _apply_dataset_filters(df: pd.DataFrame,
                           filters: Optional[List[Dict[str, Any]]]) -> pd.DataFrame:
    result = df
    for item in filters or []:
        if not isinstance(item, dict) or "col" not in item or "operator" not in item:
            raise ValueError("Each filter needs 'col' and 'operator'; supported operators: eq, ne, contains, in, between, gt, gte, lt, lte, is_null, not_null.")
        col = item["col"]
        if col not in result.columns:
            raise ValueError(f"Filter column '{col}' is not in this dataset.")
        operator = str(item["operator"]).lower()
        value = item.get("value")
        series = result[col]
        if operator == "is_null":
            mask = series.isna()
        elif operator == "not_null":
            mask = series.notna()
        elif operator == "contains":
            mask = series.astype("string").str.contains(str(value), case=False, na=False, regex=False)
        elif operator == "in":
            mask = series.isin(value if isinstance(value, list) else [value])
        elif operator == "between":
            if not isinstance(value, list) or len(value) != 2:
                raise ValueError("A between filter requires a two-item value list.")
            if _hints(col, _DATE):
                parsed = _analysis_dates(series)
                start_text, end_text = str(value[0]).strip(), str(value[1]).strip()
                start_bound = pd.Timestamp(f"{start_text}-01-01") if re.fullmatch(r"\d{4}", start_text) else pd.to_datetime(value[0], errors="coerce")
                end_bound = pd.Timestamp(f"{end_text}-12-31 23:59:59.999999") if re.fullmatch(r"\d{4}", end_text) else pd.to_datetime(value[1], errors="coerce")
                bounds = [start_bound, end_bound]
                mask = parsed.between(bounds[0], bounds[1], inclusive="both")
            else:
                numeric = pd.to_numeric(series, errors="coerce")
                if numeric.notna().sum() == series.notna().sum():
                    mask = numeric.between(float(value[0]), float(value[1]), inclusive="both")
                else:
                    mask = series.astype("string").between(str(value[0]), str(value[1]), inclusive="both")
        elif operator in {"eq", "ne", "gt", "gte", "lt", "lte"}:
            numeric = pd.to_numeric(series, errors="coerce")
            numeric_value = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
            if pd.notna(numeric_value) and numeric.notna().sum() == series.notna().sum():
                left, right = numeric, numeric_value
            elif _hints(col, _DATE):
                left, right = _analysis_dates(series), pd.to_datetime(value, errors="coerce")
            else:
                left, right = series.astype("string"), str(value)
            mask = {"eq": left.eq, "ne": left.ne, "gt": left.gt, "gte": left.ge,
                    "lt": left.lt, "lte": left.le}[operator](right)
        else:
            raise ValueError(f"Unsupported filter operator '{operator}'.")
        result = result.loc[mask.fillna(False)]
    return result


def tool_date_interval_analysis(df: pd.DataFrame, start_date_col: str,
                                end_date_col: str, group_col: Optional[str] = None,
                                top_n: int = 20) -> ToolResult:
    """Calculate exact date intervals (days) between selected date fields."""
    if start_date_col not in df or end_date_col not in df:
        raise ValueError("Choose valid start and end date columns from this dataset.")
    start, end = _analysis_dates(df[start_date_col]), _analysis_dates(df[end_date_col])
    days = (end - start).dt.total_seconds() / 86400
    valid = start.notna() & end.notna()
    records = pd.DataFrame({"Start date": start, "End date": end,
                            "Interval (days)": days}, index=df.index).loc[valid]
    id_col = _find_column_by_hints(df, PATENT_ID_HINTS)
    title_col = _find_column_by_hints(df, {"title", "inventiontitle"})
    for col in (id_col, title_col, group_col):
        if col and col in df and col not in records.columns:
            records[col] = df.loc[records.index, col]
    year_only = (df[start_date_col].astype("string").str.fullmatch(r"\d{4}", na=False)
                 | df[end_date_col].astype("string").str.fullmatch(r"\d{4}", na=False))
    approximated = int((valid & year_only).sum())
    reversed_n = int((valid & days.lt(0)).sum())
    summary = (f"Calculated {len(records)} record-level intervals from '{start_date_col}' to '{end_date_col}'. "
               f"Median interval: {records['Interval (days)'].median():.1f} days." if len(records)
               else f"No records had valid dates in both '{start_date_col}' and '{end_date_col}'.")
    warnings = []
    if approximated:
        warnings.append(f"{approximated} interval(s) use year-only values converted to January 1; those are year-level approximations, not exact dates.")
    if reversed_n:
        warnings.append(f"{reversed_n} interval(s) have an end date earlier than the start date.")
    if group_col and group_col in records:
        grouped = records.groupby(group_col, dropna=False)["Interval (days)"].agg(Records="size", Median_days="median", Mean_days="mean").sort_values("Records", ascending=False).head(max(1, top_n)).reset_index()
        value: Any = {"record_intervals": records.head(1000), "group_summary": grouped}
    else:
        value = records.head(1000)
    return ToolResult(value, records.index.tolist(), "Date interval analysis", "none", summary, warnings,
                      analysis_size=len(records))


def tool_legal_status_audit(df: pd.DataFrame, status_col: Optional[str] = None,
                            grant_date_col: Optional[str] = None,
                            expiration_date_col: Optional[str] = None,
                            jurisdiction_col: Optional[str] = None) -> ToolResult:
    """Audit file-reported legal status and term dates; does not query official registers."""
    status_col = status_col or _find_column_by_hints(df, {"legalstatus", "patentstatus", "status"})
    grant_date_col = grant_date_col or _find_column_by_hints(df, {"grantdate", "dateofgrant", "issuedate"})
    expiration_date_col = expiration_date_col or _find_column_by_hints(df, {"expirationdate", "expirydate", "expiration", "expiry"})
    fields = [col for col in (status_col, grant_date_col, expiration_date_col, jurisdiction_col) if col and col in df]
    if not fields:
        return ToolResult(pd.DataFrame(), [], "Legal status evidence audit", "none",
                          "The file contains no recognizable legal-status or grant/expiration date fields.",
                          ["An official legal status determination requires current jurisdiction-specific register and event data, which this tool does not retrieve."])
    audit = df[fields].copy()
    today = pd.Timestamp.now().normalize()
    if status_col and status_col in audit:
        audit["File-reported status"] = audit[status_col].fillna("Unknown").astype(str)
        audit["Status category (heuristic)"] = audit["File-reported status"].map(_legal_status_bucket)
    if grant_date_col and grant_date_col in audit:
        audit["Grant date parsed"] = _analysis_dates(audit[grant_date_col])
    if expiration_date_col and expiration_date_col in audit:
        expiry = _analysis_dates(audit[expiration_date_col])
        audit["Expiration date parsed"] = expiry
        audit["Days to/from stated expiration"] = (expiry - today).dt.days
        audit["File-derived expiry indicator"] = np.select(
            [expiry.notna() & expiry.lt(today), expiry.notna() & expiry.ge(today)],
            ["Stated expiry has passed", "Stated expiry is in the future"], default="No usable expiry date")
    summary_parts = [f"Audited {len(df)} record(s) using available file fields: {', '.join(fields)}."]
    if status_col and status_col in audit:
        summary_parts.append(f"{int(audit['File-reported status'].ne('Unknown').sum())} have a reported status.")
    if expiration_date_col and expiration_date_col in audit:
        summary_parts.append(f"{int(audit['Expiration date parsed'].notna().sum())} have a parseable stated expiration date.")
    warnings = ["This is a file-based evidence audit, not a full legal determination; status can change and requires verification in the relevant official register."]
    return ToolResult(audit, df.index.tolist(), "Legal status evidence audit", "none", " ".join(summary_parts), warnings,
                      analysis_size=len(df))


def tool_citation_network(df: pd.DataFrame, patent_id_col: Optional[str] = None,
                          references_col: Optional[str] = None) -> ToolResult:
    """Build citing-to-cited patent edges from reference lists in the uploaded file."""
    patent_id_col = patent_id_col or _find_column_by_hints(df, PATENT_ID_HINTS)
    references_col = references_col or _find_column_by_hints(df, {"backwardcitation", "references", "citedpatents", "priorart", "citationlist", "citeddocuments"})
    if not patent_id_col or not references_col:
        return ToolResult(pd.DataFrame(columns=["Citing patent", "Cited patent"]), [], "Citation network", "none",
                          "A citation network cannot be built without patent IDs and per-record cited-patent references.",
                          ["Aggregate citation counts alone do not identify citation links."])
    id_display = {}
    for value in df[patent_id_col].dropna():
        token = _normalize_patent_id(value)
        if token:
            id_display.setdefault(token, str(value).strip())
    edges = []
    used_rows = set()
    for idx, patent_id, refs in zip(df.index, df[patent_id_col], df[references_col]):
        citing_token = _normalize_patent_id(patent_id)
        if not citing_token:
            continue
        for cited in _split_reference_values(refs):
            cited_token = _normalize_patent_id(cited)
            if cited_token and cited_token != citing_token:
                edges.append({"Citing patent": id_display.get(citing_token, str(patent_id).strip()),
                              "Cited patent": id_display.get(cited_token, cited.strip())})
                used_rows.add(idx)
    edge_table = pd.DataFrame(edges, columns=["Citing patent", "Cited patent"]).drop_duplicates()
    if edge_table.empty:
        return ToolResult({"edges": edge_table, "top_cited_patents": pd.DataFrame(columns=["Patent", "Incoming citations"])}, [],
                          "Citation network", "none", "No usable patent-to-patent reference links were found.",
                          ["Check that reference cells contain patent identifiers and use semicolons, commas, or pipes as separators."])
    incoming = edge_table["Cited patent"].value_counts().rename_axis("Patent").rename("Incoming citations").reset_index()
    outgoing = edge_table["Citing patent"].value_counts().rename_axis("Patent").rename("Outgoing citations").reset_index()
    nodes = incoming.merge(outgoing, on="Patent", how="outer").fillna(0)
    nodes[["Incoming citations", "Outgoing citations"]] = nodes[["Incoming citations", "Outgoing citations"]].astype(int)
    summary = f"Built a file-derived citation network with {len(edge_table)} unique links, {len(nodes)} distinct nodes, and {len(used_rows)} source records."
    return ToolResult({"edges": edge_table, "nodes": nodes, "top_cited_patents": incoming.head(20)},
                      sorted(used_rows, key=str), "Citation network", "none", summary,
                      ["Only links explicitly listed in this file are included; citations outside the uploaded data remain external nodes."],
                      analysis_size=len(used_rows))


def tool_multidimensional_aggregate(df: pd.DataFrame, group_by: List[str],
                                   filters: Optional[List[Dict[str, Any]]] = None,
                                   deduplicate_by: Optional[List[str]] = None,
                                   patent_id_col: Optional[str] = None,
                                   top_n: int = 500) -> ToolResult:
    """Apply multi-column filters then group and count records and unique patent IDs."""
    if not group_by:
        raise ValueError("Provide at least one group_by column.")
    missing = [col for col in group_by + (deduplicate_by or []) if col not in df.columns]
    if missing:
        raise ValueError(f"Unknown grouping or de-duplication column(s): {missing}.")
    filtered = _apply_dataset_filters(df, filters)
    deduped = filtered.drop_duplicates(subset=deduplicate_by) if deduplicate_by else filtered
    if not deduplicate_by:
        deduped = deduped.copy()
    patent_id_col = patent_id_col or _find_column_by_hints(deduped, PATENT_ID_HINTS)
    agg = {"Record count": (group_by[0], "size")}
    if patent_id_col and patent_id_col in deduped:
        agg["Distinct patent IDs"] = (patent_id_col, lambda values: values.map(_normalize_patent_id).replace("", pd.NA).nunique())
    table = (deduped.groupby(group_by, dropna=False).agg(**agg).sort_values("Record count", ascending=False)
             .head(max(1, int(top_n))).reset_index())
    filter_text = f" Applied {len(filters or [])} filter(s)." if filters else " No additional filters applied."
    dedup_text = f" De-duplicated by {', '.join(deduplicate_by)} before grouping." if deduplicate_by else " Duplicate rows are retained."
    summary = (f"Grouped {len(deduped)} record row(s) into {len(table)} displayed group(s) by {', '.join(group_by)}. "
               f"Distinct patent IDs are separately counted where an ID column is available.{filter_text}{dedup_text}")
    return ToolResult(table, deduped.index.tolist(), "Multi-filter multidimensional aggregation", "none", summary,
                      analysis_size=len(deduped))


def tool_missing_value_flags(df: pd.DataFrame, columns: List[str]) -> ToolResult:
    """Flag rows missing values in selected columns and summarize each field."""
    if not columns:
        raise ValueError("Select one or more columns to audit.")
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"Unknown column(s): {missing}. Available columns: {list(df.columns)}")
    missing_mask = df[columns].isna() | df[columns].astype("string").apply(lambda col: col.str.strip().eq(""))
    flags = missing_mask.add_suffix(" — missing")
    summary = pd.DataFrame({"Column": columns,
                            "Missing records": [int(missing_mask[col].sum()) for col in columns],
                            "Missing percent": [round(float(missing_mask[col].mean() * 100), 2) if len(df) else 0 for col in columns]})
    affected = flags.any(axis=1)
    flagged = flags.loc[affected].copy()
    flagged.insert(0, "Record", df.index[affected])
    for col in columns:
        flagged[col + " — missing"] = flagged[col + " — missing"].astype(bool)
    return ToolResult({"column_summary": summary, "flagged_records": flagged}, df.index[affected].tolist(),
                      "Selected-column missing-value flags", "none",
                      f"Checked {len(columns)} selected column(s); {int(affected.sum())} record(s) have at least one selected field missing.",
                      analysis_size=len(df))


def tool_portfolio_overlap(df: pd.DataFrame, company_a: str, company_b: str,
                           assignee_col: Optional[str] = None,
                           classification_col: Optional[str] = None,
                           level: str = "subclass") -> ToolResult:
    """Compare two owners' patent classification portfolios and overlap."""
    assignee_col = assignee_col or _find_owner_column(df)
    classification_col = classification_col or _find_column_by_hints(df, {"cpc", "ipc", "classification", "classcode"})
    if not assignee_col or not classification_col:
        return ToolResult(pd.DataFrame(), [], "Portfolio overlap", "none", "Cannot compare portfolios: owner and classification columns are required.", ["This tool measures shared classification codes, not legal patent overlap."])
    def norm(s: str) -> str:
        return re.sub(r"[^a-z0-9]", "", _owner_correction(s).casefold())
    targets = {"A": norm(company_a), "B": norm(company_b)}
    sets = {"A": set(), "B": set()}
    def code_level(code: str) -> str:
        normalized = re.sub(r"\s+", "", code).upper()
        if level.lower() == "class": return normalized[:3]
        if level.lower() == "subclass": return normalized[:4]
        return normalized
    for owner, codes in zip(df[assignee_col], df[classification_col]):
        owner_keys = {norm(x) for x in _split_analysis_values(owner)}
        for side, target in targets.items():
            if target and target in owner_keys:
                sets[side].update(code_level(x) for x in _split_analysis_values(codes))
    shared = sets["A"] & sets["B"]
    union = sets["A"] | sets["B"]
    table = pd.DataFrame([{"Metric": f"{level.title()} code count", company_a: len(sets["A"]), company_b: len(sets["B"])},
                          {"Metric": "Shared codes", company_a: len(shared), company_b: len(shared)},
                          {"Metric": "Unique codes", company_a: len(sets["A"] - sets["B"]), company_b: len(sets["B"] - sets["A"])},
                          {"Metric": "Jaccard similarity", company_a: len(shared) / len(union) if union else 0.0, company_b: len(shared) / len(union) if union else 0.0},
                          {"Metric": "Shared codes list", company_a: ", ".join(sorted(shared)), company_b: ", ".join(sorted(shared))},
                          {"Metric": "Exclusive codes", company_a: ", ".join(sorted(sets["A"] - sets["B"])), company_b: ", ".join(sorted(sets["B"] - sets["A"]))}])
    warnings = []
    if not sets["A"] or not sets["B"]:
        warnings.append("One or both company names did not match any owner with classification codes in this dataset.")
    return ToolResult(table, df.index.tolist(),
                      "Portfolio overlap and white space", "none",
                      f"Overlap and white space are compared at {level} level by exact owner-name match; this is not a legal infringement or patent-family overlap analysis.", warnings,
                      analysis_size=len(df))

# SMART QUESTION BUILDER

_GEO = {'country', 'region', 'city', 'state', 'nation', 'location', 'geography'}
_COLLAB = {'collaborationflag', 'collaboration', 'collab', 'joint'}
_DATE = {'date', 'year', 'filed', 'published', 'priority', 'publicationdate',
         'filingdate', 'grantdate', 'prioritydate'}
_ASSIGNEE = {'assignee', 'applicant', 'owner', 'inventor', 'assigneetype'}
_TECH = {'technology', 'recyclingtechnology', 'ipc', 'cpc', 'techfield',
         'digital', 'domain'}


def _hints(col: str, hints: set) -> bool:
    c = col.lower().replace('_', '').replace(' ', '')
    return any(h in c for h in hints)


def _find_date_col(df: pd.DataFrame) -> Optional[str]:
    """Return the first datetime column, or first date-hinted column."""
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            return c
    for c in df.columns:
        if _hints(c, _DATE):
            return c
    return None


def _year_values(series: pd.Series) -> pd.Series:
    """Extract calendar years without interpreting year numbers as nanoseconds."""
    numeric = pd.to_numeric(series, errors="coerce")
    non_null = numeric.dropna()
    if pd.api.types.is_datetime64_any_dtype(series):
        return series.dt.year
    source_non_null = int(series.notna().sum())
    if source_non_null and len(non_null) == source_non_null and non_null.between(1800, 2100).all():
        return numeric.astype("Int64")
    text = series.astype("string").str.strip()
    year_only = text.str.fullmatch(r"\d{4}", na=False)
    result = pd.to_datetime(series.where(~year_only), errors="coerce").dt.year.astype("Int64")
    result.loc[year_only] = pd.to_numeric(text.loc[year_only], errors="coerce").astype("Int64")
    return result


def build_question_menu(df: pd.DataFrame, col: str) -> List[str]:
    """Build a list of relevant analyses for the selected column."""
    role = classify_column(df, col)
    questions = []

    if role == "category":
        questions.append("What is the distribution of values?")
        questions.append("Who are the top N players?")
        questions.append("What are the rarest/niche values?")
        questions.append("How concentrated is this field?")
        questions.append("How many unique values exist?")
        questions.append("How does this relate to another column?")
        questions.append("Compare this column with another column")

        if _hints(col, _GEO):
            questions.insert(0, "What is the geographic breakdown?")

        if _hints(col, _COLLAB):
            questions.insert(0, "What share of patents are collaborations?")

        # If a date column exists, offer trends
        if _find_date_col(df):
            questions.append("How does this change over time?")

        if _hints(col, _ASSIGNEE) and _find_date_col(df):
            questions.append("How many patents did {Assignee} file in {year}?")

    if role == "date":
        questions.append("What is the filing trend over time?")
        questions.append("What is the year-over-year growth rate?")
        questions.append("How does the trend break down by category?")

    if role == "numeric":
        questions.append("What are the summary statistics?")
        questions.append("What does the value distribution look like?")
        questions.append("What is the distribution of values?")
        questions.append("Who are the top N players?")
        questions.append("Compare this column with another column")

    if role == "text":
        questions.append("Search for a keyword in text fields")
        questions.append("Summarize text from a row?")

    questions.append("How many total records are there?")
    questions.append("Which columns have missing data?")
    questions.append("How many distinct patents, families, and inventions are there?")
    questions.append("Run a data quality report")
    questions.append("Find duplicate patents")
    owner_col = _find_owner_column(df)
    date_col = _find_date_col(df)
    filing_col = _find_column_by_hints(df, {"filingdate", "applicationdate", "dateoffiling"})
    grant_col = _find_column_by_hints(df, {"grantdate", "dateofgrant", "issuedate"})
    if owner_col and date_col:
        questions.append("Find new entrants (first observed in this file)")
    if filing_col and grant_col:
        questions.append("What is the filing-to-grant time?")
    if _find_column_by_hints(df, {"legalstatus", "patentstatus", "status"}):
        questions.append("Summarize legal status")
    if _find_column_by_hints(df, {"cpc", "ipc", "classification", "classcode"}):
        questions.append("Analyze classification codes")
    if _find_column_by_hints(df, {"inventor", "inventedby"}):
        questions.append("Analyze inventors")
    if _find_column_by_hints(df, {"forwardcitation", "citationcount", "citedbycount", "timescited", "backwardcitation", "references", "citedpatents", "priorart"}):
        questions.append("Analyze citations")
    if owner_col and _find_column_by_hints(df, {"cpc", "ipc", "classification", "classcode"}):
        questions.append("Compare company portfolio overlap")
    date_columns = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c]) or _hints(str(c), _DATE)]
    if len(date_columns) >= 2:
        questions.append("Calculate the exact interval between two date columns")
    if (_find_column_by_hints(df, {"legalstatus", "patentstatus", "status", "expirationdate", "expirydate", "grantdate"})):
        questions.append("Audit legal-status evidence and term dates")
    reference_col = _find_column_by_hints(df, {"backwardcitation", "references", "citedpatents", "priorart", "citationlist", "citeddocuments"})
    if _find_column_by_hints(df, PATENT_ID_HINTS) and reference_col:
        questions.append("Build a citation network from patent references")
    if len(df.columns) >= 2:
        questions.append("Filter, de-duplicate, and aggregate across fields")
        questions.append("Flag missing values in selected columns")

    seen = set()
    return [q for q in questions if not (q in seen or seen.add(q))]



CHART_TYPE_OPTIONS = [
    "Auto (default)",
    "Bar Chart",
    "Pie Chart",
    "Line Chart",
    "Horizontal Bar Chart",
    "Donut Chart",
    "Area Chart",
]


def _resolve_chart_type(res: ToolResult, user_choice: str) -> str:
    """Return the effective chart type after applying any user override."""
    if user_choice == "Auto (default)":
        return res.chart_type
    mapping = {
        "Bar Chart": "bar",
        "Pie Chart": "pie",
        "Line Chart": "line",
        "Horizontal Bar Chart": "hbar",
        "Donut Chart": "donut",
        "Area Chart": "area",
    }
    return mapping.get(user_choice, res.chart_type)


def _series_to_df(series: pd.Series) -> pd.DataFrame:
    """Convert a value-counts style Series into a two-column DataFrame."""
    data = series.reset_index()
    data.columns = ['Value', 'Count']
    return data


def render_chart(res: ToolResult, user_chart_choice: str = "Auto (default)", key: Optional[str] = None):
    """Render the chart for a ToolResult, respecting user chart-type override."""
    ct = _resolve_chart_type(res, user_chart_choice)
    chart_kwargs: Dict[str, Any] = {"use_container_width": True}
    if key is not None:
        chart_kwargs["key"] = key

    if ct in ("bar", "hbar") and isinstance(res.value, pd.Series) and not res.value.empty:
        data = _series_to_df(res.value)
        if ct == "hbar":
            fig = px.bar(data, x='Count', y='Value', orientation='h',
                         color='Count', color_continuous_scale='Viridis')
            fig.update_layout(yaxis={'categoryorder': 'total ascending'},
                              height=max(400, len(data) * 28))
        else:
            fig = px.bar(data, x='Value', y='Count',
                         color='Count', color_continuous_scale='Viridis')
            fig.update_layout(height=max(400, len(data) * 28))
        st.plotly_chart(fig, **chart_kwargs)

    elif ct in ("bar", "hbar") and isinstance(res.value, pd.DataFrame) and not res.value.empty:
        numeric_cols = list(res.value.select_dtypes(include="number").columns)
        if numeric_cols:
            x_col = next((c for c in res.value.columns if c not in numeric_cols), res.value.columns[0])
            fig = px.bar(res.value, x=x_col, y=numeric_cols[0], orientation="h" if ct == "hbar" else "v")
            st.plotly_chart(fig, **chart_kwargs)
        return

    if ct == "pie" and isinstance(res.value, pd.Series) and not res.value.empty:
        top = res.value.head(10)
        fig = px.pie(values=top.values, names=top.index.astype(str))
        st.plotly_chart(fig, **chart_kwargs)
        return

    if ct == "donut" and isinstance(res.value, pd.Series) and not res.value.empty:
        top = res.value.head(10)
        fig = px.pie(values=top.values, names=top.index.astype(str), hole=0.4)
        st.plotly_chart(fig, **chart_kwargs)
        return

    if ct == "line" and isinstance(res.value, pd.Series) and not res.value.empty:
        data = _series_to_df(res.value)
        fig = px.line(data, x='Value', y='Count', markers=True)
        st.plotly_chart(fig, **chart_kwargs)
        return

    if ct == "area" and isinstance(res.value, pd.Series) and not res.value.empty:
        data = _series_to_df(res.value)
        fig = px.area(data, x='Value', y='Count')
        st.plotly_chart(fig, **chart_kwargs)
        return

    if ct == "bar" and isinstance(res.value, pd.Series) and not res.value.empty:
        data = _series_to_df(res.value)
        fig = px.bar(data, x='Count', y='Value', orientation='h',
                     color='Count', color_continuous_scale='Viridis')
        fig.update_layout(yaxis={'categoryorder': 'total ascending'},
                          height=max(400, len(data) * 28))
        st.plotly_chart(fig, **chart_kwargs)

    elif ct == "grouped_bar" and isinstance(res.value, pd.DataFrame) and not res.value.empty:
        fig = px.bar(res.value, x='Value', y='Count', color='Column',
                     barmode='group',
                     labels={'Value': 'Value', 'Count': 'Count'},
                     color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(height=500)
        st.plotly_chart(fig, **chart_kwargs)

    elif ct == "heatmap" and isinstance(res.value, pd.DataFrame) and not res.value.empty:
        fig = px.imshow(res.value, text_auto=True, aspect="auto",
                        color_continuous_scale='Viridis')
        st.plotly_chart(fig, **chart_kwargs)

    elif ct == "pie" and isinstance(res.value, pd.Series) and not res.value.empty:
        top = res.value.head(10)
        fig = px.pie(values=top.values, names=top.index.astype(str))
        st.plotly_chart(fig, **chart_kwargs)

    elif ct == "metric":
        st.metric("Result", res.value)

    elif ct == "trend" and isinstance(res.value, pd.DataFrame) and not res.value.empty:
        fig = px.line(res.value, x='_year', y='count', markers=True,
                      labels={'_year': 'Year', 'count': 'Patents'})
        fig.update_layout(xaxis=dict(dtick=1))
        st.plotly_chart(fig, **chart_kwargs)

    elif ct == "trend_facet" and isinstance(res.value, pd.DataFrame) and not res.value.empty:
        facet_col = [c for c in res.value.columns if c not in ('_year', 'count')][0]
        fig = px.line(res.value, x='_year', y='count', color=facet_col,
                      markers=True, labels={'_year': 'Year', 'count': 'Patents'})
        fig.update_layout(xaxis=dict(dtick=1))
        st.plotly_chart(fig, **chart_kwargs)

    elif ct == "growth" and isinstance(res.value, pd.DataFrame) and not res.value.empty:
        fig = go.Figure()
        fig.add_trace(go.Bar(x=res.value['_year'], y=res.value['count'],
                             name='Patents'))
        gd = res.value.dropna(subset=['growth_pct'])
        if not gd.empty:
            fig.add_trace(go.Scatter(x=gd['_year'], y=gd['growth_pct'],
                                    name='Growth %', yaxis='y2',
                                    mode='lines+markers',
                                    line=dict(color='red', width=2)))
        fig.update_layout(
            yaxis=dict(title='Patent Count'),
            yaxis2=dict(title='Growth %', overlaying='y', side='right'),
            xaxis=dict(title='Year', dtick=1),
        )
        st.plotly_chart(fig, **chart_kwargs)

    elif ct == "stats" and isinstance(res.value, pd.Series):
        st.dataframe(res.value.to_frame("Value"), use_container_width=True)

    elif ct == "histogram" and isinstance(res.value, pd.Series) and not res.value.empty:
        fig = px.histogram(res.value, nbins=30,
                           labels={'value': res.description})
        st.plotly_chart(fig, **chart_kwargs)


def render_tool_results(tool_results: List[ToolResult], key_prefix: str = "chat",
                       show_charts: bool = True, show_tables: bool = True):
    """Render visual outputs (charts and Mermaid claim flowcharts) from tool calls."""
    chart_rendered = False
    for idx, res in enumerate(tool_results):
        analyzed = res.analysis_size if res.analysis_size is not None else len(res.row_ids)
        tool_label = f"{res.tool_name}: " if res.tool_name else ""
        st.caption(f"Tool: {tool_label}{res.description} · records used: {analyzed}")
        if isinstance(res.value, dict) and "flowcharts" in res.value:
            flowcharts = res.value.get("flowcharts", [])
            valid_charts = [fc for fc in flowcharts if fc.get("mermaid_code")]
            if show_charts and valid_charts and not chart_rendered:
                st.markdown("#### Claim Flowcharts")
                chart = valid_charts[0]
                _render_mermaid(chart["mermaid_code"])
                with st.expander("View Mermaid source"):
                    st.code(chart["mermaid_code"], language="mermaid")
                chart_rendered = True
        elif isinstance(res.value, dict):
            if show_tables:
                for label, value in res.value.items():
                    st.caption(str(label).replace("_", " ").title())
                    if isinstance(value, pd.DataFrame):
                        st.dataframe(value, use_container_width=True, hide_index=True)
                    elif isinstance(value, pd.Series):
                        st.dataframe(value.to_frame(), use_container_width=True)
                    else:
                        st.write(value)
            if show_charts and res.chart_type not in ("none", "metric") and not chart_rendered:
                st.caption(res.description)
                render_chart(res, key=f"{key_prefix}_{idx}")
                chart_rendered = True
        elif isinstance(res.value, pd.DataFrame):
            if show_tables:
                st.caption(res.description)
                st.dataframe(res.value, use_container_width=True, hide_index=True)
            if show_charts and res.chart_type not in ("none", "metric") and not chart_rendered:
                st.caption(res.description)
                render_chart(res, key=f"{key_prefix}_{idx}")
                chart_rendered = True
        elif show_charts and res.chart_type not in ("none", "metric") and not chart_rendered:
            st.caption(res.description)
            render_chart(res, key=f"{key_prefix}_{idx}")
            chart_rendered = True


# ══════════════════════════════════════════════════════════════════════════════
# COMPARISON TOOLS  (ADDED - nothing above this line was modified)
#
# These tools compare TWO OR THREE specific patents, or TWO OR THREE groups of
# patents (e.g. Europe vs China) optionally narrowed to a focus polymer
# (e.g. PET), instead of describing the whole dataset.
#
# Originality guarantee: every tool here is READ-ONLY and deterministic. They
# never write to `df`, never call an LLM and never rewrite patent text. Titles,
# claims and abstracts are only ever shown verbatim (whitespace-collapsed and,
# where marked with "…", cut short for display). All numbers are plain counts
# computed from the data.
# ══════════════════════════════════════════════════════════════════════════════
from collections import Counter

_CMP_STOP = frozenset("""
a about above after again all also an and any are as at be because been before being between both but by can
could did do does doing down during each either few for from further had has have having he her here hers him
his how however i if in into is it its itself just may me might more most must my no nor not now of off on once
only or other our out over own per same she should so some such than that the their theirs them then there
these they this those through thus to too under until up upon us very was we were what when where whether which
while who whom why will with within without would you your
claim claims according wherein whereby comprising comprises comprise comprised including includes include
included method methods process processes system systems device devices apparatus invention present disclosure
disclosed embodiment embodiments example examples use used using uses said one two three first second third
least thereof therein thereby herein provided provides provide obtained obtain obtaining based step steps part
parts amount amounts range ranges preferably particularly specifically optionally typically generally
wherein respectively substantially relates relating related provide providing capable configured selected group
groups consisting consist consists contain contains containing comprise number numbers value values
nan none null fig figure figures
""".split())

_CMP_GEO_EXTRA = {'office', 'jurisdiction', 'authority', 'pubcountry', 'countrycode', 'ipoffice',
                  'publicationcountry', 'territory'}
_CMP_DOC_KEYS = set(PATENT_ID_HINTS) | {'pubno', 'docnumber', 'applicationnumber', 'appno'}

_CMP_REGIONS = {
    "europe": {
        "ep", "de", "fr", "gb", "uk", "it", "es", "nl", "be", "at", "ch", "se", "dk", "fi", "no", "pl", "cz",
        "pt", "ie", "gr", "hu", "ro", "bg", "lu", "sk", "si", "hr", "lt", "lv", "ee", "cy", "mt", "is", "li",
        "mc", "rs",
        "europe", "european", "european union", "european patent office", "epo", "eu", "germany", "france",
        "united kingdom", "great britain", "england", "italy", "spain", "netherlands", "the netherlands",
        "belgium", "austria", "switzerland", "sweden", "denmark", "finland", "norway", "poland",
        "czech republic", "czechia", "portugal", "ireland", "greece", "hungary", "romania", "bulgaria",
        "luxembourg", "slovakia", "slovenia", "croatia", "lithuania", "latvia", "estonia", "cyprus", "malta",
        "iceland", "liechtenstein", "monaco", "serbia",
    },
    "china": {"cn", "china", "prc", "mainland china", "chinese", "people's republic of china",
              "peoples republic of china"},
    "usa": {"us", "usa", "united states", "united states of america", "america"},
    "japan": {"jp", "japan"},
    "korea": {"kr", "korea", "south korea", "republic of korea"},
    "india": {"in", "india"},
}
_CMP_REGION_ALIASES = {
    "europe": "europe", "european": "europe", "eu": "europe", "epo": "europe", "ep": "europe",
    "europeanunion": "europe", "europeanpatentoffice": "europe",
    "china": "china", "cn": "china", "prc": "china", "chinese": "china", "peoplesrepublicofchina": "china",
    "usa": "usa", "us": "usa", "unitedstates": "usa", "unitedstatesofamerica": "usa", "america": "usa",
    "japan": "japan", "jp": "japan",
    "korea": "korea", "southkorea": "korea", "kr": "korea", "republicofkorea": "korea",
    "india": "india", "in": "india",
}

# Focus polymers: key -> ([(regex, case_sensitive), ...], words to hide from "distinctive term" lists).
# Acronyms are matched case-sensitively with word boundaries so "PET" does NOT hit
# "petroleum", "carpet" or "competition".
_CMP_FOCUS = {
    "pet": ([(r"\br?PET\b", True),
             (r"poly[\s\-]*\(?\s*ethylene[\s\-]*terephthalate\s*\)?", False)],
            {"pet", "rpet", "polyethylene", "terephthalate", "ethylene", "poly"}),
    "hdpe": ([(r"\bHDPE\b", True), (r"high[\s\-]*density\s+poly[\s\-]*ethylene", False)],
             {"hdpe", "high", "density", "polyethylene"}),
    "ldpe": ([(r"\bLL?DPE\b", True), (r"low[\s\-]*density\s+poly[\s\-]*ethylene", False)],
             {"ldpe", "lldpe", "low", "density", "polyethylene"}),
    "pe": ([(r"\b(?:HD|LD|LLD|MD)?PE\b", True),
            (r"poly[\s\-]*ethylene(?![\s\-]*terephthalate)", False)],
           {"pe", "hdpe", "ldpe", "polyethylene"}),
    "pp": ([(r"\bPP\b", True), (r"poly[\s\-]*propylene", False)], {"pp", "polypropylene", "propylene"}),
    "ps": ([(r"\bEPS\b|\bPS\b", True), (r"poly[\s\-]*styrene", False)], {"ps", "eps", "polystyrene", "styrene"}),
    "pvc": ([(r"\bPVC\b", True), (r"poly[\s\-]*\(?\s*vinyl\s+chloride\s*\)?", False)],
            {"pvc", "polyvinyl", "vinyl", "chloride"}),
    "pla": ([(r"\bPLA\b", True), (r"poly[\s\-]*\(?\s*lactic\s+acid\s*\)?|polylactide", False)],
            {"pla", "polylactic", "lactic", "polylactide"}),
    "polyamide": ([(r"polyamide|\bnylon", False)], {"polyamide", "nylon"}),
}
_CMP_FOCUS_ALIASES = {
    "polyethyleneterephthalate": "pet", "rpet": "pet", "pete": "pet",
    "polyethylene": "pe", "highdensitypolyethylene": "hdpe", "lowdensitypolyethylene": "ldpe",
    "polypropylene": "pp", "polystyrene": "ps", "polyvinylchloride": "pvc",
    "polylacticacid": "pla", "polylactide": "pla", "nylon": "polyamide", "pa": "polyamide",
}


def _cmp_error(title: str, msg: str) -> ToolResult:
    return ToolResult(pd.DataFrame(), [], title, "none", msg)


# ── text helpers ──────────────────────────────────────────────────────────────

def _cmp_norm_token(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "is", "us", "ous")):
        return tok[:-1]
    return tok


def _cmp_terms(text: Any) -> List[str]:
    """Lower-cased content words (stop-words removed). Used for overlap statistics only."""
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return []
    out = []
    for tok in re.findall(r"[a-z][a-z0-9]{2,}", str(text).lower()):
        if tok in _CMP_STOP:
            continue
        tok = _cmp_norm_token(tok)
        if tok in _CMP_STOP or len(tok) < 3:
            continue
        out.append(tok)
    return out


def _cmp_cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    wa = {t: math.log1p(c) for t, c in a.items()}
    wb = {t: math.log1p(c) for t, c in b.items()}
    dot = sum(wa[t] * wb[t] for t in wa.keys() & wb.keys())
    na = math.sqrt(sum(v * v for v in wa.values()))
    nb = math.sqrt(sum(v * v for v in wb.values()))
    return dot / (na * nb) if na and nb else 0.0


def _cmp_val(row: pd.Series, col: Optional[str]) -> str:
    """Cell value as a whitespace-collapsed string ('' if missing). Text itself is unchanged."""
    if not col or col not in row.index:
        return ""
    v = row[col]
    if isinstance(v, (pd.Series, pd.DataFrame)):
        return ""
    if pd.isna(v):
        return ""
    return " ".join(str(v).split())


def _cmp_cut(text: str, n: int) -> str:
    return text if len(text) <= n else text[:n].rstrip() + "…"


def _cmp_years(series: pd.Series) -> pd.Series:
    """Year of each date. Handles datetime columns, plain year numbers and date strings."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series.dt.year
    if pd.api.types.is_numeric_dtype(series):
        s = pd.to_numeric(series, errors="coerce")
        if len(s.dropna()) and s.dropna().between(1800, 2100).all():
            return s
    return pd.to_datetime(series, errors="coerce").dt.year


# ── column detection ──────────────────────────────────────────────────────────

def _cmp_cols(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    def norm(c: Any) -> str:
        return re.sub(r"[\s_\-]+", "", str(c).lower())

    def pick(keys: tuple, exact: set) -> Optional[str]:
        cands = [c for c in df.columns if any(k in str(c).lower() for k in keys)]
        for c in cands:
            if norm(c) in exact:
                return c
        for c in cands:
            if "type" not in str(c).lower():
                return c
        return cands[0] if cands else None

    def longest_text(key: str) -> Optional[str]:
        cands = [c for c in df.columns if key in str(c).lower() and pd.api.types.is_string_dtype(df[c])]
        if not cands:
            return None

        def avg_len(c: Any) -> float:
            s = df[c].dropna().astype(str)
            return float(s.str.len().mean()) if len(s) else 0.0
        return max(cands, key=avg_len)

    return {
        "doc": next((c for c in df.columns if norm(c) in _CMP_DOC_KEYS), None),
        "title": next((c for c in df.columns if "title" in str(c).lower()), None),
        "assignee": pick(("assignee", "applicant"),
                         {"assignee", "assignees", "applicant", "applicants", "currentassignee",
                          "originalassignee"}),
        "country": next((c for c in df.columns if _hints(c, _GEO | _CMP_GEO_EXTRA)), None),
        "date": _find_date_col(df),
        "abstract": longest_text("abstract"),
        "claims": longest_text("claim"),
    }


def _cmp_tech_col(df: pd.DataFrame) -> Optional[str]:
    for c in df.columns:
        if _hints(c, _TECH) and classify_column(df, c) == "category":
            return c
    return None


# ── focus-term (e.g. "PET") helpers ───────────────────────────────────────────

def _cmp_split_terms(term: Any) -> List[str]:
    parts = re.split(r"\s*(?:[,;|]|\bor\b)\s*", str(term), flags=re.I)
    return [p.strip() for p in parts if p and p.strip()]


def _cmp_focus_patterns(term: str) -> List[tuple]:
    t = str(term).strip()
    key = re.sub(r"[^a-z0-9]", "", t.lower())
    key = _CMP_FOCUS_ALIASES.get(key, key)
    if key in _CMP_FOCUS:
        return _CMP_FOCUS[key][0]
    if t.isupper() and 2 <= len(t) <= 5:
        return [(rf"\b{re.escape(t)}\b", True)]
    return [(rf"\b{re.escape(t)}", False)]


def _cmp_focus_exclude(term: Any) -> set:
    out: set = set()
    for t in _cmp_split_terms(term):
        key = re.sub(r"[^a-z0-9]", "", t.lower())
        key = _CMP_FOCUS_ALIASES.get(key, key)
        if key in _CMP_FOCUS:
            out |= _CMP_FOCUS[key][1]
        out |= set(_cmp_terms(t))
        out |= {x.lower() for x in re.findall(r"[A-Za-z]{3,}", t)}
    return out


def _cmp_focus_cols(df: pd.DataFrame, cols: Dict[str, Optional[str]]) -> List[str]:
    chosen = [cols.get("title"), cols.get("abstract"), cols.get("claims")]
    hints = ("polymer", "plastic", "material", "keyword", "description", "summary", "feedstock", "resin")
    for c in df.columns:
        if any(h in str(c).lower() for h in hints) and pd.api.types.is_string_dtype(df[c]):
            chosen.append(c)
    out: List[str] = []
    for c in chosen:
        if c and c not in out:
            out.append(c)
    if not out:
        out = [c for c in df.columns if classify_column(df, c) == "text"]
    if not out:
        out = [c for c in df.columns if pd.api.types.is_string_dtype(df[c])]
    return out


def _cmp_focus_mask(df: pd.DataFrame, term: Any, focus_cols: List[str]) -> np.ndarray:
    mask = np.zeros(len(df), dtype=bool)
    for t in _cmp_split_terms(term):
        for pat, case_sensitive in _cmp_focus_patterns(t):
            for c in focus_cols:
                mask |= df[c].fillna("").astype(str).str.contains(
                    pat, case=case_sensitive, na=False, regex=True).to_numpy(dtype=bool)
    return mask


def _cmp_focus_score(sub: pd.DataFrame, focus_cols: List[str], term: Any) -> np.ndarray:
    score = np.zeros(len(sub), dtype=float)
    for t in _cmp_split_terms(term):
        for pat, case_sensitive in _cmp_focus_patterns(t):
            for c in focus_cols:
                score += sub[c].fillna("").astype(str).str.count(
                    pat, flags=(0 if case_sensitive else re.I)).to_numpy(dtype=float)
    return score


# ── group (e.g. "Europe", "China") helpers ────────────────────────────────────

def _cmp_region_of(label: str) -> Optional[str]:
    return _CMP_REGION_ALIASES.get(re.sub(r"[^a-z]", "", str(label).lower()))


def _cmp_group_mask(df: pd.DataFrame, col: str, label: str) -> np.ndarray:
    """Boolean mask (positional) of rows whose `col` value belongs to the group `label`."""
    vals = df[col].fillna("").astype(str).str.strip().str.lower()
    region = _cmp_region_of(label)
    if region:
        tokens = _CMP_REGIONS[region]
        mask = vals.isin(tokens).to_numpy(dtype=bool)
        has_sep = vals.str.contains(r"[;,/|]", regex=True, na=False).to_numpy(dtype=bool) & ~mask
        if has_sep.any():
            hits = vals[has_sep].apply(
                lambda v: any(p.strip() in tokens for p in re.split(r"[;,/|]", v))).to_numpy(dtype=bool)
            mask[np.flatnonzero(has_sep)[hits]] = True
        return mask
    key = str(label).strip().lower()
    mask = (vals == key).to_numpy(dtype=bool)
    if not mask.any():
        mask = vals.str.contains(re.escape(key), regex=True, na=False).to_numpy(dtype=bool)
    return mask


def _cmp_prefix_mask(df: pd.DataFrame, doc_col: str, label: str) -> np.ndarray:
    """Fallback: country/office code at the start of the document number (EP..., CN...)."""
    region = _cmp_region_of(label)
    key = re.sub(r"[^a-z]", "", str(label).lower())
    if region:
        codes = {c.upper() for c in _CMP_REGIONS[region] if len(c) == 2}
    elif len(key) == 2:
        codes = {key.upper()}
    else:
        return np.zeros(len(df), dtype=bool)
    prefix = df[doc_col].fillna("").astype(str).str.strip().str.upper().str[:2]
    return prefix.isin(codes).to_numpy(dtype=bool)


def _cmp_auto_group_col(df: pd.DataFrame, labels: List[str]) -> Optional[str]:
    best, best_n = None, 0
    for c in df.columns:
        if not _hints(c, _GEO | _CMP_GEO_EXTRA):
            continue
        n = sum(int(_cmp_group_mask(df, c, l).sum()) for l in labels)
        if n > best_n:
            best, best_n = c, n
    return best


def _cmp_prepare(df: pd.DataFrame, group_col: Optional[str], group_a: Any, group_b: Any,
                 group_c: Any, focus_term: Any) -> Dict[str, Any]:
    """Shared set-up: split df into 2-3 groups, optionally keeping only focus-term patents."""
    labels: List[str] = []
    for g in (group_a, group_b, group_c):
        if g is not None and str(g).strip() and str(g).strip() not in labels:
            labels.append(str(g).strip())
    if len(labels) < 2:
        return {"error": "Give at least two groups to compare, e.g. group_a='Europe', group_b='China'."}
    if len(df) == 0:
        return {"error": "Dataset is empty."}

    cols = _cmp_cols(df)
    warnings: List[str] = []

    used_col: Optional[str] = None
    if group_col:
        try:
            used_col = _resolve_column_name(df, group_col)
        except ValueError as exc:
            return {"error": str(exc)}
    else:
        used_col = _cmp_auto_group_col(df, labels)
        if used_col is None and not cols["doc"]:
            return {"error": "Could not find a country/region column. Pass group_col. "
                             f"Available columns: {list(df.columns)}"}

    focus_on = bool(focus_term and str(focus_term).strip())
    focus_cols: List[str] = []
    fmask = np.ones(len(df), dtype=bool)
    if focus_on:
        focus_cols = _cmp_focus_cols(df, cols)
        if not focus_cols:
            return {"error": "No text columns found to search for the focus term."}
        fmask = _cmp_focus_mask(df, focus_term, focus_cols)
        if not fmask.any():
            return {"error": f"No patents mention '{focus_term}' (searched: {', '.join(map(str, focus_cols))})."}

    masks: Dict[str, np.ndarray] = {}
    for l in labels:
        m = _cmp_group_mask(df, used_col, l) if used_col else np.zeros(len(df), dtype=bool)
        if not m.any() and cols["doc"]:
            pm = _cmp_prefix_mask(df, cols["doc"], l)
            if pm.any():
                m = pm
                warnings.append(f"'{l}' was matched through the document-number prefix "
                                f"(e.g. EP/CN), not column '{used_col}'.")
        if not m.any() and used_col:
            top = df[used_col].dropna().astype(str).value_counts().head(8)
            sample = ", ".join(f"{str(i)[:20]} ({c})" for i, c in top.items())
            warnings.append(f"No rows matched '{l}' in '{used_col}'. Values there: {sample}.")
        masks[l] = m

    if len(labels) >= 2:
        stacked = np.vstack([masks[l] for l in labels])
        overlap = int((stacked.sum(axis=0) > 1).sum())
        if overlap:
            warnings.append(f"{overlap} patent(s) belong to more than one group (multi-country entries) "
                            "and are counted in each.")

    positions = {l: np.flatnonzero(masks[l] & fmask) for l in labels}
    totals = {l: int(masks[l].sum()) for l in labels}
    if all(len(p) == 0 for p in positions.values()):
        msg = "No patents matched any of the groups"
        msg += f" together with focus '{focus_term}'." if focus_on else "."
        return {"error": msg + (" " + " ".join(warnings) if warnings else "")}
    for l in labels:
        if len(positions[l]) == 0 and totals[l] > 0:
            warnings.append(f"'{l}' has {totals[l]} patents but none mention '{focus_term}'.")

    union = np.unique(np.concatenate([p for p in positions.values()]))
    return {
        "labels": labels, "col": used_col, "cols": cols, "focus": focus_on, "focus_cols": focus_cols,
        "positions": positions, "groups": {l: df.iloc[positions[l]] for l in labels},
        "totals": totals, "warnings": warnings, "row_labels": df.index[union].tolist(),
    }


def _cmp_explode(series: pd.Series) -> pd.Series:
    s = series.dropna().astype(str).str.split(r"\s*[;|]\s*", regex=True).explode().str.strip()
    return s[s != ""]


def _cmp_find_row(df: pd.DataFrame, token: str, cols: Dict[str, Optional[str]]) -> Optional[tuple]:
    """Return (position, how) of the patent a token refers to, or None."""
    tok = re.sub(r"^(?:row|index|patent|id)\s*#?\s*", "", token.strip(), flags=re.I).strip()
    if not tok:
        return None
    cands: List[Any] = [tok]
    if re.fullmatch(r"-?\d+", tok):
        cands.append(int(tok))
    for cnd in cands:
        try:
            if cnd in df.index:
                loc = df.index.get_loc(cnd)
                if isinstance(loc, slice):
                    return loc.start, "row"
                if isinstance(loc, np.ndarray):
                    return int(np.flatnonzero(loc)[0]), "row"
                return int(loc), "row"
        except (TypeError, KeyError):
            pass
    if cols["doc"]:
        norm = re.sub(r"[^A-Za-z0-9]", "", tok).upper()
        if norm:
            ser = df[cols["doc"]].fillna("").astype(str).str.replace(r"[^A-Za-z0-9]", "", regex=True).str.upper()
            eq = np.flatnonzero((ser == norm).to_numpy(dtype=bool))
            if len(eq):
                return int(eq[0]), "doc id"
            if len(norm) >= 6:
                sw = np.flatnonzero(ser.str.startswith(norm, na=False).to_numpy(dtype=bool))
                if len(sw):
                    return int(sw[0]), "doc id"
    if cols["title"] and len(tok) >= 6:
        hit = np.flatnonzero(df[cols["title"]].fillna("").astype(str).str.contains(
            tok, case=False, regex=False, na=False).to_numpy(dtype=bool))
        if len(hit):
            return int(hit[0]), "title"
    return None


def _cmp_resolve_patents(df: pd.DataFrame, spec: Any, cols: Dict[str, Optional[str]]) -> tuple:
    if isinstance(spec, (list, tuple, set)):
        tokens = [str(x).strip() for x in spec]
    else:
        text = str(spec).strip().strip("[]()")
        tokens = re.split(r"\s*(?:,|;|\||\bvs\.?\b|\band\b)\s*", text, flags=re.I)
    tokens = [t.strip().strip("'\"") for t in tokens if t and t.strip().strip("'\"")]
    positions: List[int] = []
    warnings: List[str] = []
    for t in tokens:
        found = _cmp_find_row(df, t, cols)
        if found is None:
            warnings.append(f"Could not find a patent for '{t}'.")
            continue
        pos, how = found
        if pos in positions:
            continue
        positions.append(pos)
        if how == "title":
            warnings.append(f"'{t}' was matched by title.")
    return positions, warnings


def _cmp_patent_table(df: pd.DataFrame, positions: List[int], cols: Dict[str, Optional[str]],
                      extra: Optional[Dict[str, List[Any]]] = None) -> tuple:
    """Side-by-side table (one row per patent) + a short factual summary. Text is never altered."""
    infos = []
    for pos in positions:
        row = df.iloc[pos]
        label = df.index[pos]
        title = _cmp_val(row, cols["title"])
        abstract = _cmp_val(row, cols["abstract"])
        claims_raw = row[cols["claims"]] if cols["claims"] and pd.notna(row[cols["claims"]]) else ""
        claims_raw = str(claims_raw)
        indep, dep = [], []
        if claims_raw.strip():
            indep, dep, _, _, _ = categorize_claims(claims_raw)
        if indep:
            excerpt = f"[claim {indep[0]['number']}] " + _cmp_cut(" ".join(str(indep[0]["text"]).split()), 85)
        elif abstract:
            excerpt = "[abstract] " + _cmp_cut(abstract, 85)
        else:
            excerpt = ""
        counter = Counter(_cmp_terms(" ".join([title, abstract, claims_raw])))
        year = None
        if cols["date"]:
            y = _cmp_years(pd.Series([row[cols["date"]]])).dropna()
            year = int(y.iloc[0]) if len(y) else None
        infos.append({
            "label": label, "doc": _cmp_val(row, cols["doc"]), "title": title,
            "assignee": _cmp_val(row, cols["assignee"]), "country": _cmp_val(row, cols["country"]),
            "year": year, "n_claims": (len(indep) + len(dep)) if claims_raw.strip() else None,
            "n_indep": len(indep) if claims_raw.strip() else None, "excerpt": excerpt, "counter": counter,
        })
    
    idents: List[str] = []
    for info in infos:
        ident = info["doc"] or f"Row {info['label']}"
        if ident in idents:
            ident = f"{ident} (Row {info['label']})"
        idents.append(ident)

    pairs = []
    for i in range(len(infos)):
        for j in range(i + 1, len(infos)):
            pairs.append((i, j, _cmp_cosine(infos[i]["counter"], infos[j]["counter"])))

    records = []
    for i, info in enumerate(infos):
        others: set = set()
        for j, other in enumerate(infos):
            if j != i:
                others |= set(other["counter"].keys())
        unique = [t for t, _ in info["counter"].most_common() if t not in others][:4]
        sims = []
        for a, b, s in pairs:
            if a == i:
                sims.append(f"{idents[b]}: {s:.2f}")
            elif b == i:
                sims.append(f"{idents[a]}: {s:.2f}")
        rec: Dict[str, Any] = {}
        if extra:
            for name, values in extra.items():
                rec[name] = values[i]
        rec.update({
            "Patent": idents[i], "Row": info["label"], "Title": _cmp_cut(info["title"], 55),
            "Assignee": _cmp_cut(info["assignee"], 24), "Country": _cmp_cut(info["country"], 10),
            "Year": info["year"],
            "Claims": (f"{info['n_claims']} ({info['n_indep']} indep)" if info["n_claims"] is not None else None),
            "Unique_terms": ", ".join(unique), "Similarity": " | ".join(sims), "Excerpt": info["excerpt"],
        })
        records.append(rec)
    table = pd.DataFrame(records)

    common: List[str] = []
    if infos:
        shared = set(infos[0]["counter"].keys())
        for info in infos[1:]:
            shared &= set(info["counter"].keys())
        common = sorted(shared, key=lambda t: -min(info["counter"][t] for info in infos))[:6]
    parts = [f"Compared {len(infos)} patents: {', '.join(idents)}."]
    if pairs:
        hi = max(pairs, key=lambda p: p[2])
        lo = min(pairs, key=lambda p: p[2])
        parts.append(f"Text similarity (0-1): most similar {idents[hi[0]]} / {idents[hi[1]]} = {hi[2]:.2f}")
        if len(pairs) > 1:
            parts[-1] += f"; least similar {idents[lo[0]]} / {idents[lo[1]]} = {lo[2]:.2f}"
        parts[-1] += "."
    if common:
        parts.append(f"Terms in all: {', '.join(common)}.")
    return table, " ".join(parts)

def find_year_col(df: pd.DataFrame) -> Optional[str]:
    """Return the name of a column that looks like a year (int or datetime), or None."""
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            return c
        if pd.api.types.is_numeric_dtype(df[c]):
            s = pd.to_numeric(df[c], errors="coerce")
            if len(s.dropna()) and s.dropna().between(1800, 2100).all():
                return c
    return None

def tool_compare_patents(df: pd.DataFrame, row_ids: str) -> ToolResult:
    """Side-by-side comparison of two or three specific patents (row index or document id)."""
    title = "Patent comparison"
    if len(df) == 0:
        return _cmp_error(title, "Dataset is empty.")
    cols = _cmp_cols(df)
    positions, warnings = _cmp_resolve_patents(df, row_ids, cols)
    if len(positions) < 2:
        return _cmp_error(title, "Need at least two valid patents (row indices or document ids, "
                                 "e.g. '12, 57'). " + " ".join(warnings))
    if len(positions) > 3:
        warnings.append("Only the first 3 patents were compared.")
        positions = positions[:3]
    table, summary = _cmp_patent_table(df, positions, cols)
    res = ToolResult(table, df.index[positions].tolist(), f"Comparison of {len(positions)} patents",
                     "none", summary)
    res.warnings = warnings
    return res


def tool_compare_groups(df: pd.DataFrame, group_a: str, group_b: str, group_c: Optional[str] = None,
                        group_col: Optional[str] = None, focus_term: Optional[str] = None) -> ToolResult:
    """Compare 2-3 groups (e.g. Europe vs China), optionally only patents mentioning focus_term (e.g. PET)."""
    title = "Group comparison"
    prep = _cmp_prepare(df, group_col, group_a, group_b, group_c, focus_term)
    if "error" in prep:
        return _cmp_error(title, prep["error"])
    labels, subs, cols, focus_on = prep["labels"], prep["groups"], prep["cols"], prep["focus"]

    years: Dict[str, pd.Series] = {}
    if cols["date"]:
        for l in labels:
            years[l] = _cmp_years(subs[l][cols["date"]]).dropna().astype(int)
    anchors = [int(y.max()) for y in years.values() if len(y)]
    anchor = max(anchors) if anchors else None
    tech_col = _cmp_tech_col(df)

    rows = []
    for l in labels:
        sub = subs[l]
        n = len(sub)
        rec: Dict[str, Any] = {"Group": l, "Patents": n}
        if focus_on:
            total = prep["totals"][l]
            rec["Group_total"] = total
            rec["Focus_pct"] = round(n / total * 100, 1) if total else 0.0
        if cols["date"]:
            y = years[l]
            if len(y) and anchor is not None:
                rec["Years"] = f"{int(y.min())}-{int(y.max())}"
                rec["Peak_year"] = int(y.value_counts().idxmax())
                rec["Last5y_pct"] = round(float((y >= anchor - 4).sum()) / len(y) * 100, 1)
            else:
                rec["Years"], rec["Peak_year"], rec["Last5y_pct"] = None, None, None
        if cols["assignee"]:
            s = _cmp_explode(sub[cols["assignee"]]).map(normalize_organisation) if n else pd.Series(dtype=str)
            counts = s.value_counts()
            rec["Assignees"] = int(len(counts))
            if len(counts) and n:
                rec["Top_assignee"] = f"{_cmp_cut(str(counts.index[0]), 26)} ({counts.iloc[0] / n * 100:.0f}%)"
                rec["Top5_pct"] = round(min(100.0, counts.head(5).sum() / n * 100), 1)
            else:
                rec["Top_assignee"], rec["Top5_pct"] = None, None
        if tech_col:
            s = _cmp_explode(sub[tech_col]) if n else pd.Series(dtype=str)
            counts = s.value_counts()
            rec["Top_category"] = (f"{_cmp_cut(str(counts.index[0]), 24)} ({counts.iloc[0] / n * 100:.0f}%)"
                                   if len(counts) and n else None)
        rows.append(rec)
    table = pd.DataFrame(rows)

    sizes = {l: len(subs[l]) for l in labels}
    total_n = sum(sizes.values())
    head = "Compared " + " vs ".join(f"{l} ({sizes[l]})" for l in labels)
    if focus_on:
        head += f" on '{focus_term}'"
    parts = [head + "."]
    if total_n:
        lead = max(labels, key=lambda l: sizes[l])
        parts.append(f"{lead} has the most patents ({sizes[lead] / total_n * 100:.0f}% of the compared set).")
    if cols["date"] and "Last5y_pct" in table.columns and table["Last5y_pct"].notna().any():
        parts.append("Last-5-year share: " + ", ".join(
            f"{r['Group']} {r['Last5y_pct']:.0f}%" for _, r in table.iterrows() if pd.notna(r["Last5y_pct"])) + ".")
    if "Top_assignee" in table.columns:
        parts.append("Top assignee: " + ", ".join(
            f"{r['Group']} {r['Top_assignee']}" for _, r in table.iterrows() if pd.notna(r["Top_assignee"])) + ".")
    res = ToolResult(table, prep["row_labels"], title, "none", " ".join(parts))
    res.warnings = prep["warnings"]
    return res


def tool_compare_groups_trend(df: pd.DataFrame, group_a: str, group_b: str, group_c: Optional[str] = None,
                              group_col: Optional[str] = None, focus_term: Optional[str] = None,
                              date_col: Optional[str] = None) -> ToolResult:
    """Yearly filing counts for 2-3 groups, optionally only patents mentioning focus_term."""
    title = "Group trend comparison"
    prep = _cmp_prepare(df, group_col, group_a, group_b, group_c, focus_term)
    if "error" in prep:
        return _cmp_error(title, prep["error"])
    labels, subs = prep["labels"], prep["groups"]
    dcol = date_col or prep["cols"]["date"]
    if not dcol or dcol not in df.columns:
        return _cmp_error(title, "No date column found in the dataset.")

    yearly: Dict[str, pd.Series] = {}
    for l in labels:
        y = _cmp_years(subs[l][dcol]).dropna().astype(int)
        yearly[l] = y.value_counts().sort_index()
    all_years = [int(i) for s in yearly.values() for i in s.index]
    if not all_years:
        return _cmp_error(title, "No dated patents in the selected groups.")
    y0, y1 = min(all_years), max(all_years)
    frames = []
    for l in labels:
        s = yearly[l].reindex(range(y0, y1 + 1), fill_value=0)
        frames.append(pd.DataFrame({"_year": s.index, "Group": l, "count": s.values}))
    trend = pd.concat(frames, ignore_index=True).sort_values(["_year", "Group"]).reset_index(drop=True)

    bits = []
    for l in labels:
        s = yearly[l]
        if len(s):
            bits.append(f"{l}: {int(s.sum())} patents, peak {int(s.idxmax())} ({int(s.max())})")
        else:
            bits.append(f"{l}: no dated patents")
    recent = ", ".join(f"{l} {int(yearly[l][yearly[l].index >= y1 - 2].sum())}" for l in labels)
    bits.append(f"last 3 yrs ({y1 - 2}-{y1}): {recent}")
    head = "Yearly filings" + (f" on '{focus_term}'" if prep["focus"] else "")
    res = ToolResult(trend, prep["row_labels"], f"Filing trend by group ({y0}-{y1})", "trend_facet",
                     head + " - " + "; ".join(bits) + ".")
    res.warnings = prep["warnings"]
    return res


def tool_compare_groups_breakdown(df: pd.DataFrame, group_a: str, group_b: str,
                                  breakdown_col: Optional[str] = None, group_c: Optional[str] = None,
                                  group_col: Optional[str] = None, focus_term: Optional[str] = None,
                                  n: int = 5) -> ToolResult:
    """Top n values of breakdown_col (e.g. assignee, technology) side by side for 2-3 groups."""
    title = "Group breakdown comparison"
    n = max(1, min(int(n), 10))
    prep = _cmp_prepare(df, group_col, group_a, group_b, group_c, focus_term)
    if "error" in prep:
        return _cmp_error(title, prep["error"])
    labels, subs, cols = prep["labels"], prep["groups"], prep["cols"]

    if breakdown_col:
        try:
            bcol = _resolve_column_name(df, breakdown_col)
        except ValueError as exc:
            return _cmp_error(title, str(exc))
    else:
        bcol = cols["assignee"] or _cmp_tech_col(df)
        if not bcol:
            return _cmp_error(title, f"Pass breakdown_col. Available columns: {list(df.columns)}")
    is_org = _is_company_column(bcol)

    per_group: Dict[str, pd.DataFrame] = {}
    for l in labels:
        sub = subs[l]
        size = len(sub)
        s = _cmp_explode(sub[bcol]) if size else pd.Series(dtype=str)
        if is_org and len(s):
            s = s.map(_owner_correction)
        counts = s.value_counts().head(n)
        per_group[l] = pd.DataFrame({
            "Value": [_cmp_cut(str(v), 40) for v in counts.index],
            "Count": [int(c) for c in counts.values],
            "Column": l,
            "Share_pct": [round(c / size * 100, 1) for c in counts.values] if size else [],
        })
    ordered = []
    for rank in range(n):
        for l in labels:
            if rank < len(per_group[l]):
                ordered.append(per_group[l].iloc[[rank]])
    if not ordered:
        return _cmp_error(title, f"No values found in '{bcol}' for the selected groups.")
    table = pd.concat(ordered, ignore_index=True)

    leaders = [f"{l}: {per_group[l]['Value'].iloc[0]} ({per_group[l]['Share_pct'].iloc[0]:.0f}%)"
               for l in labels if len(per_group[l])]
    shared = set.intersection(*[set(per_group[l]["Value"]) for l in labels if len(per_group[l])]) \
        if sum(1 for l in labels if len(per_group[l])) > 1 else set()
    parts = [f"Top {n} {bcol} per group" + (f" on '{focus_term}'" if prep["focus"] else "") + ".",
             "Leaders - " + "; ".join(leaders) + "."]
    if shared:
        parts.append("In every group's top list: " + ", ".join(sorted(shared)[:5]) + ".")
    res = ToolResult(table, prep["row_labels"], f"Top {n} {bcol} by group", "grouped_bar", " ".join(parts))
    res.warnings = prep["warnings"]
    return res



def tool_compare_groups_keywords(df: pd.DataFrame, group_a: str, group_b: str, group_c: Optional[str] = None,
                                 group_col: Optional[str] = None, focus_term: Optional[str] = None,
                                 n: int = 4) -> ToolResult:
    """Terms that characterise each group (titles/abstracts), optionally only patents mentioning focus_term."""
    title = "Group keyword comparison"
    n = max(1, min(int(n), 10))
    prep = _cmp_prepare(df, group_col, group_a, group_b, group_c, focus_term)
    if "error" in prep:
        return _cmp_error(title, prep["error"])
    labels, subs, cols = prep["labels"], prep["groups"], prep["cols"]

    tcols = [c for c in (cols["title"], cols["abstract"]) if c]
    if not cols["abstract"] and cols["claims"]:
        tcols.append(cols["claims"])
    if not tcols:
        tcols = prep["focus_cols"] or _cmp_focus_cols(df, cols)
    if not tcols:
        return _cmp_error(title, "No text columns (title/abstract/claims) to analyse.")
    exclude = _cmp_focus_exclude(focus_term) if prep["focus"] else set()

    doc_freq: Dict[str, Counter] = {}
    sizes: Dict[str, int] = {}
    for l in labels:
        sub = subs[l]
        cnt: Counter = Counter()
        if len(sub):
            texts = sub[tcols].fillna("").astype(str).apply(" ".join, axis=1)
            for t in texts:
                cnt.update(set(_cmp_terms(t)) - exclude)
        doc_freq[l], sizes[l] = cnt, len(sub)
    active = [l for l in labels if sizes[l] > 0]
    if len(active) < 2:
        return _cmp_error(title, "Need at least two non-empty groups to compare keywords. "
                                 + " ".join(prep["warnings"]))

    alpha = 0.5
    per_group: Dict[str, pd.DataFrame] = {}
    for l in active:
        n_g = sizes[l]
        n_o = sum(sizes[o] for o in active if o != l)
        other: Counter = Counter()
        for o in active:
            if o != l:
                other.update(doc_freq[o])
        min_support = 1 if n_g < 4 else max(2, math.ceil(0.02 * n_g))
        scored = []
        for term, a in doc_freq[l].items():
            if a < min_support:
                continue
            b = other.get(term, 0)
            lo = (math.log((a + alpha) / (n_g - a + alpha))
                  - math.log((b + alpha) / (n_o - b + alpha)))
            scored.append((lo, a, b, term))
        scored.sort(key=lambda x: (-x[0], -x[1], x[3]))
        top = scored[:n]
        per_group[l] = pd.DataFrame({
            "Value": [t[3] for t in top], "Count": [int(t[1]) for t in top], "Column": l,
            "Share_pct": [round(t[1] / n_g * 100, 1) for t in top],
            "Other_pct": [round(t[2] / n_o * 100, 1) for t in top],
        })
    ordered = []
    for rank in range(n):
        for l in active:
            if rank < len(per_group[l]):
                ordered.append(per_group[l].iloc[[rank]])
    if not ordered:
        return _cmp_error(title, "No distinctive terms found (groups may be too small).")
    table = pd.concat(ordered, ignore_index=True)

    shared_scores = []
    for term in set.intersection(*[set(doc_freq[l].keys()) for l in active]):
        share = min(doc_freq[l][term] / sizes[l] for l in active)
        if share > 0:
            shared_scores.append((share, term))
    shared_scores.sort(key=lambda x: (-x[0], x[1]))
    parts = ["Distinctive terms" + (f" (excluding '{focus_term}' words)" if prep["focus"] else "") + " - "
             + "; ".join(f"{l}: {', '.join(per_group[l]['Value'].tolist()[:4])}" for l in active) + "."]
    if shared_scores:
        parts.append("Common to all: " + ", ".join(t for _, t in shared_scores[:5]) + ".")
    parts.append("Sizes: " + ", ".join(f"{l} {sizes[l]}" for l in active) + ".")
    res = ToolResult(table, prep["row_labels"], "Distinctive terms by group", "grouped_bar", " ".join(parts))
    res.warnings = prep["warnings"]
    return res


def tool_compare_representative_patents(df: pd.DataFrame, group_a: str, group_b: str,
                                        group_c: Optional[str] = None, group_col: Optional[str] = None,
                                        focus_term: Optional[str] = None) -> ToolResult:
    """Pick the patent that mentions focus_term most in each group and compare them side by side."""
    title = "Representative patent comparison"
    prep = _cmp_prepare(df, group_col, group_a, group_b, group_c, focus_term)
    if "error" in prep:
        return _cmp_error(title, prep["error"])
    labels, cols = prep["labels"], prep["cols"]

    positions: List[int] = []
    group_labels: List[str] = []
    hits: List[Any] = []
    warnings = list(prep["warnings"])
    for l in labels:
        pos = prep["positions"][l]
        if len(pos) == 0:
            continue
        sub = df.iloc[pos]
        if prep["focus"]:
            score = _cmp_focus_score(sub, prep["focus_cols"], focus_term)
        else:
            body = cols["claims"] or cols["abstract"]
            score = sub[body].fillna("").astype(str).str.len().to_numpy(dtype=float) if body \
                else np.zeros(len(sub))
        score = np.nan_to_num(score)
        best = int(np.argmax(score))
        positions.append(int(pos[best]))
        group_labels.append(l)
        hits.append(int(score[best]) if prep["focus"] else None)
    if len(positions) < 2:
        return _cmp_error(title, "Need patents in at least two groups. " + " ".join(warnings))

    extra: Dict[str, List[Any]] = {"Group": group_labels}
    if prep["focus"]:
        extra["Focus_hits"] = hits
    table, summary = _cmp_patent_table(df, positions, cols, extra=extra)
    basis = (f"top '{focus_term}' mentions per group"
             if prep["focus"] else "longest text per group")
    summary += f" Selection: {basis} (an example, not an average)."
    res = ToolResult(table, df.index[positions].tolist(), f"Representative patents: {' vs '.join(group_labels)}",
                     "none", summary)
    res.warnings = warnings
    return res

DATASET_TOOL_FUNCTIONS = {
    "tool_count_records": tool_count_records,
    "tool_distribution": tool_distribution,
    "tool_top_n": tool_top_n,
    "tool_bottom_n": tool_bottom_n,
    "tool_concentration": tool_concentration,
    "tool_unique_count": tool_unique_count,
    "tool_cooccurrence": tool_cooccurrence,
    "tool_trend": tool_trend,
    "tool_trend_by_facet": tool_trend_by_facet,
    "tool_yoy_growth": tool_yoy_growth,
    "tool_summarize": tool_summarize,
    "tool_keyword_search": tool_keyword_search,
    "tool_numeric_summary": tool_numeric_summary,
    "tool_numeric_distribution": tool_numeric_distribution,
    "tool_missing_data": tool_missing_data,
    "tool_family_invention_count": tool_family_invention_count,
    "tool_data_quality_report": tool_data_quality_report,
    "tool_find_duplicate_patents": tool_find_duplicate_patents,
    "tool_new_entrants": tool_new_entrants,
    "tool_filing_to_grant_time": tool_filing_to_grant_time,
    "tool_legal_status": tool_legal_status,
    "tool_classification_analysis": tool_classification_analysis,
    "tool_inventor_analysis": tool_inventor_analysis,
    "tool_citation_analysis": tool_citation_analysis,
    "tool_date_interval_analysis": tool_date_interval_analysis,
    "tool_legal_status_audit": tool_legal_status_audit,
    "tool_citation_network": tool_citation_network,
    "tool_multidimensional_aggregate": tool_multidimensional_aggregate,
    "tool_missing_value_flags": tool_missing_value_flags,
    "tool_inventor_collaboration": tool_inventor_collaboration,
    "tool_inventor_country_distribution": tool_inventor_country_distribution,
    "tool_inventor_family_overlap": tool_inventor_family_overlap,
    "tool_inventor_citation_analysis": tool_inventor_citation_analysis,
    "tool_inventor_assignee_overlap": tool_inventor_assignee_overlap,
    "tool_inventor_age_analysis": tool_inventor_age_analysis,
    "tool_inventor_gender_distribution": tool_inventor_gender_distribution,
    "tool_inventor_education_level": tool_inventor_education_level,
    "tool_inventor_employment_history": tool_inventor_employment_history,
    "tool_inventor_patent_lifecycle": tool_inventor_patent_lifecycle,
    "tool_inventor_patent_citations_over_time": tool_inventor_patent_citations_over_time,
    "tool_inventor_patent_type_distribution": tool_inventor_patent_type_distribution,
    "tool_inventor_patent_technology_overlap": tool_inventor_patent_technology_overlap,
    "tool_inventor_patent_impact_factor": tool_inventor_patent_impact_factor,
    "tool_inventor_patent_collaboration_network": tool_inventor_patent_collaboration_network,
    "tool_inventor_patent_renewal_rate": tool_inventor_patent_renewal_rate,
    "tool_inventor_patent_licensing_activity": tool_inventor_patent_licensing_activity,
    "tool_inventor_patent_legal_status": tool_inventor_patent_legal_status,
    "tool_inventor_patent_family_size": tool_inventor_patent_family_size,
    "tool_inventor_patent_family_citations": tool_inventor_patent_family_citations,
    "tool_compare_datasets": tool_compare_datasets,
    "tool_compare_dataset_column": tool_compare_dataset_column,
    "tool_compare_dataset_patent_ids": tool_compare_dataset_patent_ids,
    "tool_compare_dataset_trends": tool_compare_dataset_trends,
    "tool_compare_selected_datasets": tool_compare_selected_datasets,
    "tool_portfolio_overlap": tool_portfolio_overlap,
    "tool_collaboration": tool_collaboration,
    "tool_multi_column_comparison": tool_multi_column_comparison,
    "tool_assignee_year_count": tool_assignee_year_count,
    "tool_compare_patents": tool_compare_patents,
    "tool_compare_groups": tool_compare_groups,
    "tool_compare_groups_trend": tool_compare_groups_trend,
    "tool_compare_groups_breakdown": tool_compare_groups_breakdown,
    "tool_compare_groups_keywords": tool_compare_groups_keywords,
    "tool_compare_representative_patents": tool_compare_representative_patents,
    "find_year_col": find_year_col,
}

_DATASET_TOOL_DESCRIPTIONS = {
    "tool_count_records": "Count rows.",
    "tool_distribution": "Count values in a column; splits multi-owner cells for owner-name fields.",
    "tool_top_n": "Top n values in col.",
    "tool_bottom_n": "Lowest n values in col.",
    "tool_concentration": "Concentration in col.",
    "tool_unique_count": "Unique count in col.",
    "tool_cooccurrence": "Cross-tab col_a x col_b.",
    "tool_trend": "Yearly trend.",
    "tool_trend_by_facet": "Yearly trend by facet.",
    "tool_yoy_growth": "YoY growth.",
    "tool_summarize": "Summarize row_index text.",
    "tool_keyword_search": "Keyword search.",
    "tool_numeric_summary": "Numeric stats for col.",
    "tool_numeric_distribution": "Numeric dist for col.",
    "tool_missing_data": "Missing values audit.",
    "tool_family_invention_count": "Count records, distinct patent IDs, patent families, and inventions using explicit dataset identifiers; disclose proxy counts.",
    "tool_data_quality_report": "Audit missing values, exact duplicate rows, repeated normalized patent IDs, and invalid dates.",
    "tool_find_duplicate_patents": "For duplicate-patent questions, count extra duplicate records across repeated normalized patent-ID groups; report exact-title matches only as unconfirmed candidates.",
    "tool_new_entrants": "List owners first observed within latest N years in the selected date column; shows that column and history warning.",
    "tool_filing_to_grant_time": "Calculate valid filing-to-grant intervals; pending records are excluded. Optionally group by owner.",
    "tool_legal_status": "Count file status labels and heuristic buckets; never treat buckets as a legal determination.",
    "tool_classification_analysis": "Count CPC/IPC codes at full, subclass, or class level.",
    "tool_inventor_analysis": "Rank inventor names and record counts; name matching is heuristic.",
    "tool_citation_analysis": "Summarize available citation counts/references and list top-cited patents with IDs and titles when available.",
    "tool_date_interval_analysis": "Calculate record-level day intervals between two chosen dates; flags year-only approximations and reversed dates.",
    "tool_legal_status_audit": "Audit reported status, grant, expiry, and jurisdiction fields; no official-register lookup or legal determination.",
    "tool_citation_network": "Build citing-to-cited patent edge and node tables from patent IDs and reference lists; aggregate counts alone are insufficient.",
    "tool_multidimensional_aggregate": "Apply filters [{col,operator,value}], optionally deduplicate by fields, group by multiple columns, and count records plus distinct patent IDs.",
    "tool_missing_value_flags": "For selected columns, report missing counts and return row-level boolean flags for records with missing values.",
    "tool_inventor_collaboration": "Count distinct inventors per patent and rank frequent co-inventor pairs.",
    "tool_inventor_country_distribution": "Aggregate explicit inventor-country metadata; patent publication country is not a substitute.",
    "tool_inventor_family_overlap": "Find normalized inventor names appearing in multiple patent families.",
    "tool_inventor_citation_analysis": "Rank inventors by sums of supplied patent citation counts.",
    "tool_inventor_assignee_overlap": "List inventors associated with multiple assignees in uploaded records.",
    "tool_inventor_age_analysis": "Calculate age at filing only when inventor birth dates and filing dates are present.",
    "tool_inventor_gender_distribution": "Summarize explicit inventor-gender metadata; never infer gender from names.",
    "tool_inventor_education_level": "Summarize explicit inventor education metadata; never infer education from names or employers.",
    "tool_inventor_employment_history": "Build an assignee/year timeline from patents; this is not verified employment history.",
    "tool_inventor_patent_lifecycle": "Summarize inventor patent filing, grant, and expiry milestones present in the file.",
    "tool_inventor_patent_citations_over_time": "Group explicit citation-event dates by inventor and year; publication dates are not citation dates.",
    "tool_inventor_patent_type_distribution": "Count patent-type metadata by inventor when the field is present.",
    "tool_inventor_patent_technology_overlap": "List CPC/IPC codes and overlap breadth for each inventor.",
    "tool_inventor_patent_impact_factor": "Compute simple supplied citations per year since filing/publication; not a standardized impact factor.",
    "tool_inventor_patent_collaboration_network": "Return inventor co-invention edge and node tables from patent co-authorship.",
    "tool_inventor_patent_renewal_rate": "Calculate renewal flags only from an explicit renewal/annuity field.",
    "tool_inventor_patent_licensing_activity": "Count licensed records only from explicit licensing metadata.",
    "tool_inventor_patent_legal_status": "Group file-reported legal-status labels by inventor; no official status verification.",
    "tool_inventor_patent_family_size": "Rank inventor family breadth using distinct patent IDs per family where available.",
    "tool_inventor_patent_family_citations": "Aggregate supplied patent citation counts within inventor-family pairs.",
    "tool_compare_datasets": "Compare two loaded datasets' record counts, schema, date coverage, and patent-ID coverage without merging them.",
    "tool_compare_dataset_column": "Compare counts/shares for a same-named column, or numeric summaries when both versions are numeric.",
    "tool_compare_dataset_patent_ids": "Compare exact normalized patent-ID sets and list shared/unique IDs across two loaded datasets.",
    "tool_compare_dataset_trends": "Compare zero-filled yearly record trends using each dataset's date field.",
    "tool_compare_selected_datasets": "Compare all files selected for this question. analysis: overview, field, patent_ids, or trend. For field analysis give a shared column; never treat one selected file as primary.",
    "tool_portfolio_overlap": "Compare two exact owner names by shared/exclusive CPC/IPC codes at full, subclass, or class level.",
    "tool_collaboration": "Collab stats for flag_col.",
    "tool_multi_column_comparison": "Compare col_a vs col_b.",
    "tool_assignee_year_count": "Assignee count in year.",
    "tool_compare_patents": "Compare 2-3 specific patents side by side. row_ids='12, 57' (row index or doc id).",
    "tool_compare_groups": "Compare 2-3 groups (e.g. Europe vs China) with key metrics; optional focus_term (e.g. PET) filters first.",
    "tool_compare_groups_trend": "Yearly filings of 2-3 groups; optional focus_term.",
    "tool_compare_groups_breakdown": "Top values of breakdown_col (assignee, technology...) per group; optional focus_term.",
    "tool_compare_groups_keywords": "Distinctive terms per group from titles/abstracts; optional focus_term.",
    "tool_compare_representative_patents": "Pick the top focus_term patent of each group and compare them side by side.",
    "find_year_col": "Find a column that looks like a year (int or datetime).",

}

_COLUMN_PARAM_NAMES = {
    "col",
    "column",
    "col_a",
    "col_b",
    "date_col",
    "facet",
    "assignee_col",
    "flag_col",
    "col_name",
    "family_col",
    "invention_col",
    "patent_id_col",
    "title_col",
    "filing_date_col",
    "grant_date_col",
    "status_col",
    "classification_col",
    "inventor_col",
    "citation_count_col",
    "references_col",
    "start_date_col",
    "end_date_col",
    "expiration_date_col",
    "jurisdiction_col",
    "group_col",
    "inventor_country_col",
    "birth_date_col",
    "gender_col",
    "education_col",
    "citation_date_col",
    "patent_type_col",
    "renewal_col",
    "license_col",
}

def _json_schema_for_type(annotation: Any, df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    origin = get_origin(annotation)
    if origin is Union:
        non_none = [arg for arg in get_args(annotation) if arg is not type(None)]
        if len(non_none) == 1:
            return _json_schema_for_type(non_none[0], df)
    if annotation is Any:
        if df is not None and pd.api.types.is_integer_dtype(df.index):
            return {"type": "integer"}
        return {"type": "string"}
    if annotation is str:
        return {"type": "string"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if annotation is bool:
        return {"type": "boolean"}
    if origin is list:
        item_type = get_args(annotation)[0]
        return {"type": "array", "items": _json_schema_for_type(item_type, df)}
    if origin is dict:
        return {"type": "object", "properties": {
            "col": {"type": "string"},
            "operator": {"type": "string", "enum": ["eq", "ne", "contains", "in", "between", "gt", "gte", "lt", "lte", "is_null", "not_null"]},
            "value": {},
        }, "required": ["col", "operator"], "additionalProperties": False}
    return {"type": "string"}

def get_dataset_tool_specs(df: Optional[pd.DataFrame] = None) -> List[Dict[str, Any]]:
    """Return ultra-compact OpenAI/Groq-compatible function schemas."""
    specs = []
    for name, function in DATASET_TOOL_FUNCTIONS.items():
        annotations = get_type_hints(function)
        properties = {}
        required = []
        for parameter in inspect.signature(function).parameters.values():
            if parameter.name in ("df", "other_df", "comparison_datasets", "render_ui"):
                continue
            properties[parameter.name] = _json_schema_for_type(
                annotations.get(parameter.name, Any), df
            )
            if parameter.default is inspect.Parameter.empty:
                required.append(parameter.name)

        specs.append({
            "type": "function",
            "function": {
                "name": name,
                "description": _DATASET_TOOL_DESCRIPTIONS[name],
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                    "additionalProperties": False,
                },
            },
        })
    return specs

def _value_for_llm(value: Any, max_items: int = 10, max_str_len: int = 180) -> Any:
    if isinstance(value, pd.Series):
        items = list(value.items())[:max_items]
        return [
            {"label": _value_for_llm(index, max_items, max_str_len), "result": _value_for_llm(item, max_items, max_str_len)}
            for index, item in items
        ]
    if isinstance(value, pd.DataFrame):
        if len(value) <= max_items:
            selected = value
        else:
            # Keep both ends so chronological outputs expose the latest years too.
            head_count = max_items // 2
            tail_count = max_items - head_count
            selected = pd.concat([value.head(head_count), value.tail(tail_count)])
        records = selected.to_dict(orient="records")
        return [
            {str(key): _value_for_llm(item, max_items, max_str_len) for key, item in record.items()}
            for record in records
        ]
    if isinstance(value, dict):
        return {str(key): _value_for_llm(item, max_items, max_str_len) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_value_for_llm(item, max_items, max_str_len) for item in value[:max_items]]
    if isinstance(value, np.generic):
        return _value_for_llm(value.item(), max_items, max_str_len)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, str):
        return value if len(value) <= max_str_len else value[:max_str_len - 3] + "..."
    if value is None or isinstance(value, (int, float, bool)):
        return value
    return str(value)


def _is_patent_text_field(field_name: Any) -> bool:
    normalized = re.sub(r"[^a-z0-9]", "", str(field_name).lower())
    if normalized.endswith(("count", "number", "num", "id")):
        return False
    return (
        normalized == "title" or "abstract" in normalized or "description" in normalized
        or "disclosure" in normalized or "excerpt" in normalized or "snippet" in normalized
        or "fulltext" in normalized or "patenttext" in normalized
        or normalized in {"claim", "claims"} or "claimtext" in normalized
    )


def _sanitize_tool_value_for_llm(value: Any) -> Any:
    """Keep tool outputs useful while withholding patent prose from the chat model."""
    withheld = "[patent text withheld; view matching records in the app]"
    if isinstance(value, pd.DataFrame):
        safe = value.copy()
        for column in safe.columns:
            if _is_patent_text_field(column):
                safe[column] = withheld
        return safe
    if isinstance(value, pd.Series):
        return pd.Series({
            index: withheld if _is_patent_text_field(index) else _sanitize_tool_value_for_llm(item)
            for index, item in value.items()
        })
    if isinstance(value, dict):
        return {
            key: withheld if _is_patent_text_field(key) else _sanitize_tool_value_for_llm(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize_tool_value_for_llm(item) for item in value]
    return value

def _resolve_column_name(df: pd.DataFrame, col_value: Any) -> str:
    """Resolve a column name against df.columns, tolerating case/spacing differences."""
    if col_value in df.columns:
        return col_value
    if not isinstance(col_value, str):
        raise ValueError(
            f"Column '{col_value}' not found. Available columns: {list(df.columns)}"
        )
    target = col_value.strip()
    if target in df.columns:
        return target
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    if target.lower() in lower_map:
        return lower_map[target.lower()]
    norm_target = re.sub(r"[\s_]+", "", target.lower())
    norm_map = {re.sub(r"[\s_]+", "", str(c).lower()): c for c in df.columns}
    if norm_target in norm_map:
        return norm_map[norm_target]
    raise ValueError(
        f"Column '{col_value}' not found. Available columns: {list(df.columns)}"
    )

def _normalize_tool_arguments(
    name: str, arguments: Dict[str, Any], df: pd.DataFrame
) -> Dict[str, Any]:
    """Normalize LLM-supplied arguments to match the target tool's signature."""
    function = DATASET_TOOL_FUNCTIONS[name]
    sig_params = inspect.signature(function).parameters
    expected = {p for p in sig_params if p not in ("df", "other_df", "comparison_datasets", "render_ui")}
    normalized = dict(arguments)

    alias_groups = [
        ("col", ("column", "column_name", "col_name", "field")),
        ("col_name", ("col", "column", "column_name")),
        ("date_col", ("col", "column", "date_column")),
        ("flag_col", ("col", "column", "collaboration_col")),
        ("assignee_col", ("col", "column", "applicant_col")),
    ]
    for target_key, aliases in alias_groups:
        if target_key in expected and target_key not in normalized:
            for alias in aliases:
                if alias in normalized and alias not in expected:
                    normalized[target_key] = normalized.pop(alias)
                    break

    normalized = {k: v for k, v in normalized.items() if k in expected}

    for param_name in list(normalized.keys()):
        val = normalized[param_name]
        if param_name in _COLUMN_PARAM_NAMES and val is not None:
            normalized[param_name] = _resolve_column_name(df, val)
        elif param_name in ("text_cols", "columns", "group_by", "deduplicate_by") and val is not None:
            cols = [val] if isinstance(val, str) else list(val)
            normalized[param_name] = [_resolve_column_name(df, c) for c in cols]
        elif param_name == "filters" and val is not None:
            if not isinstance(val, list):
                raise ValueError("filters must be a list of {col, operator, value} objects.")
            normalized["filters"] = [
                {**item, "col": _resolve_column_name(df, item["col"])}
                if isinstance(item, dict) and "col" in item else item
                for item in val
            ]
        elif param_name in ("n", "year") and isinstance(val, str) and val.strip().lstrip("-").isdigit():
            normalized[param_name] = int(val.strip())

    missing_required = [
        p_name
        for p_name, p_obj in sig_params.items()
        if p_name not in ("df", "other_df", "comparison_datasets", "render_ui")
        and p_obj.default is inspect.Parameter.empty
        and p_name not in normalized
    ]
    if missing_required:
        raise ValueError(
            f"Tool '{name}' missing required parameter(s): {', '.join(missing_required)}. "
            f"Available columns: {list(df.columns)}"
        )

    if name == "tool_summarize":
        normalized["render_ui"] = False

    return normalized

def execute_dataset_tool(
    name: str,
    arguments: Any,
    df: pd.DataFrame,
    collect_result: Optional[List[ToolResult]] = None,
    comparison_datasets: Optional[Dict[str, pd.DataFrame]] = None,
) -> str:
    """Execute a registered dataset tool and encode its result for a tool reply."""
    if name not in DATASET_TOOL_FUNCTIONS:
        raise ValueError(f"Unknown dataset tool: {name}")
    if arguments is None or (isinstance(arguments, str) and not arguments.strip()):
        arguments = {}
    elif isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(arguments, dict):
        raise TypeError("Tool arguments must be a JSON object.")

    function = DATASET_TOOL_FUNCTIONS[name]
    normalized_args = _normalize_tool_arguments(name, arguments, df)
    if "other_df" in inspect.signature(function).parameters:
        other_name = normalized_args.get("other_dataset")
        if not other_name or other_name not in (comparison_datasets or {}):
            available = list((comparison_datasets or {}).keys())
            raise ValueError(f"Choose another loaded dataset to compare. Available datasets: {available}")
        normalized_args["other_df"] = comparison_datasets[other_name]
    if "comparison_datasets" in inspect.signature(function).parameters:
        normalized_args["comparison_datasets"] = comparison_datasets or {}
    result = function(df, **normalized_args)
    if not isinstance(result, ToolResult):
        raise TypeError(f"{name} did not return a ToolResult.")
    result.tool_name = name
    result.tool_arguments = {
        key: value for key, value in normalized_args.items()
        if key not in ("other_df", "comparison_datasets", "render_ui")
    }
    add_small_sample_warning(result, len(df))

    if collect_result is not None:
        collect_result.append(result)

    llm_value = result.value
    if name == "tool_summarize" and isinstance(llm_value, dict):
        llm_value = {
            "executive_summary": str(llm_value.get("executive_summary", ""))[:1200],
            "flowcharts": [
                {
                    "independent_claim": fc.get("independent_claim"),
                    "dependent_claim_count": fc.get("dependent_claim_count"),
                    "has_diagram": bool(fc.get("mermaid_code")),
                    "error": fc.get("error"),
                }
                for fc in llm_value.get("flowcharts", [])
            ],
        }

    payload: Dict[str, Any] = {
        "description": result.description,
        "summary": (result.summary[:400] + "..." if len(result.summary) > 400 else result.summary),
        "value": _value_for_llm(_sanitize_tool_value_for_llm(llm_value)),
        "row_count": len(result.row_ids),
        "row_count_unit": "records",
        "dataset_record_count": len(df),
        "count_basis": "record rows unless this tool explicitly returns distinct family or invention counts",
        "row_ids": _value_for_llm(result.row_ids[:10]),
    }
    if result.warnings:
        payload["warnings"] = result.warnings
    if isinstance(result.value, (pd.Series, pd.DataFrame)) and len(result.value) > 10:
        payload["truncated"] = True
        payload["total_items"] = len(result.value)
    return json.dumps(payload, ensure_ascii=False, default=str)


def _clean_assistant_text(text: str) -> str:
    """Strip any leaked model <think> reasoning tags from final user-facing text."""
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


def _is_tool_validation_error(exc: Exception) -> bool:
    """True for Groq/OpenAI 400s caused by a malformed or invalid tool call."""
    err_text = str(exc).lower()
    body = getattr(exc, "body", None)
    if body:
        err_text += " " + str(body).lower()
    return any(
        marker in err_text
        for marker in (
            "tool call validation failed",
            "tool_use_failed",
            "did not match schema",
            "failed to call a function",
            "failed to parse tool call",
            "failed_generation",
        )
    )


def _flatten_tool_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Turn tool-call history into plain text so it can be sent to a request that has no `tools`."""
    flat: List[Dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        if role == "tool":
            flat.append({"role": "user", "content": "Tool result: " + str(m.get("content", ""))[:1500]})
        elif role == "assistant" and m.get("tool_calls"):
            continue
        else:
            flat.append(m)
    return flat


def _trim_conversation(messages: List[Dict[str, Any]], max_chars: int = 5000) -> List[Dict[str, Any]]:
    """Keep system message + most recent messages within a tight character budget."""
    if not messages:
        return []
    system_msgs = [dict(m) for m in messages if m.get("role") == "system"][:1]
    rest = [m for m in messages if m.get("role") != "system"]

    def _msg_len(m: Dict[str, Any]) -> int:
        return len(str(m.get("content") or "")) + len(str(m.get("tool_calls") or ""))

    if system_msgs and len(str(system_msgs[0].get("content") or "")) > max_chars // 2:
        system_msgs[0]["content"] = str(system_msgs[0]["content"])[:max_chars // 2]

    budget = max_chars - sum(_msg_len(m) for m in system_msgs)
    kept: List[Dict[str, Any]] = []
    for m in reversed(rest):
        mlen = _msg_len(m)
        if kept and budget - mlen < 0:
            break
        kept.append(m)
        budget -= mlen
    kept.reverse()

    while kept and kept[0].get("role") == "tool":
        kept.pop(0)
    return system_msgs + kept


def _is_request_too_large_error(exc: Exception) -> bool:
    err_text = str(exc).lower()
    return "413" in err_text or "request too large" in err_text or "tokens per minute" in err_text


def _is_rate_limit_error(exc: Exception) -> bool:
    if getattr(exc, "status_code", None) == 429:
        return True
    err_text = str(exc).lower()
    body = getattr(exc, "body", None)
    if body:
        err_text += " " + str(body).lower()
    return any(marker in err_text for marker in (
        "rate_limit", "rate limit", "too many requests", "quota exceeded",
        "insufficient_quota", "resource exhausted", "free tier limit",
    ))


def _is_tool_choice_none_error(exc: Exception) -> bool:
    err_text = str(exc).lower()
    body = getattr(exc, "body", None)
    if body:
        err_text += " " + str(body).lower()
    return "tool choice is none" in err_text or "but model called a tool" in err_text


def chat_with_dataset(
    client: Any,
    model: str,
    messages: List[Dict[str, Any]],
    df: pd.DataFrame,
    max_tool_rounds: int = 4,
    tool_results_out: Optional[List[ToolResult]] = None,
    fallback_status_out: Optional[List[str]] = None,
    comparison_datasets: Optional[Dict[str, pd.DataFrame]] = None,
    enabled_tool_names: Optional[set[str]] = None,
) -> str:
    """Run an OpenAI-compatible chat request with access to dataset tools."""
    if max_tool_rounds < 1:
        raise ValueError("max_tool_rounds must be at least 1.")

    tool_specs = get_dataset_tool_specs(df)
    if enabled_tool_names is not None:
        tool_specs = [item for item in tool_specs
                      if item["function"]["name"] in enabled_tool_names]
    conversation = _trim_conversation(list(messages))
    latest_user_text = next(
        (str(message.get("content", "")) for message in reversed(conversation)
         if message.get("role") == "user"),
        "",
    )
    if (re.search(r"\b(?:duplicate|duplicates|duplicated)\b", latest_user_text, re.I)
            and re.search(r"\b(?:patents?|publications?|records?|ids?)\b", latest_user_text, re.I)):
        result = tool_find_duplicate_patents(df)
        result.tool_name = "tool_find_duplicate_patents"
        result.tool_arguments = {}
        add_small_sample_warning(result, len(df))
        if tool_results_out is not None:
            tool_results_out.append(result)
        return result.summary
    cols_str = ", ".join(str(c) for c in df.columns)
    validation_retries = 0
    tool_rounds = 0
    retry_hint: Optional[Dict[str, Any]] = None
    active_model = model
    attempted_models = {model}
    NO_TOOLS_NOTE = "Answer in plain text only, using the tool results above. Do not call any tools or functions."

    def _local_summary() -> str:
        summaries = [str(result.summary).strip() for result in (tool_results_out or []) if str(result.summary).strip()]
        return "\n\n".join(summaries) if summaries else "I could not write up the result."

    def _switch_to_fallback(reason: str = "rate limit") -> bool:
        nonlocal active_model
        next_model = next((candidate for candidate in FALLBACK_MODEL_IDS
                           if candidate not in attempted_models), None)
        if next_model is None:
            return False
        previous_model = active_model
        active_model = next_model
        attempted_models.add(next_model)
        if fallback_status_out is not None:
            message = (f"{previous_model} hit a {reason}; switched to {next_model}."
                       if len(attempted_models) == 2
                       else f"{previous_model} also hit a {reason}; switched to {next_model}.")
            if fallback_status_out:
                fallback_status_out[0] = message
            else:
                fallback_status_out.append(message)
        return True

    def _plain_answer(msgs: List[Dict[str, Any]], max_chars: int = 5000) -> str:
        """Answer without tools (fallback path)."""
        plain = _flatten_tool_messages(_trim_conversation(msgs, max_chars=max_chars))
        plain = plain + [{"role": "user", "content": NO_TOOLS_NOTE}]
        choice_retried = False
        temperature = 0.3
        while True:
            try:
                fallback = client.chat.completions.create(
                    model=active_model,
                    messages=plain,
                    **_llm_kwargs(client, active_model, 4096, temperature),
                )
                break
            except openai.APIStatusError as exc:
                if _is_tool_choice_none_error(exc):
                    if not choice_retried:
                        choice_retried = True
                        temperature = 0.0
                        continue
                    if _switch_to_fallback("tool-choice error"):
                        choice_retried = False
                        temperature = 0.0
                        continue
                    return _local_summary()
                if not _is_rate_limit_error(exc) or not _switch_to_fallback():
                    raise
        return _clean_assistant_text(fallback.choices[0].message.content or "")

    while tool_rounds < max_tool_rounds:
        request_msgs = _trim_conversation(conversation)
        if retry_hint:
            # NOTE: must NOT be role "system": _trim_conversation keeps only the first system message,
            # so the previous retry hint was silently dropped and the identical request was re-sent.
            request_msgs = request_msgs + [retry_hint]
            retry_hint = None
        try:
            completion = client.chat.completions.create(
                model=active_model,
                messages=request_msgs,
                tools=tool_specs,
                tool_choice="auto",
                # 512 tokens was too small for a reasoning model (reasoning + tool-call JSON got truncated).
                **_llm_kwargs(client, active_model, 2048, 0.1 if validation_retries else 0.2),
            )
        except openai.APIStatusError as exc:
            if _is_rate_limit_error(exc):
                if _switch_to_fallback():
                    continue
                raise
            if _is_request_too_large_error(exc):
                return _plain_answer(conversation, max_chars=2500)
            if isinstance(exc, openai.BadRequestError) and _is_tool_validation_error(exc):
                if validation_retries < 2:
                    validation_retries += 1
                    retry_hint = {
                        "role": "user",
                        "content": (
                            "[system note] Your previous tool call was malformed and rejected. Retry with "
                            "arguments that are one compact, valid JSON object (double-quoted keys and "
                            f"strings, no trailing text). Use exact column names: {cols_str}. "
                            "If no tool fits, answer in plain text instead."
                        ),
                    }
                    continue
                return _plain_answer(conversation)
            raise

        assistant_message = completion.choices[0].message
        tool_calls = assistant_message.tool_calls
        if not tool_calls:
            return _clean_assistant_text(assistant_message.content or "")

        tool_rounds += 1
        conversation.append({
            "role": "assistant",
            "content": assistant_message.content if assistant_message.content else None,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in tool_calls
            ],
        })

        for tool_call in tool_calls:
            try:
                output = execute_dataset_tool(
                    tool_call.function.name,
                    tool_call.function.arguments,
                    df,
                    collect_result=tool_results_out,
                    comparison_datasets=comparison_datasets,
                )
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                output = json.dumps({"error": str(exc)}, ensure_ascii=False)
            conversation.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": output,
            })

    final_msgs = _flatten_tool_messages(_trim_conversation(conversation)) + [{
        "role": "user",
        "content": "Using the tool results above, write the final answer now. Do not call any tools.",
    }]
    choice_retried = False
    while True:
        try:
            completion = client.chat.completions.create(
                model=active_model,
                messages=final_msgs,
                **_llm_kwargs(client, active_model, 2048, 0.2),
            )
            break
        except openai.APIStatusError as exc:
            if _is_tool_choice_none_error(exc):
                if not choice_retried:
                    choice_retried = True
                    final_msgs[-1]["content"] += "\n\n" + NO_TOOLS_NOTE
                    try:
                        completion = client.chat.completions.create(
                            model=active_model, messages=final_msgs,
                            **_llm_kwargs(client, active_model, 2048, 0.0),
                        )
                        break
                    except openai.APIStatusError as retry_exc:
                        if _is_tool_choice_none_error(retry_exc) and _switch_to_fallback("tool-choice error"):
                            continue
                        if _is_tool_choice_none_error(retry_exc):
                            return _local_summary()
                        if _is_rate_limit_error(retry_exc) and _switch_to_fallback():
                            continue
                        if isinstance(retry_exc, openai.BadRequestError):
                            return _local_summary()
                        raise
                elif _switch_to_fallback("tool-choice error"):
                    continue
                else:
                    return _local_summary()
            if _is_rate_limit_error(exc) and _switch_to_fallback():
                continue
            if isinstance(exc, openai.BadRequestError):
                return _local_summary()
            raise
    return _clean_assistant_text(completion.choices[0].message.content or "")
