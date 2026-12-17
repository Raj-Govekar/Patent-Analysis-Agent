# Patent Analysis Agent

A Streamlit application for exploring patent spreadsheets with data-analysis tools and an AI chat interface. Upload one or more Excel files, filter records, ask questions, compare selected datasets, inspect the tools behind answers, and export chat reports.

This repository is a portfolio project. It is not an official product or an endorsed service of any employer.

## Features

- Upload and analyze multiple `.xlsx` patent datasets in one session.
- Filter and browse records, then export the working set to Excel or CSV.
- Ask questions in chat; deterministic Python tools calculate dataset facts and the AI writes a concise response from tool results.
- Compare selected files by coverage, common fields, patent identifiers, distributions, and yearly trends.
- Run patent analytics for families and inventions, duplicates, data quality, legal-status evidence, classifications, inventors, citations, owners, and filing trends.
- See the datasets, filters, tools, and supporting records behind chat answers.
- Export completed chat questions and answers as a Markdown report.
- Generate a single chart when the user asks for a visualization.

## Project layout

```text
.
├── patent_analysis_app.py       # Streamlit interface and app workflow
├── tools_agent.py               # Analysis tools, tool schemas, and AI orchestration
├── requirements.txt             # Runtime dependencies
├── requirements-dev.txt         # Runtime and test dependencies
├── .streamlit/
│   └── secrets.toml.example     # Safe template for local API credentials
└── tests/
    └── test_patent_tool_regressions.py
```

Local environments, credentials, uploaded spreadsheets, and user-specific corrections are excluded through `.gitignore`.

## Setup

Requires Python 3.11 or newer.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Create a local Streamlit secrets file from the example and add your provider key:

```powershell
Copy-Item .streamlit\secrets.toml.example .streamlit\secrets.toml
```

Edit `.streamlit/secrets.toml` and replace the placeholder with a valid `GROQ_API_KEY`. The app also accepts `GROQ_API_KEY` as an environment variable. OpenRouter keys are routed to its OpenAI-compatible API endpoint by the app.

Start the application:

```powershell
streamlit run patent_analysis_app.py
```

Upload an Excel workbook in the **Upload** tab, choose the datasets for a chat question in **Questions**, and ask for an analysis in natural language.

## Data and AI handling

Patent files are analyzed by Python tools in the app. The main chat prompt does not contain sample patent rows. Computed tool results are sent to the configured AI provider so it can write an answer; patent text fields are withheld from ordinary tool-result payloads.

Patent text summarization is a separate operation that sends the selected row's title, abstract, claims, and related metadata to the configured AI provider. It is disabled until the user enables the **Allow patent text to be sent to the AI provider for summaries** option in the app. Only use that option with data approved for the selected provider. Uploaded patent files may contain confidential or restricted information; review your organization's data-handling rules before using an online provider.

The app does not verify legal status with a patent office. Legal-status and term outputs are based on fields in the uploaded file and are not legal advice.

## Tests

Install the development dependencies and run the regression suite:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

## License

No license is included. Add a license only after confirming you have the right to publish and license this code.
