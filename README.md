# Road Risk Explorer

An interactive dashboard for exploring UK police-recorded road accidents from 2017–2020. It uses the supplied SQLite database in read-only mode and provides filters, a map, and summaries of recorded accidents by year, month, hour, severity, and selected conditions.

The app also includes a retrieval augmented generation (RAG) data guide. It retrieves relevant passages from a small, cited knowledge base, combines them with the current dashboard summary, and generates an answer with open models served through Hugging Face Inference Providers.

## Run locally

Python 3.10 or newer is recommended.

```bash
cd dev/road-risk-explorer
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Create a project `.env` file with a fine-grained Hugging Face token:

```dotenv
HF_TOKEN=your_hugging_face_token
```

The app also accepts `HUGGINGFACEHUB_API_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, or `HUGGINGFACE_API_KEY`. The token needs permission to make calls to Inference Providers. The `.env` file is excluded from Git.

By default, the app looks for `accident_data_v1.0.0_2023.db` in the parent `Documents` folder. To use another copy:

```bash
ACCIDENT_DB_PATH=/path/to/accident_data_v1.0.0_2023.db streamlit run app.py
```

The RAG assistant uses [`Qwen/Qwen3-Embedding-8B`](https://huggingface.co/Qwen/Qwen3-Embedding-8B) for retrieval and [`Qwen/Qwen3-14B`](https://huggingface.co/Qwen/Qwen3-14B) for answer generation through OpenRouter on Hugging Face Inference Providers. Both model cards list Apache 2.0 licensing. The vector index is stored in `.cache/` and rebuilt when the knowledge base changes. The app sends the question and aggregate dashboard context to Hugging Face for inference; it does not send individual accident records. Provider access requires available Inference Providers credits and may incur charges.

## What it shows

- Accident locations, with filters for year, recorded severity, area type, and speed limit
- Year, month, and hour patterns
- The recorded share of serious or fatal accidents by light condition
- A locally run, cited assistant for STATS19 definitions, project methodology, and the active dashboard summary

Map points are capped at 30,000 for responsiveness. Aggregate figures use every matching row.

## Interpretation

These are police-recorded personal injury accidents, not all road incidents. Accident counts are not adjusted for traffic volume, distance travelled, or population, so they should not be interpreted as a complete measure of road risk. Condition comparisons are descriptive and do not establish cause. This extract ends in 2020, and that year's unusual travel patterns affect comparisons.

The database is intentionally not included in this project or copied by the app. Keep it local and set `ACCIDENT_DB_PATH` if it is stored elsewhere.

## Data source

UK Department for Transport, [Road Safety Open Data](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data). The data records personal injury road accidents reported to and recorded by police under STATS19.
