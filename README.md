# Road Risk Explorer

An interactive dashboard for exploring UK police-recorded road accidents from 2017–2020. It uses the supplied SQLite database in read-only mode and provides filters, a map, and summaries of recorded accidents by year, month, hour, severity, and selected conditions.

The app also includes a retrieval augmented generation (RAG) data guide. It retrieves relevant passages from a small, cited knowledge base, combines them with the current dashboard summary, and uses NVIDIA NIM as the primary inference provider, with Hugging Face Inference Providers as a fallback.

## Run locally

Python 3.10 or newer is recommended.

```bash
cd dev/road-risk-explorer
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Run the automated tests with:

```bash
pip install -r requirements-dev.txt
pytest
```

Create a project `.env` file with your NVIDIA NIM key and, optionally, a Hugging Face token for fallback inference:

```dotenv
NVIDIA_NVIM=your_nvidia_api_key
HF_TOKEN=your_hugging_face_token
```

The app accepts `NVIDIA_NVIM`, `NVIDIA_API_KEY`, or `NVIDIA_NIM_API_KEY` for NVIDIA; it accepts `HUGGINGFACEHUB_API_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, or `HUGGINGFACE_API_KEY` for Hugging Face. NVIDIA is tried first for chat answers and vector embeddings. If NVIDIA fails, the app tries Hugging Face. If both embedding services are unavailable, retrieval falls back to local keyword matching. Keep these keys in `.env` or Streamlit secrets; `.env` is excluded from Git.

By default, the app looks for `accident_data_v1.0.0_2023.db` in the parent `Documents` folder. To use another copy:

```bash
ACCIDENT_DB_PATH=/path/to/accident_data_v1.0.0_2023.db streamlit run app.py
```

## Private object-storage database

For an online deployment, the app can download the SQLite file from a private AWS S3 bucket or S3-compatible object store into its local `.cache/` directory at startup. The database stays out of GitHub. The app uses the local cache for SQLite queries, so it does not need a network connection for each query.

Create a private bucket and configure these values in your local `.env` file for uploading (the file is ignored by Git):

```dotenv
ACCIDENT_S3_BUCKET=your-private-bucket
ACCIDENT_S3_KEY=road-risk-explorer/accident_data_v1.0.0_2023.db
AWS_DEFAULT_REGION=eu-west-2
AWS_ACCESS_KEY_ID=your-access-key
AWS_SECRET_ACCESS_KEY=your-secret-key
# Optional for S3-compatible services; omit when using AWS S3.
ACCIDENT_S3_ENDPOINT_URL=https://your-object-storage-endpoint
```

Use credentials with permission to upload the object, then run:

```bash
python upload_database.py /path/to/accident_data_v1.0.0_2023.db
```

In the hosted app's Streamlit secrets, set `ACCIDENT_S3_BUCKET`, `ACCIDENT_S3_KEY`, `AWS_DEFAULT_REGION`, `AWS_ACCESS_KEY_ID`, and `AWS_SECRET_ACCESS_KEY` (plus `ACCIDENT_S3_ENDPOINT_URL` for a compatible service). Use a separate credential with read-only access to this object for the app. When both S3 settings are present and `ACCIDENT_DB_PATH` is not set, the app downloads the private object and replaces its local cache atomically on process startup. Keep the bucket private; never commit access keys or the database to GitHub.

To keep using a local database while S3 settings are present, set `ACCIDENT_DB_PATH` to that local file; the explicit path takes priority.

By default, the RAG assistant uses NVIDIA's [`nemotron-3.5-embed-8b`](https://build.nvidia.com/nvidia/nemotron-3_5-embed-8b/apireference) model for retrieval and [`nemotron-3-nano-30b-a3b`](https://build.nvidia.com/nvidia/nemotron-3-nano-30b-a3b?nim=hosted&section=deploy) for answer generation. Override these with `NVIDIA_EMBEDDING_MODEL` and `NVIDIA_TEXT_MODEL`. The vector index is stored in `.cache/` and rebuilt when the knowledge base or embedding model changes. Questions, retrieved passages, and aggregate dashboard context are sent to the provider that answers; individual accident records are not sent. NVIDIA lists these hosted endpoints in its API catalog; endpoint access and rate limits may vary.

## What it shows

- Accident locations, with filters for year, recorded severity, area type, and speed limit
- Year, month, and hour patterns
- The recorded share of serious or fatal accidents by light condition
- A locally run, cited assistant for STATS19 definitions, project methodology, and the active dashboard summary

Map points are capped at 30,000 for responsiveness. Aggregate figures use every matching row.

## Interpretation

These are police-recorded personal injury accidents, not all road incidents. Accident counts are not adjusted for traffic volume, distance travelled, or population, so they should not be interpreted as a complete measure of road risk. Condition comparisons are descriptive and do not establish cause. This extract ends in 2020, and that year's unusual travel patterns affect comparisons.

The database is intentionally not included in this project or committed to GitHub. For a hosted deployment, the app can retrieve it from private object storage; local development can use `ACCIDENT_DB_PATH`.

## Data source

UK Department for Transport, [Road Safety Open Data](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data). The data records personal injury road accidents reported to and recorded by police under STATS19.
