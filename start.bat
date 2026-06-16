@echo off
echo Starting Production RAG Evaluation Platform...
echo.

if not exist .venv (
    echo Creating virtual environment...
    python -m venv .venv
)

call .venv\Scripts\activate
pip install -r requirements.txt -q

echo.
echo [1/3] Ingesting documents and running evaluation...
python scripts/run_eval.py --ingest --retriever hybrid

echo.
echo [2/3] Starting API server on http://localhost:8000
start "RAG API" cmd /k "call .venv\Scripts\activate && uvicorn src.api.main:app --host 0.0.0.0 --port 8000"

echo.
echo [3/3] Starting dashboard on http://localhost:8502
start "RAG Dashboard" cmd /k "call .venv\Scripts\activate && streamlit run dashboard/app.py --server.port 8502"

echo.
echo Platform is running!
echo   API:       http://localhost:8000/docs
echo   Dashboard: http://localhost:8502
