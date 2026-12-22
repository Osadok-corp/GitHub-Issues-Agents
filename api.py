from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from main_pipeline import analyze_issue_url
from swebench_lite import analyze_swebench_issue

app = FastAPI(title="GitHub Issue Analyzer")


class AnalyzeRequest(BaseModel):
    issue_url: str
    ref: str | None = None


class SweBenchRequest(BaseModel):
    instance_id: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
def analyze(request: AnalyzeRequest):
    try:
        return analyze_issue_url(request.issue_url, request.ref)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=502, detail=str(error))


@app.post("/analyze/swe-bench-lite")
def analyze_swebench(request: SweBenchRequest):
    try:
        return analyze_swebench_issue(request.instance_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
