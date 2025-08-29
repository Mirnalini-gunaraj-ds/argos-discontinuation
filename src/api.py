# src/api.py
# Argos / Nectar360 FastAPI with Argos-themed merch UI and minimal Swagger

from pathlib import Path
from typing import Dict
import io, json, joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ---------- Theme ----------
ARGOS_RED = "#D62828"
ARGOS_RED_DARK = "#A61C1C"

# ---------- Model artifacts ----------
BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH  = BASE_DIR / "models" / "model.pkl"
THRESH_PATH = BASE_DIR / "models" / "threshold.json"

model = joblib.load(MODEL_PATH)
with open(THRESH_PATH, "r") as f:
    THRESHOLD = float(json.load(f)["threshold"])

# Infer columns from the training pipeline
pre = model.named_steps["pre"]
CAT_COLS = list(pre.transformers_[0][2])
NUM_COLS = list(pre.transformers_[1][2])
NEEDED_COLS = CAT_COLS + NUM_COLS

# ---------- FastAPI app (Swagger tuned) ----------
app = FastAPI(
    title="🛒 Argos Product Discontinuation API",
    description=(
        "Business-friendly tool to estimate **discontinuation risk** for the next catalogue refresh. "
        f"Decision threshold: **{THRESHOLD:.2f}** · Model: LightGBM · Team: Nectar360 DS"
    ),
    version="1.0.0",
    swagger_ui_parameters={
        "docExpansion": "none",          # collapse sections
        "defaultModelsExpandDepth": -1,  # hide 'Schemas' panel entirely
        "defaultModelExpandDepth": -1,   # don't expand single-model examples
    },
    redoc_url=None,
)

static_dir = BASE_DIR / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# ---------- Pydantic (for /docs) ----------
class ItemFeatures(BaseModel):
    features: Dict
    class Config:
        json_schema_extra = {
            "example": {
                "features": {
                    "ProductKey": 8108,
                    "HierarchyLevel1": 80445,
                    "HierarchyLevel2": 28611,
                    "Supplier": 13194,
                    "DIorDOM": "DOM",
                    "Status": "RI",
                    "SpringSummer": False,
                    "Seasonal": False,
                    "aw_mean": 40,
                    "aw_std": 5,
                    "fw_mean": 50,
                    "fe_mean": -0.1,
                    "fe_abs": 0.2,
                    "aw_last4": 38,
                    "aw_last8": 39,
                    "aw_slope": -1.2,
                    "SalePriceIncVAT": 29.99
                }
            }
        }

class PredictionResponse(BaseModel):
    product_id: str
    probability: float
    prediction: int
    decision: str
    class Config:
        json_schema_extra = {
            "example": {
                "product_id": "8108",
                "probability": 0.73,
                "prediction": 1,
                "decision": "Discontinue"
            }
        }

# ---------- Helpers ----------
def sanitize_input(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in NEEDED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    X = df[NEEDED_COLS].copy()
    if NUM_COLS:
        X[NUM_COLS] = (
            X[NUM_COLS]
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
        )
    return X

def predict_df(df: pd.DataFrame) -> pd.DataFrame:
    X = sanitize_input(df)
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= THRESHOLD).astype(int)
    out = df.copy()
    out["discontinue_prob"] = proba
    out["decision"] = np.where(pred == 1, "Discontinue", "Restock")
    return out

# ---------- Hidden landing & health (available, not in docs) ----------
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    return f"""<html><head><title>Argos Discontinuation Predictor</title>
    <style>
      :root{{ --argos:{ARGOS_RED}; }}
      body{{font-family:Inter,Arial,sans-serif;background:#f7f7f7;padding:30px;color:#222}}
      .card{{background:#fff;border:1px solid #eee;border-radius:14px;box-shadow:0 2px 10px rgba(0,0,0,.04);padding:20px;max-width:860px;margin:auto}}
      .h{{color:var(--argos);margin:0}}
      a{{color:var(--argos);text-decoration:none}} a:hover{{text-decoration:underline}}
      .pill{{display:inline-block;background:var(--argos);color:#fff;padding:4px 10px;border-radius:999px;font-size:12px;margin-left:8px}}
      ul{{line-height:1.9}}
    </style></head><body>
      <div class="card">
        <h2 class="h">Argos Discontinuation Predictor <span class="pill">Nectar360</span></h2>
        <p>Estimate <b>discontinuation risk</b> for the next catalogue refresh.<br>
           Decision threshold: <b>{THRESHOLD:.2f}</b> · Model: LightGBM</p>
        <ul>
          <li><a href="/ui">Open Merchandiser UI</a></li>
          <li><a href="/docs">Developer API docs</a></li>
        </ul>
      </div>
    </body></html>"""

@app.get("/health", include_in_schema=False)
def health():
    return {"status": "ok", "threshold": THRESHOLD, "model_loaded": True}

# ---------- Merchandiser UI (Argos red theme) ----------
@app.get("/ui", response_class=HTMLResponse, include_in_schema=False)
def ui():
    # NOTE: plain triple-quoted string so JS template literals ${...} work.
    return """
    <html>
    <head>
      <title>Argos Merch Tool</title>
      <style>
        :root{ --argos:#D62828; --argos-dark:#A61C1C; }
        body{
            font-family:Inter,Arial,sans-serif;
            background:var(--argos);
            margin:0;padding:22px;
            color:#fff
        }
        .wrap{max-width:900px;margin:auto}
        .card{
            background:var(--argos);
            border:2px solid #fff;
            border-radius:14px;
            box-shadow:0 2px 10px rgba(0,0,0,.25);
            padding:18px;
            color:#fff
        }
        .grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
        label{font-size:12px;color:#fff}
        input,select{
            width:100%;padding:10px;
            border:1px solid #fff;
            border-radius:10px;
            background:var(--argos-dark);
            color:#fff
        }
        input::placeholder{color:#f5cfcf}
        .btn{
            margin-top:14px;
            background:#fff;
            color:var(--argos);
            border:none;
            padding:10px 16px;
            border-radius:10px;
            cursor:pointer;
            font-weight:600
        }
        .btn:hover{filter:brightness(.95)}
        details{margin-top:10px}
        summary{cursor:pointer;color:#fff}
        .result{
            margin-top:16px;
            padding:16px;
            border-radius:12px;
            display:none;
            font-weight:600;
            text-align:center
        }
        .ok{background:#2ecc71;color:#fff}
        .risk{background:#e74c3c;color:#fff}
        .title{color:#fff;margin:0 0 12px 0}
        .hint{font-size:12px;color:#f8dcdc;margin-bottom:10px}
      </style>
    </head>
    <body>
      <div class="wrap">
        <h1 class="title">🛒 Argos Product Discontinuation Tool</h1>
        <div class="card">
          <p class="hint">Fill the essentials. Advanced features are prefilled.</p>
          <div class="grid">
            <div><label>ProductKey</label><input id="ProductKey" value="8108"></div>
            <div><label>Status</label><select id="Status"><option>RI</option><option>RO</option></select></div>
            <div><label>Sale price inc VAT</label><input id="SalePriceIncVAT" value="29.99"></div>
            <div><label>Avg weekly sales</label><input id="aw_mean" value="40"></div>
            <div><label>Sales variability (std)</label><input id="aw_std" value="5"></div>
            <div><label>Last 4 weeks average</label><input id="aw_last4" value="38"></div>
          </div>

          <details>
            <summary>Advanced inputs (auto-filled)</summary>
            <div class="grid" style="margin-top:10px">
              <div><label>HierarchyLevel1</label><input id="HierarchyLevel1" value="80445"></div>
              <div><label>HierarchyLevel2</label><input id="HierarchyLevel2" value="28611"></div>
              <div><label>Supplier</label><input id="Supplier" value="13194"></div>
              <div><label>DIorDOM</label><select id="DIorDOM"><option>DOM</option><option>DI</option></select></div>
              <div><label>SpringSummer</label><select id="SpringSummer"><option>false</option><option>true</option></select></div>
              <div><label>Seasonal</label><select id="Seasonal"><option>false</option><option>true</option></select></div>
              <div><label>Forecast mean (fw_mean)</label><input id="fw_mean" value="50"></div>
              <div><label>Forecast error mean (fe_mean)</label><input id="fe_mean" value="-0.1"></div>
              <div><label>Forecast error abs (fe_abs)</label><input id="fe_abs" value="0.2"></div>
              <div><label>Last 8 weeks average</label><input id="aw_last8" value="39"></div>
              <div><label>Demand slope</label><input id="aw_slope" value="-1.2"></div>
            </div>
          </details>

          <button class="btn" onclick="go()">Predict</button>
          <div id="res" class="result"></div>
        </div>
      </div>

      <script>
        async function go(){
          const f = (id)=>document.getElementById(id).value;
          const payload = {
            features: {
              ProductKey: f("ProductKey"),
              Status: f("Status"),
              SalePriceIncVAT: +f("SalePriceIncVAT"),
              aw_mean: +f("aw_mean"),
              aw_std: +f("aw_std"),
              aw_last4: +f("aw_last4"),
              HierarchyLevel1: +f("HierarchyLevel1"),
              HierarchyLevel2: +f("HierarchyLevel2"),
              Supplier: +f("Supplier"),
              DIorDOM: f("DIorDOM"),
              SpringSummer: (f("SpringSummer")==="true"),
              Seasonal: (f("Seasonal")==="true"),
              fw_mean: +f("fw_mean"),
              fe_mean: +f("fe_mean"),
              fe_abs: +f("fe_abs"),
              aw_last8: +f("aw_last8"),
              aw_slope: +f("aw_slope")
            }
          };

          const r = await fetch('/predict', {
            method:'POST', headers:{'Content-Type':'application/json'},
            body: JSON.stringify(payload)
          });
          const j = await r.json();
          const box = document.getElementById('res');
          box.style.display='block';
          const pct = (j.probability*100).toFixed(1)+'%';
          if(j.decision==='Discontinue'){
            box.className='result risk';
            box.innerHTML = `<b>Decision:</b> Discontinue · <b>Probability:</b> ${pct}`;
          } else {
            box.className='result ok';
            box.innerHTML = `<b>Decision:</b> Restock · <b>Probability:</b> ${pct}`;
          }
        }
      </script>
    </body>
    </html>
    """

# ---------- API: the only thing visible in Swagger ----------
@app.post("/predict", response_model=PredictionResponse,
          summary="Predict product discontinuation (API)")
def predict(item: ItemFeatures):
    raw = pd.DataFrame([item.features])
    out = predict_df(raw)
    prob = float(out["discontinue_prob"].iloc[0])
    decision = str(out["decision"].iloc[0])
    pred = 1 if decision == "Discontinue" else 0
    product_id = str(item.features.get("ProductKey", "unknown"))
    return {"product_id": product_id, "probability": prob, "prediction": pred, "decision": decision}

# ---------- Batch upload (available, hidden from docs) ----------
@app.post("/batch", include_in_schema=False,
          summary="Upload CSV/XLSX and download predictions as CSV",
          description="Columns must include the standard feature set. Download a template from /template.")
async def batch(file: UploadFile = File(...)):
    name = (file.filename or "").lower()
    try:
        if name.endswith(".csv"):
            df = pd.read_csv(file.file)
        elif name.endswith(".xlsx") or name.endswith(".xls"):
            df = pd.read_excel(file.file)
        else:
            raise HTTPException(status_code=400, detail="Upload .csv or .xlsx")
        out = predict_df(df)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    buf = io.StringIO()
    out.to_csv(buf, index=False)
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="predictions.csv"'}
    )

@app.get("/template", include_in_schema=False,
         summary="Download CSV template with required columns")
def template():
    cols = ["ProductKey"] + NEEDED_COLS
    df = pd.DataFrame(columns=cols)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="template.csv"'}
    )
