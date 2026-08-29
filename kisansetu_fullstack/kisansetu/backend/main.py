import os
import sys
import json
from datetime import date
from typing import Optional, List

from fastapi import FastAPI, Depends, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.database import get_db, init_db, SessionLocal, Crop, Market, PriceRecord, ForecastLog
from backend.schemas import CropOut, MarketOut, HistoryPoint, ForecastRequest, ForecastResponse
from backend.services.forecast import compute_forecast

app = FastAPI(title="KisanSetu API", version="1.0.0",
              description="AI-based crop price forecasting & market intelligence for SIH26132.")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")


@app.on_event("startup")
def on_startup():
    init_db()
    db = SessionLocal()
    try:
        if db.query(Crop).count() == 0:
            print("Database empty. Auto-seeding database...")
            import data.seed as seed_module
            seed_module.main()
    finally:
        db.close()

    model_path = os.path.join(os.path.dirname(__file__), "..", "ml", "artifacts", "median_model.joblib")
    if not os.path.exists(model_path):
        print("ML model artifacts missing. Auto-training models...")
        import ml.train as train_module
        train_module.main()



@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/crops", response_model=List[CropOut])
def get_crops(db: Session = Depends(get_db)):
    return db.query(Crop).order_by(Crop.name).all()


@app.get("/api/markets", response_model=List[MarketOut])
def get_markets(crop: Optional[str] = Query(None, description="Crop name to filter markets that have data for it"),
                 db: Session = Depends(get_db)):
    q = db.query(Market)
    if crop:
        crop_obj = db.query(Crop).filter(Crop.name == crop).first()
        if not crop_obj:
            raise HTTPException(status_code=404, detail=f"Unknown crop: {crop}")
        market_ids = {p.market_id for p in db.query(PriceRecord.market_id)
                      .filter(PriceRecord.crop_id == crop_obj.id).distinct()}
        q = q.filter(Market.id.in_(market_ids))
    return q.order_by(Market.name).all()


@app.get("/api/history", response_model=List[HistoryPoint])
def get_history(crop_id: int, market_id: int,
                 from_date: Optional[date] = None, to_date: Optional[date] = None,
                 db: Session = Depends(get_db)):
    q = db.query(PriceRecord).filter(
        PriceRecord.crop_id == crop_id, PriceRecord.market_id == market_id
    )
    if from_date:
        q = q.filter(PriceRecord.date >= from_date)
    if to_date:
        q = q.filter(PriceRecord.date <= to_date)
    rows = q.order_by(PriceRecord.date).all()
    if not rows:
        raise HTTPException(status_code=404, detail="No history found for this crop/market combination.")
    return [
        HistoryPoint(date=r.date, modal_price=r.modal_price, min_price=r.min_price,
                     max_price=r.max_price, arrivals_qty=r.arrivals_qty)
        for r in rows
    ]


@app.post("/api/forecast", response_model=ForecastResponse)
def post_forecast(req: ForecastRequest, db: Session = Depends(get_db)):
    crop_obj = db.query(Crop).filter(Crop.id == req.crop_id).first()
    market_obj = db.query(Market).filter(Market.id == req.market_id).first()
    if not crop_obj or not market_obj:
        raise HTTPException(status_code=404, detail="Unknown crop_id or market_id.")

    try:
        result = compute_forecast(req.crop_id, req.market_id, req.target_date)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    resolved_target_date = result["target_date"]

    log = ForecastLog(
        crop_id=req.crop_id, market_id=req.market_id,
        target_date=resolved_target_date,
        predicted_min=result["predicted_min"], predicted_max=result["predicted_max"],
        confidence=result["confidence"], risk_level=result["risk_level"],
        drivers_json=json.dumps(result["drivers"]),
    )
    db.add(log)
    db.commit()

    return ForecastResponse(
        crop=crop_obj.name, market=market_obj.name,
        target_date=resolved_target_date,
        predicted_min=result["predicted_min"], predicted_max=result["predicted_max"],
        predicted_median=result["predicted_median"], confidence=result["confidence"],
        risk_level=result["risk_level"], drivers=result["drivers"],
        advisory=result["advisory"], model_metrics=result["model_metrics"],
    )


@app.get("/api/recent_forecasts")
def get_recent_forecasts(limit: int = 5, db: Session = Depends(get_db)):
    logs = db.query(ForecastLog).order_by(ForecastLog.id.desc()).limit(limit).all()
    results = []
    for l in logs:
        crop = db.query(Crop).filter(Crop.id == l.crop_id).first()
        market = db.query(Market).filter(Market.id == l.market_id).first()
        results.append({
            "id": l.id,
            "crop": crop.name if crop else "Unknown",
            "market": market.name if market else "Unknown",
            "target_date": l.target_date,
            "predicted_min": l.predicted_min,
            "predicted_max": l.predicted_max,
            "confidence": l.confidence,
            "risk_level": l.risk_level,
        })
    return results


# --- Serve the simple frontend ---
app.mount("/static", StaticFiles(directory=os.path.join(FRONTEND_DIR, "static")), name="static")


@app.get("/")
def serve_index():
    return FileResponse(os.path.join(FRONTEND_DIR, "templates", "index.html"))
