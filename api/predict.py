from fastapi import FastAPI
from server import PredictRequest, predict_price

app = FastAPI()


@app.post("/")
@app.post("/{path:path}")
def handler(req: PredictRequest, path: str = ""):
    return predict_price(req)
