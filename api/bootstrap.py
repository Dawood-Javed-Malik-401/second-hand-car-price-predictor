from fastapi import FastAPI
from server import get_bootstrap

app = FastAPI()


@app.get("/")
@app.get("/{path:path}")
def handler(path: str = ""):
    return get_bootstrap()
