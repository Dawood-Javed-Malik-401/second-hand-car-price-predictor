from flask import Flask
from server import predict_price

app = Flask(__name__)


@app.route("/", defaults={"path": ""}, methods=["POST"])
@app.route("/<path:path>", methods=["POST"])
def handler(path):
    return predict_price()
