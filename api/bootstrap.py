from flask import Flask
from server import get_bootstrap

app = Flask(__name__)


@app.route("/", defaults={"path": ""}, methods=["GET"])
@app.route("/<path:path>", methods=["GET"])
def handler(path):
    return get_bootstrap()
