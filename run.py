"""Run Market Intelligence on its own: python run.py, then open http://127.0.0.1:5000/market

Without an LLM router the AI narrative and chat are disabled; data, indicators,
backtests, projections, paper trading and Risk Guard work.
"""
import os

from flask import Flask

from market import mount_market

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-only-change-me")
mount_market(app, router=None)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
