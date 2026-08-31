"""
IPL Predict AI - Application Entrypoint.
Trains ML models if not yet generated, finds an open port, and starts the FastAPI/Uvicorn server.
"""

import os
import sys
import socket
import uvicorn

MODELS_DIR = os.path.join(os.path.dirname(__file__), "backend", "ml", "saved_models")
SCORE_MODEL = os.path.join(MODELS_DIR, "score_model.joblib")


def check_and_train_models():
    if not os.path.exists(SCORE_MODEL):
        print("[*] Models not found. Training ML models on IPL dataset...")
        from backend.ml.train_models import build_and_save_all_models
        build_and_save_all_models()
    else:
        print("[+] ML Models loaded and verified.")


def find_available_port(start_port: int = 8888, max_attempts: int = 20) -> int:
    for port in range(start_port, start_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return start_port


if __name__ == "__main__":
    check_and_train_models()
    port = find_available_port(8888)
    
    print("=" * 65)
    print("  🏏 IPL PREDICT AI - MACHINE LEARNING MATCH ENGINE")
    print(f"  🌐 Dashboard running at: http://127.0.0.1:{port}")
    print(f"  📑 API Docs available at: http://127.0.0.1:{port}/docs")
    print("=" * 65)
    
    uvicorn.run("backend.main:app", host="127.0.0.1", port=port, reload=False)
