from flask import Flask, request, Response 
import requests
import hmac
import hashlib
import logging
import os

app = Flask(__name__)

SERVER_ADDRESS = "https://127.0.0.1:5001"
used_nonces = set()  # Para evitar reuse de nonces

USER_CREDENTIALS = {
    "client_1": "password1",
    "client_2": "password1"
}

@app.route("/<path:endpoint>", methods=["GET", "POST"])
def forward_request(endpoint):
    if endpoint.startswith("proxy/"):
        endpoint = endpoint[len("proxy/"):]

    method = request.method
    url = f"{SERVER_ADDRESS}/{endpoint}"
    
    if method == "POST":
        payload = request.get_json(force=True, silent=True) or {}
    else:
        payload = request.args.to_dict()

    cid   = payload.get("client_id")
    nonce = payload.get("nonce")
    mac   = payload.get("nonce_hmac")
    if not cid or not nonce or not mac:
        return {"status": "error", "message": "Faltan credenciales"}, 401
    if nonce in used_nonces:
        return {"status": "error", "message": "Nonce reutilizado"}, 401
    pwd = USER_CREDENTIALS.get(cid)
    if not pwd:
        return {"status": "error", "message": "Cliente no registrado"}, 401
    expected = hmac.new(pwd.encode(), nonce.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, mac):
        return {"status": "error", "message": "HMAC inválido"}, 401
    used_nonces.add(nonce)

    logging.debug(f"Proxy → {method} {url} Payload: {payload}")

    try:
        if method == "POST":
            real = requests.post(url, json=payload, timeout=30)
        else:
            real = requests.get(url, params=payload, timeout=30)

        logging.debug(f"Servidor → {real.status_code} {real.text[:200]}…")

        return Response(
            real.content,
            status=real.status_code,
            content_type=real.headers.get("Content-Type", "application/json")
        )

    except requests.Timeout:
        return {"status": "error", "message": "Timeout al conectar al servidor real"}, 504
    except requests.ConnectionError:
        return {"status": "error", "message": "No se pudo conectar al servidor real"}, 502
    except Exception as e:
        logging.exception("Error interno del proxy")
        return {"status": "error", "message": f"Proxy exception: {e}"}, 500


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))  # Ruta absoluta del directorio del script

    cert_path = os.path.join(base_dir, "cert.pem")
    key_path = os.path.join(base_dir, "cert.key")

    app.run(debug=True, port=5000, ssl_context=(cert_path, key_path))

