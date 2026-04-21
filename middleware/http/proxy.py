from flask import Flask, request, Response
import requests
import hmac
import hashlib
import os
import logging

app = Flask(__name__)


# URL del servidor real
SERVER_ADDRESS = "http://127.0.0.1:5001"
used_nonces = set()  # Para evitar reuse de nonces

# Credenciales de cada cliente
USER_CREDENTIALS = {
    "client_1": "password1",
    "client_2": "password1"
}

@app.route("/<path:endpoint>", methods=["GET", "POST"])
def forward_request(endpoint):
    # Si el cliente mandó "proxy/ready", lo normalizamos a "ready"
    if endpoint.startswith("proxy/"):
        endpoint = endpoint[len("proxy/"):]

    method = request.method
    url = f"{SERVER_ADDRESS}/{endpoint}"
    
    # Extraer payload JSON o args
    if method == "POST":
        payload = request.get_json(force=True, silent=True) or {}
    else:
        payload = request.args.to_dict()

    # Autenticación HMAC + nonce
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

        # Devolvemos **exactamente** lo que venga del servidor real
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
    app.run(debug=True, port=5000)

