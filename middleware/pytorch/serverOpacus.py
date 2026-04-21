import os
import time
import threading
import base64
import hashlib
import hmac
import math
import secrets
from typing import Dict, List
from dotenv import load_dotenv
from importlib import import_module
from flask import Flask, request, jsonify
from cryptography.fernet import Fernet
import numpy as np

# ----------------------------
# Carga de configuración
# ----------------------------
env_path = os.path.join(os.getcwd(), 'middleware', '.env')
load_dotenv(env_path)

# Clave de cifrado
KEY = os.getenv("KEY")
if KEY is None:
    raise ValueError("Error: KEY no encontrada en .env")
KEY = KEY.encode()
cipher = Fernet(KEY)

# Parámetros globales desde .env
EXPECTED_CLIENTS = int(os.getenv("EXPECTED_CLIENTS", "2"))
NUM_ROUNDS       = int(os.getenv("NUM_ROUNDS", "10"))
ROUND_TIMEOUT    = int(os.getenv("ROUND_TIMEOUT", "30"))
AGG_TYPE         = os.getenv("AGG_TYPE", "SimpleAvgAggregator")

# MODO DE ENCRIPTACIÓN
ENCRYPTION_MODE = os.getenv("ENCRYPTION_MODE", "dp").lower()
if ENCRYPTION_MODE not in {"simple", "dp"}:
    raise ValueError("ENCRYPTION_MODE debe ser 'simple' o 'dp'")

# Parámetros DP en servidor
dp_epsilon   = float(os.getenv("DP_EPSILON", "200.0"))
dp_delta     = float(os.getenv("DP_DELTA", "1e-5"))
dp_clip_norm = float(os.getenv("DP_CLIP_NORM", "2.0"))
dp_mechanism = os.getenv("DP_MECHANISM", "gaussian").lower()
if dp_mechanism not in {"gaussian", "laplace"}:
    raise ValueError("DP_MECHANISM debe ser 'gaussian' o 'laplace'")

# Credenciales dinámicas desde CLIENT_IDS y CLIENT_<ID>_PWD
raw_ids = os.getenv("CLIENT_IDS", "")
client_ids = [cid.strip() for cid in raw_ids.split(",") if cid.strip()]
if not client_ids:
    raise ValueError("CLIENT_IDS no definido o vacío en .env")
USER_CREDENTIALS = {}
for cid in client_ids:
    pwd = os.getenv(f"{cid.upper()}_PWD")
    if not pwd:
        raise ValueError(f"Falta variable {cid.upper()}_PWD en .env")
    USER_CREDENTIALS[cid] = pwd

# ----------------------------
# Flask y sincronización
# ----------------------------
app       = Flask(__name__)
lock      = threading.Lock()
condition = threading.Condition(lock)

# Estado global
ready_clients      = set()
received_fragments = {}  # { round: { client_id: [frags...] } }
rounds_weights     = {}  # { round: { client_id: weights_list } }
aggregated_rounds  = {}  # { round: agg_weights }
client_last_round  = {}  # { client_id: last_round_received }
used_nonces        = set()
reset_triggered    = False

# ----------------------------
# Dinámico import de agregador
# ----------------------------
try:
    agg_module = import_module(AGG_TYPE)
    Aggregator = getattr(agg_module, "Aggregator")
    aggregator = Aggregator()
except Exception:
    # fallback: promedio simple layer-wise
    def aggregate_weights(weights_list):
        return [np.mean([w[i] for w in weights_list], axis=0)
                for i in range(len(weights_list[0]))]
    aggregator = type('Aggregator', (), {'aggregate': staticmethod(aggregate_weights)})()

# ----------------------------
# Helpers cifrado y fragmentos
# ----------------------------
def encrypt_weights(weights: List[np.ndarray]) -> dict:
    shapes, raw = [], b""
    for w in weights:
        arr = np.asarray(w, dtype=np.float32)
        shapes.append(list(arr.shape))
        raw += arr.tobytes()
    token = cipher.encrypt(raw)
    return {"shapes": shapes, "data": base64.b64encode(token).decode()}


def decrypt_weights(enc: dict) -> List[np.ndarray]:
    shapes = enc["shapes"]
    token  = base64.b64decode(enc["data"])
    raw    = cipher.decrypt(token)
    arrays, offset = [], 0
    for shape in shapes:
        size = int(np.prod(shape)) * np.dtype(np.float32).itemsize
        arr  = np.frombuffer(raw[offset:offset+size], dtype=np.float32).reshape(shape)
        arrays.append(arr)
        offset += size
    return arrays


def reassemble_fragments(fragments: List[dict]) -> dict:
    """
    Reconstruye el payload base64 de los fragmentos.
    Los fragmentos recibidos son trozos de la cadena base64 completa que
    representa el token cifrado. Solo hay que concatenarlos en orden.
    Devuelve un dict {"shapes": shapes, "data": full_base64_string}.
    """
    frags = sorted(fragments, key=lambda f: int(f["number_fragment"]))
    # concatenar las cadenas de fragmento en el orden correcto
    data_b64 = "".join(f["fragment"] for f in frags)
    shapes = frags[0].get("shapes")
    return {"shapes": shapes, "data": data_b64}


def server_dp_aggregate(client_weights_dict: Dict[str, List[np.ndarray]],
                        dp_clip_norm: float,
                        dp_epsilon: float,
                        dp_delta: float,
                        dp_mechanism: str) -> List[np.ndarray]:
    """
    Agregación con DP en servidor:
     - clip cliente por norma L2 (concatenado)
     - media de vectores clippeados
     - añadir ruido calibrado para la media
    """
    client_ids_local = list(client_weights_dict.keys())
    n_clients = len(client_ids_local)
    if n_clients == 0:
        raise ValueError("No hay clientes para agregar")

    shapes = [list(a.shape) for a in client_weights_dict[client_ids_local[0]]]

    client_vecs = []
    norms = []
    for cid in client_ids_local:
        arrays = client_weights_dict[cid]
        flat = np.concatenate([a.flatten().astype(np.float32) for a in arrays])
        norm = np.linalg.norm(flat, ord=2)
        norms.append(norm)
        if norm > dp_clip_norm:
            flat = flat * (dp_clip_norm / norm)
        client_vecs.append(flat)

    print(f"[SERVER][DP] clients={n_clients}, client_norms min/median/max = {min(norms):.6f}/{np.median(norms):.6f}/{max(norms):.6f}")

    mean_vec = np.mean(np.stack(client_vecs, axis=0), axis=0)
    sens = dp_clip_norm / float(n_clients)

    if dp_mechanism == "gaussian":
        sigma = sens * math.sqrt(2 * math.log(1.25 / dp_delta)) / dp_epsilon
        noise = np.random.normal(loc=0.0, scale=sigma, size=mean_vec.shape).astype(np.float32)
        print(f"[SERVER][DP] gaussian sigma={sigma:.6f} (sens={sens:.6f})")
    else:
        b = sens / dp_epsilon
        noise = np.random.laplace(loc=0.0, scale=b, size=mean_vec.shape).astype(np.float32)
        print(f"[SERVER][DP] laplace b={b:.6f} (sens={sens:.6f})")

    noisy = (mean_vec + noise).astype(np.float32)

    arrays = []
    offset = 0
    for shape in shapes:
        size = int(np.prod(shape))
        arr = noisy[offset:offset+size].reshape(shape).astype(np.float32)
        arrays.append(arr)
        offset += size

    try:
        print(f"[SERVER][DP] mean_vec mean={np.mean(mean_vec):.6f}, std={np.std(mean_vec):.6f}")
        print(f"[SERVER][DP] noise mean={np.mean(noise):.6f}, std={np.std(noise):.6f}")
        print(f"[SERVER][DP] noisy mean={np.mean(noisy):.6f}, std={np.std(noisy):.6f}")
    except Exception:
        pass

    return arrays

# ----------------------------
# Aplica DP al agregado (opcional, función auxiliar)
# ----------------------------
def apply_dp(weights: List[np.ndarray]) -> List[np.ndarray]:
    dp_weights = []
    sigma = None
    if dp_mechanism == "gaussian":
        sigma = dp_clip_norm * math.sqrt(2 * math.log(1.25 / dp_delta)) / dp_epsilon
    for w in weights:
        flat = w.flatten().astype(np.float32)
        norm = np.linalg.norm(flat, ord=2)
        if norm > dp_clip_norm:
            flat = flat * (dp_clip_norm / norm)
        if dp_mechanism == "gaussian":
            noise = np.random.normal(loc=0.0, scale=sigma, size=flat.shape)
        else:
            b = dp_clip_norm / dp_epsilon
            noise = np.random.laplace(loc=0.0, scale=b, size=flat.shape)
        noisy = flat + noise
        dp_weights.append(noisy.reshape(w.shape).astype(np.float32))
    return dp_weights

# ----------------------------
# Autenticación HMAC/nonce
# ----------------------------
def validate_auth(data: dict):
    cid    = data.get("client_id")
    ph     = data.get("password_hash")
    nonce  = data.get("nonce")
    mac    = data.get("nonce_hmac")
    print(f"validate_auth: cid={cid}, nonce={str(nonce)[:8]}..., received_hmac={str(mac)[:8]}...")
    if not all([cid, ph, nonce, mac]):
        print("validate_auth => FALLO: faltan campos de autenticación")
        return False, "Faltan credenciales"
    if cid not in USER_CREDENTIALS:
        print(f"validate_auth => FALLO: cliente {cid} no registrado")
        return False, "Cliente no registrado"
    pwd = USER_CREDENTIALS[cid]
    if ph != hashlib.sha256(pwd.encode()).hexdigest():
        print(f"validate_auth => FALLO: password_hash incorrecto para {cid}")
        return False, "Hash de contraseña incorrecto"
    if hmac.new(pwd.encode(), nonce.encode(), hashlib.sha256).hexdigest() != mac:
        print(f"validate_auth => FALLO: HMAC inválido para {cid}")
        return False, "HMAC de nonce inválido"
    # proteger used_nonces con lock
    with lock:
        if nonce in used_nonces:
            print(f"validate_auth => FALLO: nonce reutilizado: {nonce}")
            return False, "Nonce reutilizado"
        used_nonces.add(nonce)
    print(f"validate_auth => OK para {cid}")
    return True, "OK"


# ----------------------------
# Reset y schedule
# ----------------------------
def reset_state():
    global ready_clients, received_fragments, rounds_weights, aggregated_rounds, client_last_round, used_nonces, reset_triggered
    with lock:
        ready_clients.clear()
        received_fragments.clear()
        rounds_weights.clear()
        aggregated_rounds.clear()
        client_last_round.clear()
        used_nonces.clear()
        reset_triggered = False
    print("[SERVER] Estado reiniciado.")


def schedule_reset(delay=5):
    global reset_triggered
    if not reset_triggered:
        reset_triggered = True
        threading.Thread(target=lambda: (time.sleep(delay), reset_state()), daemon=True).start()


# ----------------------------
# Rutas HTTP
# ----------------------------
@app.route("/ready", methods=["POST"])
def ready():
    data = request.get_json(force=True)
    ok, msg = validate_auth(data)
    if not ok:
        return jsonify(status="error", message=msg), 401
    cid = data["client_id"]
    with lock:
        ready_clients.add(cid)
        client_last_round.setdefault(cid, 0)
        if len(ready_clients) == EXPECTED_CLIENTS:
            print("[SERVER] Todos los clientes listos.")
            return jsonify(status="all_ready", encryption_mode=ENCRYPTION_MODE), 200
    return jsonify(status="waiting"), 200


# Set global para clientes que terminaron el entrenamiento
clients_done = set()

@app.route("/send", methods=["POST", "GET"])
def send():
    if request.method == "POST":
        data = request.get_json(force=True)
        ok, msg = validate_auth(data)
        if not ok:
            return jsonify(status="error", message=msg), 401

        cid  = data["client_id"]
        try:
            rnd  = int(data["round"])
        except Exception:
            return jsonify(status="error", message="Ronda inválida"), 400
        frag = data.get("weights_fragment")

        with lock:
            exp = client_last_round.get(cid, 0) + 1
            if rnd != exp:
                return jsonify(status="error", message=f"Se esperaba ronda {exp}"), 400

            # Guardar fragmento
            received_fragments.setdefault(rnd, {}).setdefault(cid, []).append(frag)
            # si no hemos recibido todos los fragmentos de este cliente, esperar
            if len(received_fragments[rnd][cid]) < frag.get("total_fragments", 1):
                return jsonify(status="waiting"), 200

            # Reensamblar y descifrar
            enc  = reassemble_fragments(received_fragments[rnd][cid])
            try:
                wts  = decrypt_weights(enc)
            except Exception as e:
                print(f"[SERVER] Error descifrando pesos de {cid} en ronda {rnd}: {e}")
                return jsonify(status="error", message="Descifrado fallido"), 400

            rounds_weights.setdefault(rnd, {})[cid] = wts

            # Esperar a todos los clientes para esta ronda
            if len(rounds_weights[rnd]) < EXPECTED_CLIENTS:
                return jsonify(status="waiting"), 200

            # Agregación simple con aggregator (layer-wise)
            try:
                agg_raw = aggregator.aggregate(list(rounds_weights[rnd].values()))
            except Exception as e:
                # fallback: promedio simple si aggregator falla
                print(f"[SERVER] aggregator.aggregate falló: {e} -> usando promedio simple")
                agg_raw = [np.mean([w[i] for w in rounds_weights[rnd].values()], axis=0)
                           for i in range(len(list(rounds_weights[rnd].values())[0]))]

            if ENCRYPTION_MODE == "dp":
                agg_dp = server_dp_aggregate(rounds_weights[rnd], dp_clip_norm, dp_epsilon, dp_delta, dp_mechanism)
            else:
                agg_dp = agg_raw

            # almacenar agregado y actualizar el estado
            aggregated_rounds[rnd] = agg_dp
            # actualizamos last_round para el cliente que envió; los demás lo consultarán vía GET
            client_last_round[cid] = rnd
            print(f"[SERVER] Aggregated round {rnd}. Clients: {list(rounds_weights[rnd].keys())}. ENCRYPTION_MODE={ENCRYPTION_MODE}")

        # responder con el agregado cifrado (al cliente que envió)
        return jsonify(status="continue", round=rnd, weights=encrypt_weights(agg_dp)), 200

    else:  # GET (polling desde cliente para recibir agregado)
        data = request.args.to_dict()
        ok, msg = validate_auth(data)
        if not ok:
            return jsonify(status="error", message=msg), 401
        cid = data.get("client_id")

        with lock:
            last = client_last_round.get(cid, 0)
            if last >= NUM_ROUNDS:
                clients_done.add(cid)
                if len(clients_done) == EXPECTED_CLIENTS:
                    # todos terminaron -> reset programado o inmediato
                    print("[SERVER] Todos los clientes han terminado el entrenamiento. Reiniciando estado.")
                    reset_state()
                    clients_done.clear()
                return jsonify(status="done", message="Entrenamiento completado"), 200

            next_round = last + 1
            if next_round in aggregated_rounds:
                w = aggregated_rounds[next_round]
                client_last_round[cid] = next_round
                return jsonify(status="continue", round=next_round, weights=encrypt_weights(w)), 200

        return jsonify(status="waiting"), 200


@app.route("/get", methods=["GET"])
def get_weights():
    with lock:
        if len(ready_clients) < EXPECTED_CLIENTS:
            return jsonify(status="waiting", message="Esperando clientes"), 200
        if not aggregated_rounds:
            return jsonify(status="waiting", message="Aún no hay pesos"), 200
        last = max(aggregated_rounds.keys())
        if last >= NUM_ROUNDS:
            return jsonify(status="done", message="Entrenamiento finalizado"), 200
        return jsonify(round=last, weights=encrypt_weights(aggregated_rounds[last])), 200


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ca_cert_path = os.path.join(base_dir, "cert.pem")
    key_cert_path = os.path.join(base_dir, "cert.key")

    # Ejecutar Flask (TLS) - certificados para HTTPS seguro
    if os.path.exists(ca_cert_path) and os.path.exists(key_cert_path):
        ssl_context = (ca_cert_path, key_cert_path)
        print(f"[SERVER] Usando SSL: {ca_cert_path}, {key_cert_path}")
    else:
        print("[SERVER] Certificados no encontrados: arrancando sin SSL (solo para testing)")

    app.run(host="0.0.0.0", port=int(os.getenv("SERVER_PORT", 5001)), ssl_context=ssl_context)
