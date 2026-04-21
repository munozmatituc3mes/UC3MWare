import os
import time
import threading
import base64
import hashlib
import hmac
import math
import secrets
import traceback
from typing import List
from dotenv import load_dotenv
from importlib import import_module
from flask import Flask, current_app, request, jsonify
from cryptography.fernet import Fernet
import tenseal as ts
import numpy as np

# ----------------------------
# Carga de configuración
# ----------------------------
import logging
logging.basicConfig(level=logging.DEBUG)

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

# Parámetros DP en servidor
# DP_EPSILON: privacidad ε
# DP_DELTA: probabilidad de falla δ (solo gauss)
# DP_CLIP_NORM: norma L2 para clipping
# DP_MECHANISM: "gaussian" o "laplace"
dp_epsilon   = float(os.getenv("DP_EPSILON", "10.0"))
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

# Modo de encriptación
ENCRYPTION_MODE = os.getenv("ENCRYPTION_MODE", "homomorphic")   # opciones: dp, normal, homomorphic
if ENCRYPTION_MODE not in ["dp", "normal", "homomorphic"]:
    raise ValueError("ENCRYPTION_MODE debe ser 'dp', 'simple' o 'homomorphic'")


# Parâmetros homomórficos reforzados:
POLY_MOD_DEGREE      = 8192
COEFF_MOD_BIT_SIZES  = [  60, 40, 40, 60]   # suma ≈ 200 bits de seguridad
SCALE_EXPONENT       = 40                  # escala ~ 2**40

# Contexto CKKS “grande”
context = ts.context(
    ts.SCHEME_TYPE.CKKS,
    poly_modulus_degree   = POLY_MOD_DEGREE,
    coeff_mod_bit_sizes   = COEFF_MOD_BIT_SIZES
)
context.global_scale = 2**SCALE_EXPONENT
context.generate_galois_keys()   # necesario para rotaciones/agregaciones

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
    def aggregate_weights(weights_list):
        return [np.mean([w[i] for w in weights_list], axis=0)
                for i in range(len(weights_list[0]))]
    aggregator = type('Aggregator', (), {'aggregate': staticmethod(aggregate_weights)})()

# ----------------------------
# Helpers cifrado y fragmentos
# ----------------------------

def encrypt_weights(weights: List[np.ndarray]):
    """
    Cifra los pesos según ENCRYPTION_MODE:
     - dp: aplica differential privacy
     - normal: Fernet
     - homomorphic: CKKS vector a vector
    """
    shapes = [list(w.shape) for w in weights]

    # 1) DP
    if ENCRYPTION_MODE == "dp":
        weights = apply_dp(weights)   # llama a tu función global

    # 2) Homomorphic
    if ENCRYPTION_MODE == "homomorphic":
        enc_vectors = []
        for w in weights:
            flat = w.flatten().astype(np.float64)
            vec_enc = ts.ckks_vector(context, flat)
            ser = vec_enc.serialize()
            b64 = base64.b64encode(ser).decode("utf-8")
            enc_vectors.append(b64)
        return {"shapes": shapes, "data": enc_vectors}

    # 3) Normal (raw o Fernet)
    raw = b"".join(w.astype(np.float32).tobytes() for w in weights)
    if ENCRYPTION_MODE == "normal":
        token = cipher.encrypt(raw)  # usa tu instancia global `cipher`
    else:
        token = raw
    return {"shapes": shapes,
            "data": base64.b64encode(token).decode("utf-8"),
            "mode": ENCRYPTION_MODE}


def decrypt_weights(enc):
    """
    Descifra pesos según ENCRYPTION_MODE:
     - homomorphic: vector a vector
     - normal/raw: reconstruye el blob
    """
    # 1) Homomorphic
    if ENCRYPTION_MODE == "homomorphic":
        shapes      = enc["shapes"]
        enc_vectors = enc["data"]
        out = []
        for b64, shape in zip(enc_vectors, shapes):
            raw = base64.b64decode(b64.encode("utf-8"))
            vec = ts.ckks_vector_from(context, raw)
            dec = np.array(vec.decrypt(), dtype=np.float32).reshape(shape)
            out.append(dec)
        return out

    # 2) Normal o raw
    raw_data = enc["data"]
    if ENCRYPTION_MODE == "normal":
        token = base64.b64decode(raw_data)
        raw   = cipher.decrypt(token)
    else:
        raw   = base64.b64decode(raw_data)

    out, off = [], 0
    for shape in enc["shapes"]:
        size = int(np.prod(shape)) * np.dtype(np.float32).itemsize
        arr  = np.frombuffer(raw[off:off+size], dtype=np.float32).reshape(shape)
        out.append(arr)
        off += size
    return out



def reassemble_fragments(fragments):
    frags = sorted(fragments, key=lambda f: f["number_fragment"])
    # 1) reconstruir el token Fernet original en bytes
    raw_token = b"".join(base64.b64decode(f["fragment"]) for f in frags)
    # 2) devuelves un dict igual al de encrypt_weights del servidor original
    return {
        "shapes": frags[0]["shapes"],
        # cifrar/descifrar en tu decrypt_weights espera base64 de token
        "data":   base64.b64encode(raw_token).decode()
    }



# ----------------------------
# Aplica DP al agregado
# ----------------------------
def apply_dp(weights: List[np.ndarray]) -> List[np.ndarray]:
    dp_weights = []
    # calcular sigma si es gauss
    if dp_mechanism == "gaussian":
        sigma = dp_clip_norm * math.sqrt(2 * math.log(1.25 / dp_delta)) / dp_epsilon
    for w in weights:
        flat = w.flatten() # se limita para evitar que un cliente tenga demasiado peso
        # clipping L2
        norm = np.linalg.norm(flat, ord=2)
        if norm > dp_clip_norm:
            flat = flat * (dp_clip_norm / norm)
        # añadir ruido
        if dp_mechanism == "gaussian":
            noise = np.random.normal(loc=0.0, scale=sigma, size=flat.shape) #  se añade ruido normal con media 0 y desviación sigma
        else:  # laplace
            b = dp_clip_norm / dp_epsilon
            noise = np.random.laplace(loc=0.0, scale=b, size=flat.shape)
        noisy = flat + noise
        dp_weights.append(noisy.reshape(w.shape).astype(np.float32)) # se añade con el ruido
    return dp_weights

# ----------------------------
# Autenticación HMAC/nonce
# ----------------------------
def validate_auth(data):
    cid    = data.get("client_id")
    ph     = data.get("password_hash")
    nonce  = data.get("nonce")
    mac    = data.get("nonce_hmac")
    if not all([cid, ph, nonce, mac]):
        return False, "Faltan credenciales"
    if cid not in USER_CREDENTIALS:
        return False, "Cliente no registrado"
    pwd = USER_CREDENTIALS[cid]
    if ph != hashlib.sha256(pwd.encode()).hexdigest():
        return False, "Hash de contraseña incorrecto"
    if hmac.new(pwd.encode(), nonce.encode(), hashlib.sha256).hexdigest() != mac:
        return False, "HMAC de nonce inválido"
    if nonce in used_nonces:
        return False, "Nonce reutilizado"
    used_nonces.add(nonce)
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


def schedule_reset():
    """Limpia todo el estado para arrancar un nuevo ciclo de entrenamiento."""
    client_last_round.clear()
    received_fragments.clear()
    rounds_weights.clear()
    aggregated_rounds.clear()
    ready_clients.clear()
    # (Opcional) loguear el reset
    current_app.logger.info("=== Estado reiniciado para nuevo entrenamiento ===")

# ----------------------------
# Rutas HTTP
# ----------------------------
@app.route("/ready", methods=["POST"])
def ready():
    data = request.get_json()
    ok, msg = validate_auth(data)
    if not ok:
        return jsonify(status="error", message=msg), 401
    cid = data["client_id"]
    with lock:
        ready_clients.add(cid)
        client_last_round.setdefault(cid, 0)
        if len(ready_clients) == EXPECTED_CLIENTS:
            return jsonify(status="all_ready"), 200
    return jsonify(status="waiting"), 200




@app.route("/send", methods=["POST", "GET"])
def send():
    try:
        if request.method == "POST":
            data = request.get_json()
            ok, msg = validate_auth(data)
            if not ok:
                return jsonify(status="error", message=msg), 401

            cid  = data["client_id"]
            rnd  = int(data["round"])
            frag = data["weights_fragment"]

            with lock:
                # 1) Validar la ronda esperada (aún no actualizamos client_last_round)
                exp = client_last_round.get(cid, 0) + 1
                if rnd != exp:
                    return jsonify(status="error", message=f"Se esperaba ronda {exp}"), 400

                # 2) Procesar fragmento
                complete = False
                if ENCRYPTION_MODE == "homomorphic":
                    # Crear directamente la entrada si no existe
                    if cid not in rounds_weights.setdefault(rnd, {}):
                        rounds_weights[rnd][cid] = {
                            "shapes": frag["shapes"],
                            "data": [None] * frag["total_fragments"],
                            "expected": frag["total_fragments"]
                        }
                    entry = rounds_weights[rnd][cid]
                    idx = frag["number_fragment"] - 1
                    entry["data"][idx] = frag["fragment"]

                    # ¿Terminado?
                    if any(x is None for x in entry["data"]):
                        return jsonify(status="waiting"), 200
                    complete = True

                else:
                    lst = received_fragments.setdefault(rnd, {}).setdefault(cid, [])
                    lst.append(frag)
                    if len(lst) < frag["total_fragments"]:
                        return jsonify(status="waiting"), 200
                    # Reensamblar y descifrar
                    enc = reassemble_fragments(lst)
                    wts = decrypt_weights(enc)
                    rounds_weights.setdefault(rnd, {})[cid] = wts
                    complete = True

                # 3) Solo si completamos los fragmentos de ESTE cliente avanzamos
                if complete:
                    client_last_round[cid] = rnd

                    # 4) ¿Todos los clientes han enviado?
                    if len(rounds_weights[rnd]) < EXPECTED_CLIENTS:
                        return jsonify(status="waiting"), 200

                    # 5) Agregación
                    try:
                        if ENCRYPTION_MODE == "homomorphic":
                            cids = list(rounds_weights[rnd].keys())
                            # --- Dentro de tu try, justo en la sección ENCRYPTION_MODE == "homomorphic" ---
                            # 1) Recupera la misma lista de shapes que guardó el cliente
                            # AHORA: sumamos _por cada capa_ y devolvemos 4 b64s
                            shapes   = rounds_weights[rnd][cids[0]]["shapes"]   # [[784,128],[128],[128,10],[10]]
                            agg_list = []
                            for i in range(len(shapes)):
                                total = None
                                for cid2 in cids:
                                    b64 = rounds_weights[rnd][cid2]["data"][i]
                                    vec = ts.ckks_vector_from(context, base64.b64decode(b64))
                                    total = vec if total is None else total + vec
                                total *= (1.0/EXPECTED_CLIENTS)
                                agg_list.append(base64.b64encode(total.serialize()).decode("utf-8"))
                            aggregated_rounds[rnd] = {
                                "shapes": shapes,
                                "data":   agg_list
                            }
                            payload = aggregated_rounds[rnd]


                        else:
                            agg_raw = aggregator.aggregate(list(rounds_weights[rnd].values()))
                            agg_fin = apply_dp(agg_raw) if ENCRYPTION_MODE == "dp" else agg_raw
                            aggregated_rounds[rnd] = agg_fin
                            payload = encrypt_weights(agg_fin)
                    except Exception as e:
                        current_app.logger.error(f"Error en agregación ronda {rnd}: {e}")
                        return jsonify(status="error", message="Fallo en agregación"), 500

                    # 6) Reset final si toca
                    if rnd == NUM_ROUNDS:
                        schedule_reset()

                    return jsonify(status="continue", round=rnd, weights=payload), 200

        else:
            # --- Lógica de GET (igual que antes) ---
            data  = request.args.to_dict()
            cid   = data.get("client_id")
            ph    = data.get("password_hash")

            if cid not in USER_CREDENTIALS or \
               ph != hashlib.sha256(USER_CREDENTIALS[cid].encode()).hexdigest():
                return jsonify(status="error", message="Autenticación inválida"), 401

            try:
                rnd = int(data.get("round", -1))
            except:
                return jsonify(status="error", message="Parámetro 'round' inválido"), 400

            with lock:
                if rnd > NUM_ROUNDS:
                    return jsonify(status="done", message="Entrenamiento completado"), 200

                if rnd in aggregated_rounds:
                    if ENCRYPTION_MODE == "homomorphic":
                        payload = aggregated_rounds[rnd]
                    else:
                        payload = encrypt_weights(aggregated_rounds[rnd])
                    client_last_round[cid] = rnd
                    return jsonify(status="continue", round=rnd, weights=payload), 200

            return jsonify(status="waiting"), 200

    except Exception as e:
        traceback.print_exc()
        current_app.logger.error(f"Excepción en /send: {e}")
        return jsonify(status="error", message="Error interno en /send"), 500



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

        # Dependiendo del modo, devolvemos ya serializado o lo encriptamos ahora
        if ENCRYPTION_MODE == "homomorphic":
            payload = aggregated_rounds[last]
        else:
            payload = encrypt_weights(aggregated_rounds[last])

        return jsonify(round=last, weights=payload), 200



if __name__ == "__main__":
    import os
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ca_cert_path = os.path.join(base_dir, "cert.pem")
    key_cert_path = os.path.join(base_dir, "cert.key")
    app.debug = True
    app.run(
        host="0.0.0.0",
        port=5001,
        ssl_context=(ca_cert_path, key_cert_path)
    )


