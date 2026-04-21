import os
import time
import threading
import base64
import hashlib
import hmac
import math
import secrets
import traceback
from typing import List, Dict
from dotenv import load_dotenv
from importlib import import_module
from flask import Flask, request, jsonify, current_app
from cryptography.fernet import Fernet, InvalidToken
import numpy as np
import logging

# NOTA: tenseal se importará solo si ENCRYPTION_MODE == 'homomorphic' (ver más abajo)
# ----------------------------
# Logging
# ----------------------------
logging.basicConfig(level=logging.DEBUG)

# ----------------------------
# Carga de configuración .env
# ----------------------------
env_path = os.path.join(os.getcwd(), 'middleware', '.env')
load_dotenv(env_path)

def _get_env_required(key: str) -> str:
    v = os.getenv(key)
    if v is None or v == "":
        raise ValueError(f"Falta la variable obligatoria en .env: {key}")
    return v

def _get_env_required_int(key: str) -> int:
    v = _get_env_required(key)
    try:
        return int(v)
    except Exception:
        raise ValueError(f"Variable {key} debe ser int, valor actual: {v}")

def _get_env_required_float(key: str) -> float:
    v = _get_env_required(key)
    try:
        return float(v)
    except Exception:
        raise ValueError(f"Variable {key} debe ser float, valor actual: {v}")

def _get_env_required_list_int(key: str, sep=",") -> List[int]:
    s = _get_env_required(key)
    parts = [p.strip() for p in s.split(sep) if p.strip()]
    try:
        return [int(x) for x in parts]
    except Exception:
        raise ValueError(f"Variable {key} debe ser lista de ints separada por '{sep}', valor actual: {s}")

# ----------------------------
# Variables obligatorias
# ----------------------------
# CLIENT_IDS obligatorio

raw_ids = _get_env_required("CLIENT_IDS")
client_ids = [cid.strip() for cid in raw_ids.split(",") if cid.strip()]
if not client_ids:
    raise ValueError("CLIENT_IDS no definido correctamente en .env")

# Credenciales por cliente obligatorias: CLIENT_<ID>_PWD
USER_CREDENTIALS: Dict[str, str] = {}
for cid in client_ids:
    key = f"{cid.upper()}_PWD"
    USER_CREDENTIALS[cid] = _get_env_required(key)

# FERNET_KEY obligatorio (clave urlsafe_base64 para Fernet)
FERNET_KEY = _get_env_required("FERNET_KEY")
try:
    cipher = Fernet(FERNET_KEY.encode())
except Exception as e:
    raise ValueError("FERNET_KEY no es válida para Fernet: debe ser una clave urlsafe_base64. Error: " + str(e))

# KEY opcional: si necesitas una KEY distinta para otras funcionalidades, puedes definirla;
# si no existe, usaremos FERNET_KEY como fallback (pero FERNET_KEY es obligatoria).
KEY_env = os.getenv("KEY")
if KEY_env:
    KEY = KEY_env.encode()
else:
    KEY = FERNET_KEY.encode()

# Parámetros obligatorios del servidor
EXPECTED_CLIENTS = _get_env_required_int("EXPECTED_CLIENTS")
NUM_ROUNDS       = _get_env_required_int("NUM_ROUNDS")
ROUND_TIMEOUT    = _get_env_required_int("ROUND_TIMEOUT")
AGG_TYPE         = _get_env_required("AGG_TYPE")

# ENCRYPTION_MODE obligatorio y validado
ENCRYPTION_MODE = _get_env_required("ENCRYPTION_MODE").lower()   # opciones esperadas: dp, simple, homomorphic
if ENCRYPTION_MODE == 'simple':
    ENCRYPTION_MODE = 'normal'
if ENCRYPTION_MODE not in {"dp", "normal", "homomorphic"}:
    raise ValueError("ENCRYPTION_MODE debe ser 'dp', 'simple' (ó 'normal') o 'homomorphic' en .env")

# Parámetros DP obligatorios (si el servidor los va a usar)
dp_epsilon   = _get_env_required_float("DP_EPSILON")
dp_delta     = _get_env_required_float("DP_DELTA")
dp_clip_norm = _get_env_required_float("DP_CLIP_NORM")
dp_mechanism = _get_env_required("DP_MECHANISM").lower()
if dp_mechanism not in {"gaussian", "laplace"}:
    raise ValueError("DP_MECHANISM debe ser 'gaussian' o 'laplace' en .env")

# Si ENCRYPTION_MODE == 'homomorphic', validar parámetros homomórficos obligatorios
context = None
if ENCRYPTION_MODE == 'homomorphic':
    # import tardío de TenSEAL para poder dar error claro si no está instalado
    try:
        import tenseal as ts
    except Exception as e:
        raise ImportError("ENCRYPTION_MODE=homomorphic requiere instalar 'tenseal'. Error al importar tenseal: " + str(e))

    POLY_MOD_DEGREE     = _get_env_required_int("POLY_MOD_DEGREE")
    COEFF_MOD_BIT_SIZES = _get_env_required("COEFF_MOD_BIT_SIZES")  # string "60,40,40,60"
    SCALE_EXPONENT      = _get_env_required_int("SCALE_EXPONENT")

    try:
        coeff_list = [int(x.strip()) for x in COEFF_MOD_BIT_SIZES.split(",") if x.strip()]
    except Exception:
        raise ValueError("COEFF_MOD_BIT_SIZES debe ser lista de ints separados por comas, por ejemplo: 60,40,40,60")

    # Inicializar context TenSEAL
    try:
        context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=POLY_MOD_DEGREE,
            coeff_mod_bit_sizes=coeff_list
        )
        context.generate_galois_keys()
        context.generate_relin_keys()
        context.global_scale = 2**SCALE_EXPONENT
        logging.info("TenSEAL CKKS context inicializado (server)")
    except Exception as e:
        raise RuntimeError("Error al inicializar TenSEAL CKKS context: " + str(e))

# ----------------------------
# Dinámico import de agregador
# ----------------------------
try:
    agg_module = import_module(AGG_TYPE)
    Aggregator = getattr(agg_module, "Aggregator")
    aggregator = Aggregator()
except Exception:
    logging.warning(f"No se pudo importar agregador '{AGG_TYPE}', usando agregación por defecto (mean).")
    def aggregate_weights(weights_list):
        return [np.mean([w[i] for w in weights_list], axis=0)
                for i in range(len(weights_list[0]))]
    aggregator = type('Aggregator', (), {'aggregate': staticmethod(aggregate_weights)})()

# ----------------------------
# Flask y sincronización
# ----------------------------
app       = Flask(__name__)
lock      = threading.Lock()
condition = threading.Condition(lock)

# Estado global
ready_clients      = set()
received_fragments = {}  # { round: { client_id: [frags...] } }
rounds_weights     = {}  # { round: { client_id: weights_list or homomorphic-entry } }
aggregated_rounds  = {}  # { round: agg_weights (list of arrays) OR homomorphic payload }
client_last_round  = {}  # { client_id: last_round_received }
used_nonces        = set()
reset_triggered    = False

# ----------------------------
# Helpers cifrado y fragmentos
# ----------------------------
def encrypt_weights(weights: List[np.ndarray]):
    """Empaqueta los pesos según ENCRYPTION_MODE para enviar a clientes.

    - homomorphic: serializa cada capa como un CKKS ciphertext (base64 list)
    - normal: cifra con Fernet y devuelve base64 (mode='normal')
    - dp: devuelve raw base64 sin cifrar (mode='dp')
    """
    shapes = [list(w.shape) for w in weights]

    if ENCRYPTION_MODE == 'homomorphic':
        enc_vectors = []
        for w in weights:
            flat = w.flatten().astype(np.float64)
            vec = ts.ckks_vector(context, flat)
            ser = vec.serialize()
            enc_vectors.append(base64.b64encode(ser).decode('utf-8'))
        return {"shapes": shapes, "data": enc_vectors, "mode": "homomorphic"}

    # normal / dp
    raw = b"".join(w.astype(np.float32).tobytes() for w in weights)
    if ENCRYPTION_MODE == 'normal':
        token = cipher.encrypt(raw)
        data_b64 = base64.b64encode(token).decode('utf-8')
        return {"shapes": shapes, "data": data_b64, "mode": "normal"}
    else:
        data_b64 = base64.b64encode(raw).decode('utf-8')
        return {"shapes": shapes, "data": data_b64, "mode": "dp"}


def decrypt_weights(enc: Dict) -> List[np.ndarray]:
    """Reconstruye una lista de arrays NumPy desde el payload `enc`."""
    mode = enc.get('mode', ENCRYPTION_MODE)

    if mode == 'homomorphic':
        # Desencriptar cada vector serializado
        shapes = enc['shapes']
        enc_vectors = enc['data']
        out = []
        for b64, shape in zip(enc_vectors, shapes):
            raw = base64.b64decode(b64.encode('utf-8'))
            vec = ts.ckks_vector_from(context, raw)
            dec = np.array(vec.decrypt(), dtype=np.float32).reshape(shape)
            out.append(dec)
        return out

    raw_b64 = enc['data']
    raw = base64.b64decode(raw_b64)

    if mode == 'normal':
        token = raw
        try:
            raw = cipher.decrypt(token)
        except InvalidToken:
            raise ValueError("No se pudo desencriptar el payload con la clave Fernet configurada")

    arrays, offset = [], 0
    for shape in enc['shapes']:
        size = int(np.prod(shape)) * np.dtype(np.float32).itemsize
        arr = np.frombuffer(raw[offset:offset+size], dtype=np.float32).reshape(shape)
        arrays.append(arr)
        offset += size
    return arrays


def reassemble_fragments(fragments: List[Dict]) -> Dict:
    """Reensamblar fragments no-homomorphic: reconstruye el blob base64 + devuelve payload."""
    frags = sorted(fragments, key=lambda f: f['number_fragment'])
    # chequear consistencia
    total_fragments = frags[0].get('total_fragments')
    if any(f.get('total_fragments') != total_fragments for f in frags):
        raise ValueError("Fragments with inconsistent total_fragments")

    # encontrar primer fragment que tenga shapes
    shapes = None
    mode = None
    for f in frags:
        if f.get('shapes') is not None:
            shapes = f['shapes']
        if f.get('mode'):
            mode = f['mode']

    if shapes is None:
        # fallback: intentar tomar shapes del primero aunque sea None
        shapes = frags[0].get('shapes')

    data_bytes = b"".join(base64.b64decode(f['fragment']) for f in frags)
    data_b64 = base64.b64encode(data_bytes).decode('utf-8')
    mode = mode or ENCRYPTION_MODE
    return {"shapes": shapes, "data": data_b64, "mode": mode}


# ----------------------------
# Agregación DP en servidor (clip por cliente)
# ----------------------------
def server_dp_aggregate(client_weights_dict: Dict[str, List[np.ndarray]],
                        dp_clip_norm: float,
                        dp_epsilon: float,
                        dp_delta: float,
                        dp_mechanism: str) -> List[np.ndarray]:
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

    logging.info(f"[SERVER][DP] clients={n_clients}, norms min/med/max = {min(norms):.6f}/{np.median(norms):.6f}/{max(norms):.6f}")

    mean_vec = np.mean(np.stack(client_vecs, axis=0), axis=0)

    sens = dp_clip_norm / float(n_clients)
    if dp_mechanism == 'gaussian':
        sigma = sens * math.sqrt(2 * math.log(1.25 / dp_delta)) / dp_epsilon
        noise = np.random.normal(loc=0.0, scale=sigma, size=mean_vec.shape).astype(np.float32)
        logging.info(f"[SERVER][DP] gaussian sigma={sigma:.6f} (sens={sens:.6f})")
    else:
        b = sens / dp_epsilon
        noise = np.random.laplace(loc=0.0, scale=b, size=mean_vec.shape).astype(np.float32)
        logging.info(f"[SERVER][DP] laplace b={b:.6f} (sens={sens:.6f})")

    noisy = (mean_vec + noise).astype(np.float32)

    arrays = []
    offset = 0
    for shape in shapes:
        size = int(np.prod(shape))
        arr = noisy[offset:offset+size].reshape(shape).astype(np.float32)
        arrays.append(arr)
        offset += size

    return arrays


# ----------------------------
# DP local 
# ----------------------------
def apply_dp(weights: List[np.ndarray]) -> List[np.ndarray]:
    dp_weights = []
    if dp_mechanism == 'gaussian':
        sigma = dp_clip_norm * math.sqrt(2 * math.log(1.25 / dp_delta)) / dp_epsilon
    for w in weights:
        flat = w.flatten()
        norm = np.linalg.norm(flat, ord=2)
        if norm > dp_clip_norm:
            flat = flat * (dp_clip_norm / norm)
        if dp_mechanism == 'gaussian':
            noise = np.random.normal(loc=0.0, scale=sigma, size=flat.shape)
        else:
            b = dp_clip_norm / dp_epsilon
            noise = np.random.laplace(0, b, flat.shape)
        noisy = (flat + noise).astype(np.float32)
        dp_weights.append(noisy.reshape(w.shape))
    return dp_weights


# ----------------------------
# Autenticación HMAC/nonce
# ----------------------------
def validate_auth(data: Dict) -> tuple[bool, str]:
    cid    = data.get('client_id')
    ph     = data.get('password_hash')
    nonce  = data.get('nonce')
    mac    = data.get('nonce_hmac')

    # Logging seguro: mostramos solo prefijos, nunca el HMAC completo
    nonce_preview = (nonce[:8] + '...') if isinstance(nonce, str) and len(nonce) > 8 else nonce
    mac_preview = (str(mac)[:8] + '...') if mac else None
    logging.debug("validate_auth: cid=%s, nonce=%s, mac_prefix=%s", cid, nonce_preview, mac_preview)

    if not all([cid, ph, nonce, mac]):
        return False, 'Faltan credenciales'
    if cid not in USER_CREDENTIALS:
        return False, 'Cliente no registrado'
    pwd = USER_CREDENTIALS[cid]
    if ph != hashlib.sha256(pwd.encode()).hexdigest():
        return False, 'Hash de contraseña incorrecto'
    if hmac.new(pwd.encode(), nonce.encode(), hashlib.sha256).hexdigest() != mac:
        return False, 'HMAC de nonce inválido'

    # Protección de concurrencia al comprobar y registrar nonces
    with lock:
        if nonce in used_nonces:
            return False, 'Nonce reutilizado'
        used_nonces.add(nonce)

    return True, 'OK'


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


def schedule_reset(delay=5):
    global reset_triggered
    if not reset_triggered:
        reset_triggered = True
        threading.Thread(target=lambda: (time.sleep(delay), reset_state()), daemon=True).start()


# ----------------------------
# Rutas HTTP
# ----------------------------
@app.route('/ready', methods=['POST'])
def ready():
    data = request.get_json()
    ok, msg = validate_auth(data)
    if not ok:
        return jsonify(status='error', message=msg), 401
    cid = data['client_id']
    with lock:
        ready_clients.add(cid)
        client_last_round.setdefault(cid, 0)
        if len(ready_clients) == EXPECTED_CLIENTS:
            return jsonify(status='all_ready', encryption_mode=ENCRYPTION_MODE), 200
    return jsonify(status='waiting'), 200


clients_done = set()

@app.route('/send', methods=['POST', 'GET'])
def send():
    try:
        # ---------------- POST: cliente sube fragmentos ----------------
        if request.method == 'POST':
            data = request.get_json()
            ok, msg = validate_auth(data)
            if not ok:
                return jsonify(status='error', message=msg), 401

            cid  = data['client_id']
            try:
                rnd  = int(data['round'])
            except Exception:
                return jsonify(status='error', message='Ronda inválida'), 400
            frag = data.get('weights_fragment')

            with lock:
                exp = client_last_round.get(cid, 0) + 1
                if rnd != exp:
                    return jsonify(status='error', message=f'Se esperaba ronda {exp}'), 400

                # flujo homomorphic
                if ENCRYPTION_MODE == 'homomorphic' or (frag and frag.get('mode') == 'homomorphic'):
                    if cid not in rounds_weights.setdefault(rnd, {}):
                        rounds_weights[rnd][cid] = {'shapes': frag.get('shapes'), 'data': [None] * frag.get('total_fragments', 1), 'expected': frag.get('total_fragments', 1)}
                    entry = rounds_weights[rnd][cid]
                    idx = frag['number_fragment'] - 1
                    entry['data'][idx] = frag['fragment']

                    if any(x is None for x in entry['data']):
                        logging.debug(f"[SERVER] Ronda {rnd} cliente {cid} aún incompleto (homomorphic)")
                        return jsonify(status='waiting'), 200

                else:
                    # flujo normal/dp
                    rec = received_fragments.setdefault(rnd, {}).setdefault(cid, [])
                    rec.append(frag)
                    if len(rec) < frag['total_fragments']:
                        logging.debug(f"[SERVER] Ronda {rnd} cliente {cid} aún faltan fragments: {len(rec)}/{frag['total_fragments']}")
                        return jsonify(status='waiting', received_fragments_for_client=len(rec), required_fragments=frag['total_fragments']), 200

                    enc = reassemble_fragments(rec)
                    wts = decrypt_weights(enc)
                    rounds_weights.setdefault(rnd, {})[cid] = wts

                # Comprobar si todos los clientes han subido
                received_clients = len(rounds_weights.get(rnd, {}))
                logging.debug(f"[SERVER] ronda {rnd}: received_clients={received_clients} expected={EXPECTED_CLIENTS}")
                if received_clients < EXPECTED_CLIENTS:
                    return jsonify(status='waiting', received_clients=received_clients, expected=EXPECTED_CLIENTS), 200

                # Agregación (todos los clientes han enviado)
                try:
                    if ENCRYPTION_MODE == 'homomorphic':
                        cids = list(rounds_weights[rnd].keys())
                        shapes = rounds_weights[rnd][cids[0]]['shapes']
                        agg_list = []
                        for i in range(len(shapes)):
                            total = None
                            for cid2 in cids:
                                b64 = rounds_weights[rnd][cid2]['data'][i]
                                vec = ts.ckks_vector_from(context, base64.b64decode(b64))
                                total = vec if total is None else total + vec
                            total *= (1.0 / EXPECTED_CLIENTS)
                            agg_list.append(base64.b64encode(total.serialize()).decode('utf-8'))

                        aggregated_rounds[rnd] = {'shapes': shapes, 'data': agg_list, 'mode': 'homomorphic'}
                        payload = aggregated_rounds[rnd]

                    else:
                        agg_raw = aggregator.aggregate(list(rounds_weights[rnd].values()))
                        if ENCRYPTION_MODE == 'dp':
                            agg_fin = server_dp_aggregate(rounds_weights[rnd], dp_clip_norm, dp_epsilon, dp_delta, dp_mechanism)
                        else:
                            agg_fin = agg_raw
                        aggregated_rounds[rnd] = agg_fin
                        payload = encrypt_weights(agg_fin)

                except Exception as e:
                    current_app.logger.error(f"Error en agregación ronda {rnd}: {e}")
                    traceback.print_exc()
                    return jsonify(status='error', message='Fallo en agregación'), 500

                # MARCAR al cliente que recibe la agregación (dentro del lock)
                client_last_round[cid] = rnd
                logging.info(f"[SERVER] marcando client_last_round[{cid}] = {rnd}")

                # Programar reset si es la última ronda
                if rnd == NUM_ROUNDS:
                    schedule_reset()

                return jsonify(status='continue', round=rnd, weights=payload), 200

        # ---------------- GET: cliente hace polling para recibir agregación ----------------
        else:
            args = request.args.to_dict()
            cid = args.get('client_id')
            ph  = args.get('password_hash')

            # Validaciones básicas
            if cid is None or ph is None:
                return jsonify(status='error', message='Faltan client_id o password_hash'), 400
            if cid not in USER_CREDENTIALS or ph != hashlib.sha256(USER_CREDENTIALS[cid].encode()).hexdigest():
                return jsonify(status='error', message='Autenticación inválida'), 401

            with lock:
                last = client_last_round.get(cid, 0)
                if last >= NUM_ROUNDS:
                    return jsonify(status='done', message='Entrenamiento completado'), 200

                next_round = last + 1
                # Si hay agregación ya lista para next_round, devolverla y marcar avance
                if next_round in aggregated_rounds:
                    payload = aggregated_rounds[next_round]
                    if isinstance(payload, dict) and payload.get('mode') == 'homomorphic':
                        resp_payload = payload
                    else:
                        resp_payload = encrypt_weights(payload)

                    client_last_round[cid] = next_round
                    logging.info(f"[SERVER] polling: marcando client_last_round[{cid}] = {next_round}")
                    return jsonify(status='continue', round=next_round, weights=resp_payload), 200

                return jsonify(status='waiting'), 200

        # Fallback por si algo muy raro ocurre (siempre devolvemos)
        return jsonify(status='error', message='Ruta inválida o método no soportado'), 400

    except Exception as e:
        traceback.print_exc()
        current_app.logger.error(f"Excepción en /send: {e}")
        return jsonify(status='error', message='Error interno en /send'), 500



@app.route('/get', methods=['GET'])
def get_weights():
    # Autenticación por query params (igual que en /send GET)
    args = request.args.to_dict()
    cid = args.get('client_id')
    ph  = args.get('password_hash')
    if cid not in USER_CREDENTIALS or ph != hashlib.sha256(USER_CREDENTIALS[cid].encode()).hexdigest():
        return jsonify(status='error', message='Autenticación inválida'), 401

    with lock:
        if len(ready_clients) < EXPECTED_CLIENTS:
            return jsonify(status='waiting', message='Esperando clientes'), 200
        if not aggregated_rounds:
            return jsonify(status='waiting', message='Aún no hay pesos'), 200

        last = max(aggregated_rounds.keys())
        if last >= NUM_ROUNDS:
            return jsonify(status='done', message='Entrenamiento finalizado'), 200

        payload = aggregated_rounds[last]
        # si payload no es homomorphic, empaquetar según ENCRYPTION_MODE
        if isinstance(payload, dict) and payload.get('mode') == 'homomorphic':
            resp_payload = payload
        else:
            resp_payload = encrypt_weights(payload)

        # MARCAR que este cliente ha recibido/aplicado la agregación
        client_last_round[cid] = last

        return jsonify(round=last, weights=resp_payload), 200



@app.route('/debug', methods=['GET'])
def debug_state():
    with lock:
        simple_rounds = {str(r): list(d.keys()) for r, d in rounds_weights.items()}
        simple_recv = {str(r): {cid: len(frags) for cid, frags in v.items()} for r, v in received_fragments.items()}
        return jsonify({
            "ready_clients": list(ready_clients),
            "rounds_weights_clients": simple_rounds,
            "received_fragments_counts": simple_recv,
            "client_last_round": client_last_round,
            "aggregated_rounds_keys": sorted(list(aggregated_rounds.keys()))
        }), 200

if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ca_cert_path = os.path.join(base_dir, 'cert.pem')
    key_cert_path = os.path.join(base_dir, 'cert.key')
    # Ejecutar con SSL: los paths se toman del dir del script (como antes)
    app.run(host='0.0.0.0', port=5001, ssl_context=(ca_cert_path, key_cert_path))
