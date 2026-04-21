import json
import os
import httpx
import secrets
import base64
import hmac
import hashlib
import sys
import time
import asyncio
import math
import tenseal as ts
import numpy as np
from typing import List
from HttpsDriver import HttpsDriver
from cryptography.fernet import Fernet, InvalidToken
from importlib import import_module
from dotenv import load_dotenv, dotenv_values

# Helpers locales para control de reintentos y logs
class RetryRoundException(Exception):
    """Excepción control usada para salir del bucle de envío y reintentar con nueva ronda."""
    pass

def safe_short(obj, maxlen=300):
    s = str(obj)
    return s if len(s) <= maxlen else s[:maxlen] + "...(truncated)"


# ----------------------------
# Carga de configuración .env
# ----------------------------
env_path = os.path.join(os.getcwd(), 'middleware', '.env')
load_dotenv(env_path)


# En lugar de cargar siempre 'middleware/.env', cargamos el .env maestro para
# obtener CLIENT_IDS y luego cargamos el .env específico del cliente.
# MASTER_ENV_PATH = os.path.join(os.getcwd(), 'middleware', ".env")          # .env maestro (no lo cargamos por completo)
# master_vals = dotenv_values(MASTER_ENV_PATH)
# raw_ids = master_vals.get("CLIENT_IDS", "")
# client_ids = [cid.strip() for cid in raw_ids.split(",") if cid.strip()]
# if not client_ids:
#     raise ValueError("CLIENT_IDS no definido correctamente en .env maestro")

# # Validar argumento client_id (igual que antes)
# if len(sys.argv) != 2 or sys.argv[1] not in client_ids:
#     print(f"Uso: python {os.path.basename(sys.argv[0])} <client_id>")
#     print(f"client_id válido: {client_ids}")
#     sys.exit(1)
# THIS_CLIENT = sys.argv[1]

# # Ruta al .env específico del cliente
# client_env_path = os.path.join(os.getcwd(), "middleware", f".env.{THIS_CLIENT}")
# if not os.path.exists(client_env_path):
#     raise FileNotFoundError(f"No existe {client_env_path}. Genera con genera_fernet_envs_simple.py")

# # Cargar el .env del cliente (override=True para que sus valores reemplacen los del entorno)
# load_dotenv(client_env_path, override=True)

# # Opcional: cargar el maestro para rellenar variables globales que no estén en el .env del cliente
# # (no hacemos override para no sobreescribir FERNET_KEY del cliente)
# load_dotenv(MASTER_ENV_PATH, override=False)

def _get_env_required(key: str) -> str:
    """Obtener variable de entorno obligatoria o lanzar ValueError."""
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

# Lista de clientes permitidos (obligatorio)
raw_ids = _get_env_required("CLIENT_IDS")
client_ids = [cid.strip() for cid in raw_ids.split(",") if cid.strip()]
if not client_ids:
    raise ValueError("CLIENT_IDS no definido correctamente en .env")

# Recibo client_id por argumento
if len(sys.argv) != 2 or sys.argv[1] not in client_ids:
    print(f"Uso: python {os.path.basename(sys.argv[0])} <client_id>")
    print(f"client_id válido: {client_ids}")
    sys.exit(1)
THIS_CLIENT = sys.argv[1]

# Carga su contraseña (obligatoria por cliente)
pwd_key = f"{THIS_CLIENT.upper()}_PWD"
pwd = _get_env_required(pwd_key)

# CLIENT_RANGES opcional (si existe, validar formato)
client_range = None
raw_ranges = os.getenv("CLIENT_RANGES", "")
if raw_ranges:
    range_strs = [r.strip() for r in raw_ranges.split(",") if r.strip()]
    if len(range_strs) != len(client_ids):
        raise ValueError("CLIENT_RANGES debe tener la misma cantidad de rangos que CLIENT_IDS")
    idx = client_ids.index(THIS_CLIENT)
    try:
        s,e = map(int, range_strs[idx].split("-"))
        client_range = range(s, e+1)
    except Exception:
        raise ValueError(f"CLIENT_RANGES mal formado en índice {idx}: {range_strs[idx]}")

# Parámetros DP (obligatorios si vas a usar DP)
dp_epsilon   = _get_env_required_float("DP_EPSILON")
dp_delta     = _get_env_required_float("DP_DELTA")
dp_clip_norm = _get_env_required_float("DP_CLIP_NORM")
dp_mechanism = _get_env_required("DP_MECHANISM").lower()
if dp_mechanism not in ("gaussian", "laplace"):
    raise ValueError("DP_MECHANISM debe ser 'gaussian' o 'laplace' en .env")

# Clave de cifrado simétrico (Fernet) — obligatoria
FERNET_KEY = _get_env_required("FERNET_KEY")
try:
    # validación de la clave (Fernet lanzará si no es válida)
    cipher = Fernet(FERNET_KEY.encode())
except Exception as e:
    raise ValueError("FERNET_KEY no es válida para Fernet: debe ser una clave urlsafe_base64 de 32 bytes. Error: " + str(e))

# Otros parámetros obligatorios (sin defaults)
NUM_SAMPLES  = _get_env_required_int("NUM_SAMPLES")
NUM_ROUNDS   = _get_env_required_int("NUM_ROUNDS")
EPOCHS       = _get_env_required_int("EPOCHS")
MODEL_TYPE   = _get_env_required("MODEL_TYPE")
SERVER_ADDR  = _get_env_required("SERVER_ADDRESS")

# ENCRYPTION_MODE obligatorio y validado
ENCRYPTION_MODE = _get_env_required("ENCRYPTION_MODE").lower()   # opciones: dp, simple, homomorphic
if ENCRYPTION_MODE not in ["dp", "simple", "homomorphic"]:
    raise ValueError("ENCRYPTION_MODE debe ser 'dp', 'simple' o 'homomorphic' en .env")

# KEY usado por HttpsDriver: si tu driver necesita raw bytes, lo tomamos del FERNET_KEY o de KEY explícita.
# Preferimos KEY si está definido (obligatorio si HttpsDriver lo requiere), sino usamos FERNET_KEY.
KEY_env = os.getenv("KEY")
if KEY_env:
    KEY = KEY_env.encode()
else:
    # si no se proporcionó KEY, usamos la misma clave Fernet (ya validada)
    KEY = FERNET_KEY.encode()

# Dinámico modelo (se mantiene la lógica)
module_map = {"mnist": "FederatedModelMNIST", "clinical": "FederatedModelClinical", "keras":"FederatedModelKeras", "database":"FederatedModelDatabase", "tensorflow":"FederatedModelTensorFlow", "dim":"FederatedModelDim", "cancer":"FederatedModelCancer", "cancerwdbc":"FederatedModelCancerWDBC"}
mod_name   = module_map.get(MODEL_TYPE, MODEL_TYPE)
try:
    FederatedModel = getattr(import_module(mod_name), "FederatedModel")
except Exception as e:
    raise ImportError(f"No se pudo importar el módulo/clase para MODEL_TYPE='{MODEL_TYPE}': {e}")

# Ruta CA
base_dir     = os.path.dirname(os.path.abspath(__file__))
ca_cert_path = os.path.join(base_dir, "cert.pem")

class EncryptedClient:
    def __init__(self, client_id, password, class_range):
        self.client_id     = client_id
        self.password      = password
        self.class_range   = class_range
        self.password_hash = hashlib.sha256(password.encode()).hexdigest()
        # usar la cipher validada arriba
        self.cipher        = cipher
        self.driver        = HttpsDriver(
            server_address=SERVER_ADDR,
            encryption_key=KEY,
            verify_ssl=True,
            ca_cert_path=ca_cert_path
        )
        # Agregar inicialización para cifrado homomórfico (si procede)
        if ENCRYPTION_MODE == "homomorphic":
            self.he_context = ts.context(
                ts.SCHEME_TYPE.CKKS,
                poly_modulus_degree=8192,
                coeff_mod_bit_sizes=[60, 40, 40, 60]
            )
            self.he_context.generate_galois_keys()
            self.he_context.generate_relin_keys()
            self.he_context.global_scale = 2**40
        else:
            self.he_context = None

        self.model_handler = FederatedModel(client_id)
        self.max_frag_size = int(os.getenv("MAX_FRAGMENT_SIZE", 200 * 1024 * 1024))  # opcional, con default seguro

        # ENCRYPTION_MODE global puede ser 'dp', 'normal' o 'homomorphic'
        # Tomamos la configuración del .env tal cual
        self.local_encryption_mode = ENCRYPTION_MODE
        # Normalizar sinónimo 'simple' -> 'normal' internamente
        if self.local_encryption_mode == 'simple':
            self.local_encryption_mode = 'normal'
        self.server_encryption_mode = None  # si el servidor comunica su modo, se guarda aquí

    def generate_nonce_and_hmac(self):
        nonce = secrets.token_hex(16)
        mac   = hmac.new(self.password.encode(), nonce.encode(), hashlib.sha256).hexdigest()
        return nonce, mac

    def _apply_dp(self, weights: List[np.ndarray]) -> List[np.ndarray]:
        dp_w = []
        if dp_mechanism == "gaussian":
            sigma = dp_clip_norm * math.sqrt(2 * math.log(1.25 / dp_delta)) / dp_epsilon
        for w in weights:
            flat = w.flatten()
            norm = np.linalg.norm(flat, 2)
            if norm > dp_clip_norm:
                flat = flat * (dp_clip_norm / norm)
            if dp_mechanism == "gaussian":
                noise = np.random.normal(0, sigma, flat.shape)
            else:
                b = dp_clip_norm / dp_epsilon
                noise = np.random.laplace(0, b, flat.shape)
            dp_w.append((flat + noise).astype(np.float32).reshape(w.shape))
        return dp_w

    def encrypt_weights(self, weights: List[np.ndarray]):
        """
        Compatibilidad con tres modos:
         - 'homomorphic': serializa vectores CKKS por chunks
         - 'normal': cifra con Fernet el blob de floats en float32
         - 'dp': aplica DP localmente y devuelve blob base64 (sin cifrado simétrico)

        Además: si el servidor ha comunicado su `server_encryption_mode` y éste es 'dp',
        el cliente NO aplicará DP local (para evitar doble ruido). Si el servidor no ha
        informado, se usa la configuración local.
        """
        # Determinar modo autoritativo
        authoritative = self.server_encryption_mode or self.local_encryption_mode
        # Normalizar simples
        if authoritative == 'simple':
            authoritative = 'normal'

        apply_local_dp = False
        if authoritative == 'dp':
            # Servidor aplicará DP globalmente -> no aplicar DP local
            apply_local_dp = False
            print(f"[{self.client_id}] Server authoritative mode=dp -> skipping local DP")
        else:
            # Si el autoritativo es 'normal' o 'homomorphic', aplicar DP local solo si el cliente
            # local_encryption_mode está configurado como 'dp'
            apply_local_dp = (self.local_encryption_mode == 'dp')
            if apply_local_dp:
                print(f"[{self.client_id}] Applying local DP before encrypting (local_encryption_mode=dp)")

        if apply_local_dp:
            weights_to_send = self._apply_dp(weights)
        else:
            weights_to_send = weights

        # Debug: mostrar resumen estadístico antes del empaquetado
        for i, w in enumerate(weights_to_send):
            try:
                print(f"[{self.client_id}] Capa {i}: mean={np.mean(w):.6f}, std={np.std(w):.6f}, shape={w.shape}")
            except Exception:
                print(f"[{self.client_id}] Capa {i}: (shape={w.shape})")

        shapes = [list(w.shape) for w in weights_to_send]
        sizes = [w.size for w in weights_to_send]

        if authoritative == "homomorphic" or ENCRYPTION_MODE == "homomorphic":
            # Homomorphic: serializar por chunks
            enc_vectors = []
            chunk_size = 50000
            for w in weights_to_send:
                flat = w.flatten().astype(np.float64)
                for i in range(0, len(flat), chunk_size):
                    chunk = flat[i:i+chunk_size]
                    vec_enc = ts.ckks_vector(self.he_context, chunk)
                    ser = vec_enc.serialize()
                    b64 = base64.b64encode(ser).decode("utf-8")
                    enc_vectors.append(b64)
            return {
                "shapes": shapes,
                "sizes": sizes,
                "chunk_size": chunk_size,
                "data": enc_vectors,
                "mode": "homomorphic"
            }

        # Para modos 'normal' y 'dp' empaquetar como blob de float32
        raw = b"".join([w.astype(np.float32).tobytes() for w in weights_to_send])

        if authoritative == "normal":
            # Cifrar con Fernet (cipher ya validado al inicio)
            token = self.cipher.encrypt(raw)
            data_b64 = base64.b64encode(token).decode("utf-8")
            return {"shapes": shapes, "data": data_b64, "mode": "normal"}
        else:
            # authoritative == 'dp' (cliente envía datos con ruido, sin cifrado simétrico)
            data_b64 = base64.b64encode(raw).decode("utf-8")
            return {"shapes": shapes, "data": data_b64, "mode": "dp"}

    def decrypt_weights(self, enc):
        mode = enc.get("mode", ENCRYPTION_MODE)
        if mode != "homomorphic":
            # Para modos "normal" o "dp" tratamos la carga base64
            raw_b64 = enc["data"]
            raw = base64.b64decode(raw_b64)

            if mode == "normal":
                # Desencriptar con Fernet (cipher ya validado)
                try:
                    raw = self.cipher.decrypt(raw)
                except InvalidToken:
                    raise ValueError("No se pudo desencriptar el payload con la clave Fernet configurada")

            weights = []
            offset = 0
            for shape in enc["shapes"]:
                size = int(np.prod(shape))
                bytes_len = size * 4  # float32
                chunk = raw[offset:offset + bytes_len]
                arr = np.frombuffer(chunk, dtype=np.float32).reshape(shape)
                weights.append(arr)
                offset += bytes_len

            # Debug post-deserialización
            for i, w in enumerate(weights):
                try:
                    print(f"[{self.client_id}] Peso descifrado capa {i}: mean={np.mean(w):.6f}, std={np.std(w):.6f}")
                except Exception:
                    print(f"[{self.client_id}] Peso descifrado capa {i}: (shape={w.shape})")
            return weights

        # Homomorphic
        chunk_size = enc["chunk_size"]
        shapes = enc["shapes"]
        sizes = enc["sizes"]
        data = enc["data"]
        weights = []
        idx = 0

        for size, shape in zip(sizes, shapes):
            flat = []
            num_chunks = math.ceil(size / chunk_size)
            for _ in range(num_chunks):
                b64 = data[idx]
                ser = base64.b64decode(b64)
                vec = ts.ckks_vector_from(self.he_context, ser)
                flat.extend(vec.decrypt())
                idx += 1
            arr = np.array(flat[:size], dtype=np.float32).reshape(shape)
            weights.append(arr)

        return weights

    def fragment(self, enc):
        """
        Divide en fragmentos para el envío.
        En homomorphic, cada vector cifrado es un fragmento.
        Para dp/normal: fragmentamos el blob base64 en trozos de max_frag_size.
        """
        mode = enc.get("mode", ENCRYPTION_MODE)
        if mode == "homomorphic":
            frags = []
            total = len(enc["data"])
            for i, b64 in enumerate(enc["data"], start=1):
                frags.append({
                    "fragment": b64,
                    "number_fragment": i,
                    "total_fragments": total,
                    "shapes": enc["shapes"],
                    "mode": "homomorphic"
                })
            return frags

        # Para dp o normal: fragmentar la cadena base64 (más simple que decodificar bytes)
        raw_b64 = enc["data"]
        total = len(raw_b64)
        nfrag = -(-total // self.max_frag_size)
        frags = []
        for i in range(nfrag):
            chunk = raw_b64[i*self.max_frag_size:(i+1)*self.max_frag_size]
            frags.append({
                "fragment": chunk,
                "number_fragment": i+1,
                "total_fragments": nfrag,
                # Enviar shapes en TODOS los fragmentos para mayor robustez
                "shapes": enc["shapes"],
                "mode": mode
            })
        return frags

    # --- el resto de métodos (wait_ready, sync_round, run) se mantienen sin cambios ---
    async def wait_ready(self, timeout: int = 30) -> None:
        start = time.time()
        while time.time() - start < timeout:
            nonce, mac = self.generate_nonce_and_hmac()
            resp = await self.driver.send(
                "ready",
                {"client_id": self.client_id, "password_hash": self.password_hash, "nonce": nonce, "nonce_hmac": mac},
                self.client_id,
                self.password
            )
            if resp and resp.get("status") == "all_ready":
                # Si el servidor comunica su modo de encriptación, guardarlo
                serv_mode = resp.get("encryption_mode") or resp.get("encryption_mode_server")
                if serv_mode:
                    serv_mode = serv_mode.lower()
                    if serv_mode == 'simple':
                        serv_mode = 'normal'
                    if serv_mode in ["dp", "normal", "homomorphic"]:
                        self.server_encryption_mode = serv_mode
                        print(f"[{self.client_id}] Server reported encryption_mode: {serv_mode}")
                self.all_ready = True
                print(f"[Cliente {self.client_id}] Todos los clientes están listos, iniciando entrenamiento.")
                return
            print(f"[Cliente {self.client_id}] Esperando a que otros clientes se conecten...")
            await asyncio.sleep(2)
        raise TimeoutError("Timeout: no sincronización de readiness.")

    async def sync_round(self, rnd: int) -> None:
        round_to_send = rnd
        while True:
            weights = self.model_handler.get_weights()
            enc = self.encrypt_weights(weights)
            frags = self.fragment(enc)

            last_post_resp = None  # guardaremos aquí la última respuesta del POST (si es dict JSON)

            try:
                for frag in frags:
                    nonce, mac = self.generate_nonce_and_hmac()
                    payload = {
                        "client_id":     self.client_id,
                        "password_hash": self.password_hash,
                        "nonce":         nonce,
                        "nonce_hmac":    mac,
                        "round":         round_to_send,
                        "weights_fragment": frag
                    }
                    try:
                        resp = await self.driver.send("send", payload, self.client_id, self.password)
                    except Exception as e:
                        print(f"[Ronda {round_to_send}] Excepción enviando fragmento: {e}")
                        return

                    # Ninguna respuesta
                    if resp is None:
                        print(f"[Ronda {round_to_send}] No se recibió respuesta del servidor. Abortando ronda.")
                        return

                    # Si devuelve un objeto HTTP-like
                    if hasattr(resp, "status_code"):
                        status_code = getattr(resp, "status_code")
                        text = getattr(resp, "text", "")

                        # Intentar parsear JSON del body si existe
                        parsed_json = None
                        try:
                            if hasattr(resp, "json"):
                                parsed_json = resp.json()
                            else:
                                parsed_json = json.loads(text) if text else None
                        except Exception:
                            parsed_json = None

                        if status_code >= 400:
                            # Si el servidor devuelve mensaje "Se esperaba ronda X", adaptamos y reintentamos
                            if isinstance(parsed_json, dict) and "message" in parsed_json:
                                msg = parsed_json.get("message", "")
                                print(f"[Ronda {round_to_send}] HTTP {status_code} en envío: {safe_short(parsed_json)}")
                                if "Se esperaba ronda" in msg:
                                    try:
                                        expected = int(msg.split()[-1])
                                        print(f"[Ronda {round_to_send}] Servidor espera ronda {expected}, actualizando ronda y reintentando...")
                                        round_to_send = expected
                                        # señalamos que queremos reintentar la ronda actualizada
                                        raise RetryRoundException()
                                    except ValueError:
                                        # no pudimos parsear el número → abortar
                                        return
                            else:
                                # error HTTP sin JSON útil -> mostrar y abortar
                                print(f"[Ronda {round_to_send}] HTTP {status_code} en envío: {str(text)[:1000]}...(truncated)")
                                return

                        # Si status_code < 400 y tenemos JSON, usarlo
                        if parsed_json is not None and isinstance(parsed_json, dict):
                            resp = parsed_json
                        else:
                            # no es dict JSON -> no intentar .get()
                            print(f"[Ronda {round_to_send}] Respuesta inesperada del driver (no JSON dict): {repr(text)[:1000]}...(truncated)")
                            return

                    # Si no es un dict ya parseado, no intentar .get
                    if not isinstance(resp, dict):
                        print(f"[Ronda {round_to_send}] Respuesta inesperada del driver (no dict): {repr(resp)[:1000]}...(truncated)")
                        return

                    # Respuesta valida (dict) -> usar normalmente
                    status = resp.get("status", "<sin respuesta>")
                    print(f"[Ronda {round_to_send}] Fragmento {frag['number_fragment']}/{frag['total_fragments']} enviado: {status}")

                    # Guardar la última respuesta POST válida (puede contener la agregación)
                    last_post_resp = resp

            except RetryRoundException:
                # Se actualizó round_to_send por el servidor -> reintentar el while True (volver a enviar la ronda correcta)
                continue

            # ----- Si el servidor ya devolvió la agregación en la respuesta POST, aplicarla ahora -----
            if isinstance(last_post_resp, dict) and last_post_resp.get("status") == "continue" and last_post_resp.get("round") == round_to_send:
                try:
                    print(f"[Ronda {round_to_send}] Agregación recibida en POST, aplicando pesos sin polling.")
                    new_w = self.decrypt_weights(last_post_resp.get("weights"))
                    self.model_handler.set_weights(new_w)
                    print(f"[Ronda {round_to_send}] Sincronización completada (POST).")
                    return
                except Exception as e:
                    print(f"[Ronda {round_to_send}] Error aplicando agregación recibida en POST: {e}")
                    pass

            # polling GET con nonce/hmac para recibir agregación
            start = time.time()
            while True:
                nonce, mac = self.generate_nonce_and_hmac()
                try:
                    resp = await self.driver.receive(
                        "send", self.client_id, self.password,
                        extra_params={"nonce": nonce, "nonce_hmac": mac, "round": round_to_send},
                        timeout=300  # timeout aumentado a 300s
                    )
                except Exception as e:
                    print(f"[Ronda {round_to_send}] Excepción recibiendo agregación: {e}")
                    await asyncio.sleep(2)
                    continue
                try:
                    print(f"[Ronda {round_to_send}] RAW receive -> {repr(resp)[:500]}")  # corta a 500 chars
                except Exception:
                    print(f"[Ronda {round_to_send}] RAW receive -> <no repr available>")

                if resp is None:
                    print(f"[Ronda {round_to_send}] Sin respuesta en receive(), reintentando…")
                    await asyncio.sleep(2)
                    continue

                # --- Normalizar respuesta HTTP-like (Response) a dict si aplica ---
                if hasattr(resp, "status_code"):
                    status_code = getattr(resp, "status_code")
                    text = getattr(resp, "text", "")
                    parsed_json = None
                    try:
                        if hasattr(resp, "json"):
                            parsed_json = resp.json()
                        else:
                            parsed_json = json.loads(text) if text else None
                    except Exception:
                        parsed_json = None

                    if status_code >= 400:
                        # mostrar error y reintentar (o salir según el caso)
                        if isinstance(parsed_json, dict) and "message" in parsed_json:
                            print(f"[Ronda {round_to_send}] HTTP {status_code} en receive(): {safe_short(parsed_json)}")
                        else:
                            print(f"[Ronda {round_to_send}] HTTP {status_code} en receive(): {str(text)[:1000]}...(truncated)")
                        await asyncio.sleep(2)
                        continue

                    if isinstance(parsed_json, dict):
                        resp = parsed_json
                    else:
                        # No es JSON dict -> mostrar y reintentar
                        print(f"[Ronda {round_to_send}] receive() retornó HTTP no-JSON: {repr(text)[:1000]}...(truncated)")
                        await asyncio.sleep(2)
                        continue
                # --- fin normalización ---

                # Ahora resp es un dict (o similar) como antes
                if resp.get("status") == "continue" and resp.get("round") == round_to_send:
                    try:
                        new_w = self.decrypt_weights(resp.get("weights"))
                        self.model_handler.set_weights(new_w)
                        print(f"[Ronda {round_to_send}] Sincronización completada (GET).")
                        return
                    except Exception as e:
                        print(f"[Ronda {round_to_send}] Error aplicando pesos desde GET: {e}")
                        await asyncio.sleep(2)
                        continue

                elif resp.get("status") == "error" and "Se esperaba ronda" in resp.get("message", ""):
                    expected = int(resp["message"].split()[-1])
                    print(f"Servidor espera ronda {expected}, actualizando ronda y reintentando...")
                    round_to_send = expected
                    break  # sale del polling y vuelve a enviar

                else:
                    # status distinto a continue -> mostrar info y seguir esperando
                    print(f"[Ronda {round_to_send}] polling: {safe_short(resp)}")
                    await asyncio.sleep(2)
                    continue
                
    def _train_val_split(self, x, y, ratio=0.8):
        n = len(x)
        idx = np.random.permutation(n)
        split = int(n * ratio)

        # evitar errores con tamaños muy pequeños
        if split == 0: split = 1
        if split >= n: split = n - 1 # para que quede al menos 1 en val

        train_idx = idx[:split]
        val_idx = idx[split:]

        return (x[train_idx], y[train_idx]), (x[val_idx], y[val_idx])
    
    
    def _eval(self, x, y, tag):
        if len(x) == 0:
            print(f"[{self.client_id}] {tag}: sin muestras.")
            return None, None

        loss, acc = self.model_handler.evaluate(x, y)
        print(f"[{self.client_id}] {tag}: loss={loss:.4f}, acc={acc:.4f}")
        return loss, acc

# ----- MÉTODO RUN CON DATASET COMPLETO Y SPLIT ENTRE CLIENTES -----
    async def run(self) -> None:
        total_start = time.time()
        await self.wait_ready()

        # --- cargar test global UNA sola vez ---
        x_test_global, y_test_global = self.model_handler.load_test_data(None)

        # --- cargar test por rangos de TODOS los clientes ---
        test_by_range = {}
        raw_ranges = os.getenv("CLIENT_RANGES", "")
        if raw_ranges:
            range_strs = [r.strip() for r in raw_ranges.split(",")]
            for cid, rs in zip(client_ids, range_strs):
                s, e = map(int, rs.split("-"))
                rg = range(s, e + 1)
                xt, yt = self.model_handler.load_test_data(rg) # cargar dataset en funcion de los rangos
                test_by_range[cid] = (xt, yt) 

        # --- memoria para validaciones acumuladas ---
        all_validations = {}

        r = 1
        while r <= NUM_ROUNDS:

            # =========================================================
            # CARGA DEL DATASET COMPLETO PARA TODOS LOS CLIENTES
            # =========================================================
            x, y = self.model_handler.load_data(NUM_SAMPLES, None)

            # split train/val, antes el split solo afectaba a los datos del rango asignado al cliente
            (tr_x_full, tr_y_full), (ev_x, ev_y) = self._train_val_split(x, y, ratio=0.8)

            # repartir mitad de train a este cliente
            n_train = len(tr_x_full)
            half = n_train // 2
            seed = sum(ord(c) for c in self.client_id) # tomar una porción diferente del dataset
            rng = np.random.default_rng(seed)
            indices = rng.permutation(n_train) # mezclar los índices de entrenamiento, ordenados
            tr_x = tr_x_full[indices[:half]] # selecciona la primera mitad de la mezcla
            tr_y = tr_y_full[indices[:half]] 

            print(f"[{self.client_id}] Round {r} -> train={len(tr_x)}, val={len(ev_x)}, usando todo el dataset")

            # ---- guardar validación para combinarlas luego ----
            all_validations[self.client_id] = (ev_x, ev_y)

            # =========================================================
            # ENTRENAMIENTO LOCAL SOLO CON train_split
            # =========================================================
            round_start = time.time()
            self.model_handler.train(tr_x, tr_y, epochs=EPOCHS, round_num=r)
            print(f"[{self.client_id}] Training time: {time.time() - round_start:.2f}s")

            # =========================================================
            # SINCRONIZACIÓN DE PESOS
            # =========================================================
            before = r
            await self.sync_round(r)
            if before == r:
                r += 1

            # =========================================================
            # EVALUACIONES POST-RONDA'
            # =========================================================
            print("\n--- Evaluaciones post-ronda ---")

            # A) Validación local
            self._eval(ev_x, ev_y, "Validación local")

            # B) Test global
            self._eval(x_test_global, y_test_global, "Test global")

            # C) Test por rangos
            for cid in test_by_range:
                xt, yt = test_by_range[cid]
                self._eval(xt, yt, f"Test del rango de {cid}")

            # D) Validación extendida (otras validaciones)
            if len(all_validations) > 1:
                evX = [all_validations[c][0] for c in all_validations if c != self.client_id] # extraer datos X
                evY = [all_validations[c][1] for c in all_validations if c != self.client_id]

                if evX:
                    evX = np.concatenate(evX, axis=0) # filas
                    evY = np.concatenate(evY, axis=0) # etiquetas
                    self._eval(evX, evY, "Validación combinada (otras validaciones)")
                    # evaluar el modelo del cliente usando los datos de validación combinados de los otros clientes



if __name__ == "__main__":
    client = EncryptedClient(THIS_CLIENT, pwd, client_range)
    asyncio.run(client.run())