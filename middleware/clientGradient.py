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

# SHARE_MODE: elegir si se comparte 'weights' o 'grads'
SHARE_MODE = os.getenv("SHARE_MODE", "weights").lower()
if SHARE_MODE not in ("weights", "grads"):
    raise ValueError("SHARE_MODE debe ser 'weights' o 'grads' en .env")

# Parámetros locales para el cálculo de gradientes y entrenamiento por pasos
LOCAL_STEPS = int(os.getenv("LOCAL_STEPS", "1"))            # número de pasos locales (mini-batch updates)
LOCAL_BATCH_SIZE = int(os.getenv("LOCAL_BATCH_SIZE", "32"))
LOCAL_LEARNING_RATE = float(os.getenv("LOCAL_LEARNING_RATE", "1.0"))

# KEY usado por HttpsDriver: si tu driver necesita raw bytes, lo tomamos del FERNET_KEY o de KEY explícita.
KEY_env = os.getenv("KEY")
if KEY_env:
    KEY = KEY_env.encode()
else:
    # si no se proporcionó KEY, usamos la misma clave Fernet (ya validada)
    KEY = FERNET_KEY.encode()

# Dinámico modelo (se mantiene la lógica)
module_map = {"mnist": "FederatedModelMNIST", "clinical": "FederatedModelClinical", "keras":"FederatedModelKeras", "database":"FederatedModelDatabase", "tensorflow":"FederatedModelTensorFlow", "dim":"FederatedModelDim"}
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
        
        # --- NUEVO: ruido adicional para gradientes ---
        # Se controla por variable .env GRADIENT_NOISE_STD (float). 0.0 = desactivado.
        try:
            self.gradient_noise_std = float(os.getenv("GRADIENT_NOISE_STD", "0.0"))
        except Exception:
            raise ValueError("GRADIENT_NOISE_STD debe ser float en .env")

    def generate_nonce_and_hmac(self):
        nonce = secrets.token_hex(16)
        mac   = hmac.new(self.password.encode(), nonce.encode(), hashlib.sha256).hexdigest()
        return nonce, mac

    def _apply_dp(self, tensors: List[np.ndarray]) -> List[np.ndarray]:
        """Aplica DP (Gaussian o Laplace) a una lista de arrays (puede ser pesos o gradientes)."""
        dp_tensors = []
        sigma = None
        if dp_mechanism == "gaussian":
            sigma = dp_clip_norm * math.sqrt(2 * math.log(1.25 / dp_delta)) / dp_epsilon
        for t in tensors:
            flat = t.flatten()
            norm = np.linalg.norm(flat, 2)
            if norm > dp_clip_norm:
                flat = flat * (dp_clip_norm / norm)
            if dp_mechanism == "gaussian":
                noise = np.random.normal(0, sigma, flat.shape)
            else:
                b = dp_clip_norm / dp_epsilon
                noise = np.random.laplace(0, b, flat.shape)
            dp_tensors.append((flat + noise).astype(np.float32).reshape(t.shape))
        return dp_tensors
    
    def _apply_gradient_noise(self, grads: List[np.ndarray]) -> List[np.ndarray]:
        """
        Añade ruido Gaussiano N(0, self.gradient_noise_std)
        a cada gradiente si gradient_noise_std > 0.
        """
        if self.gradient_noise_std <= 0.0:
            return grads

        noisy = []
        for g in grads:
            g = g.astype(np.float32)
            noise = np.random.normal(
                loc=0.0,
                scale=self.gradient_noise_std,
                size=g.shape
            ).astype(np.float32)
            noisy.append((g + noise).astype(np.float32))

        print(f"[{self.client_id}] Added Gaussian noise to gradients (std={self.gradient_noise_std})")
        return noisy

    # -------------------- NUEVOS MÉTODOS: gradientes --------------------
    def _compute_gradients_via_weight_diff(self, old_weights: List[np.ndarray], new_weights: List[np.ndarray]) -> List[np.ndarray]:
        """
        Estimamos gradientes como (old - new)/LOCAL_LEARNING_RATE.
          w_new = w_old - lr * grad_est
        por tanto grad_est = (w_old - w_new) / lr
        """
        grads = []
        for wo, wn in zip(old_weights, new_weights): # wo, pesos antes; wn, pesos después
            grads.append(((wo - wn) / LOCAL_LEARNING_RATE).astype(np.float32)) # gradiente estimado por capa
        return grads

    def get_gradients(self, tr_x: np.ndarray, tr_y: np.ndarray, epochs: int = EPOCHS, steps: int = LOCAL_STEPS, batch_size: int = LOCAL_BATCH_SIZE, lr: float = None) -> List[np.ndarray]:
        """Entrena localmente (solo para estimar gradientes) y devuelve gradientes estimados.
        IMPORTANT: Restauramos los pesos originales para que el cliente siga teniendo W_t.
        """
        if lr is None:
            lr = LOCAL_LEARNING_RATE

        # Guardar pesos iniciales (W_t), old_w = modelo global actual
        old_w = [w.copy() for w in self.model_handler.get_weights()]

        # Intentar usar un método nativo si existe (más exacto), y si el modelo puede
        if hasattr(self.model_handler, "get_gradients") and callable(getattr(self.model_handler, "get_gradients")):
            try:
                grads = self.model_handler.get_gradients(tr_x, tr_y, batch_size=batch_size, epochs=epochs)
                # si el handler devuelve grads directamente, restaurar pesos (no deberían haber cambiado)
                try:
                    self.model_handler.set_weights(old_w)
                except Exception:
                    pass
                return grads
            except Exception:
                # caemos al método por diferencia
                pass

        # Si no hay get_gradients nativo, usamos la estimación por diferencia
        try:
            # Entrenamiento local (esto puede cambiar pesos a W_new)
            try:
                self.model_handler.train(tr_x, tr_y, epochs=epochs, round_num=None, steps=steps, batch_size=batch_size)
            except TypeError:
                self.model_handler.train(tr_x, tr_y, epochs=epochs, round_num=None) # entrenar modelo solo con datos locales

            new_w = self.model_handler.get_weights() # leer pesos tras entrenar
            # grad_est = (W_old - W_new) / lr
            # mirar esta parte de la formula
            grads = []
            for wo, wn in zip(old_w, new_w):
                grads.append(((wo - wn) / lr).astype(np.float32)) # estimar gradientes
        finally:
            # Restaurar los pesos originales (W_t) para que la aplicación de la agregación sea coherente
            try:
                self.model_handler.set_weights(old_w)
            except Exception as e:
                print(f"[{self.client_id}] WARNING: no se pudieron restaurar pesos originales tras estimar gradientes: {e}")

        return grads


    def apply_gradients(self, agg_grads: List[np.ndarray], learning_rate: float = LOCAL_LEARNING_RATE):
        """Aplica gradientes agregados al modelo local: w <- w - lr * grad"""
        # normalize input
        agg = []
        for g in agg_grads:
            if isinstance(g, np.ndarray):
                agg.append(g.astype(np.float32))
            elif isinstance(g, (list, tuple)):
                agg.append(np.array(g, dtype=np.float32))
            else:
                raise TypeError(f"Unsupported gradient type: {type(g)}")

        cur_w = self.model_handler.get_weights()
        if len(cur_w) != len(agg):
            raise ValueError(f"Gradient length {len(agg)} != model layers {len(cur_w)}")

        new_w = []
        for w, g in zip(cur_w, agg):
            new_w.append((w - learning_rate * g).astype(np.float32)) # actualizar pesos
        self.model_handler.set_weights(new_w)


    # ------------------------------------------------------------------

    def encrypt_updates(self, updates: List[np.ndarray], payload_type: str = "weights"):
        """Serializa y cifra (o aplica DP) a una lista de arrays (pesos o gradientes).
        Devuelve un dict similar al anterior encrypt_weights pero con campo 'payload_type' indicando 'weights' o 'grads'.
        """
        authoritative = self.server_encryption_mode or self.local_encryption_mode
        if authoritative == 'simple':
            authoritative = 'normal'

        apply_local_dp = False
        if authoritative == 'dp':
            apply_local_dp = False
            print(f"[{self.client_id}] Server authoritative mode=dp -> skipping local DP")
        else:
            apply_local_dp = (self.local_encryption_mode == 'dp')
            if apply_local_dp:
                print(f"[{self.client_id}] Applying local DP before encrypting (local_encryption_mode=dp)")

        if apply_local_dp:
            updates_to_send = self._apply_dp(updates)
        else:
            updates_to_send = updates
        
        # --- NUEVO: añadir ruido si estamos enviando gradientes ---
        if payload_type == "grads":
            # Evitamos doble ruido si ya estamos en modo DP local
            if not apply_local_dp:
                updates_to_send = self._apply_gradient_noise(updates_to_send)

        # Debug: summary
        for i, u in enumerate(updates_to_send):
            try:
                print(f"[{self.client_id}] Update {payload_type} layer {i}: mean={np.mean(u):.6f}, std={np.std(u):.6f}, shape={u.shape}")
            except Exception:
                print(f"[{self.client_id}] Update {payload_type} layer {i}: (shape={u.shape})")

        shapes = [list(u.shape) for u in updates_to_send]
        sizes = [u.size for u in updates_to_send]

        if authoritative == "homomorphic" or ENCRYPTION_MODE == "homomorphic":
            enc_vectors = []
            chunk_size = 50000
            for u in updates_to_send:
                flat = u.flatten().astype(np.float64)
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
                "mode": "homomorphic",
                "payload_type": payload_type
            }

        # Para modos 'normal' y 'dp' empaquetar como blob de float32
        raw = b"".join([u.astype(np.float32).tobytes() for u in updates_to_send])

        if authoritative == "normal":
            token = self.cipher.encrypt(raw)
            data_b64 = base64.b64encode(token).decode("utf-8")
            return {"shapes": shapes, "data": data_b64, "mode": "normal", "payload_type": payload_type}
        else:
            data_b64 = base64.b64encode(raw).decode("utf-8")
            return {"shapes": shapes, "data": data_b64, "mode": "dp", "payload_type": payload_type}

    def decrypt_updates(self, enc):
        """Deserializa y descifra un payload que contiene 'weights' o 'grads'.
        Devuelve dict: {"payload_type": ..., "tensors": [...]}
        """
        payload_type = enc.get("payload_type", "weights")
        mode = enc.get("mode", ENCRYPTION_MODE)
        tensors = []

        if mode != "homomorphic":
            raw_b64 = enc["data"]
            raw = base64.b64decode(raw_b64)

            if mode == "normal":
                try:
                    raw = self.cipher.decrypt(raw)
                except InvalidToken:
                    raise ValueError("No se pudo desencriptar el payload con la clave Fernet configurada")

            offset = 0
            for shape in enc["shapes"]:
                size = int(np.prod(shape))
                bytes_len = size * 4  # float32
                chunk = raw[offset:offset + bytes_len]
                arr = np.frombuffer(chunk, dtype=np.float32).reshape(shape)
                tensors.append(arr)
                offset += bytes_len

            for i, t in enumerate(tensors):
                try:
                    print(f"[{self.client_id}] {payload_type} descifrado capa {i}: mean={np.mean(t):.6f}, std={np.std(t):.6f}")
                except Exception:
                    print(f"[{self.client_id}] {payload_type} descifrado capa {i}: (shape={t.shape})")

            return {"payload_type": payload_type, "tensors": tensors}

        # Homomorphic
        chunk_size = enc["chunk_size"]
        shapes = enc["shapes"]
        sizes = enc["sizes"]
        data = enc["data"]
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
            tensors.append(arr)

        return {"payload_type": payload_type, "tensors": tensors}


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
                    "mode": "homomorphic",
                    "payload_type": enc.get("payload_type", "weights")
                })
            return frags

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
                "shapes": enc["shapes"],
                "mode": enc.get("mode", "normal"),
                "payload_type": enc.get("payload_type", "weights")
            })
        return frags

    # --- el resto de métodos (wait_ready, sync_round, run) adaptados para gradients/weights ---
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
            # Según SHARE_MODE preparamos updates = gradientes o pesos
            if SHARE_MODE == "grads":
                # asumimos que antes de sync_round ya se entrenó localmente y tenemos gradients preparados
                # pero en este diseño calculamos gradientes aquí: caller (run) debe pasar tr_x/tr_y
                print(f"[{self.client_id}] Preparing gradients for round {round_to_send}")
                # el "run" llama a get_gradients y luego setea estas variables en self._last_local_gradients
                updates = getattr(self, "_last_local_gradients", None)
                if updates is None:
                    raise RuntimeError("No local gradients computed. Call get_gradients() before sync_round().")
                enc = self.encrypt_updates(updates, payload_type="grads")
            else:
                weights = self.model_handler.get_weights()
                enc = self.encrypt_updates(weights, payload_type="weights")

            frags = self.fragment(enc)

            last_post_resp = None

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

                    if resp is None:
                        print(f"[Ronda {round_to_send}] No se recibió respuesta del servidor. Abortando ronda.")
                        return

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
                            if isinstance(parsed_json, dict) and "message" in parsed_json:
                                msg = parsed_json.get("message", "")
                                print(f"[Ronda {round_to_send}] HTTP {status_code} en envío: {safe_short(parsed_json)}")
                                if "Se esperaba ronda" in msg:
                                    try:
                                        expected = int(msg.split()[-1])
                                        print(f"[Ronda {round_to_send}] Servidor espera ronda {expected}, actualizando ronda y reintentando...")
                                        round_to_send = expected
                                        raise RetryRoundException()
                                    except ValueError:
                                        return
                            else:
                                print(f"[Ronda {round_to_send}] HTTP {status_code} en envío: {str(text)[:1000]}...(truncated)")
                                return

                        if parsed_json is not None and isinstance(parsed_json, dict):
                            resp = parsed_json
                        else:
                            print(f"[Ronda {round_to_send}] Respuesta inesperada del driver (no JSON dict): {repr(text)[:1000]}...(truncated)")
                            return

                    if not isinstance(resp, dict):
                        print(f"[Ronda {round_to_send}] Respuesta inesperada del driver (no dict): {repr(resp)[:1000]}...(truncated)")
                        return

                    status = resp.get("status", "<sin respuesta>")
                    print(f"[Ronda {round_to_send}] Fragmento {frag['number_fragment']}/{frag['total_fragments']} enviado: {status}")

                    last_post_resp = resp

            except RetryRoundException:
                continue

            # Si el servidor devolvió la agregación en la respuesta POST
            if isinstance(last_post_resp, dict) and last_post_resp.get("status") == "continue" and last_post_resp.get("round") == round_to_send:
                try:
                    print(f"[Ronda {round_to_send}] Agregación recibida en POST, aplicando actualizaciones sin polling.")
                    dec = self.decrypt_updates(last_post_resp.get("weights"))  # ahora devuelve dict
                    payload_type = dec.get("payload_type", "weights")
                    updates = dec.get("tensors", [])

                    # Sanity check: comprobar que shapes coinciden con model weights
                    model_shapes = [list(w.shape) for w in self.model_handler.get_weights()]
                    if len(updates) != len(model_shapes):
                        raise ValueError(f"Received update length {len(updates)} != model layers {len(model_shapes)}")

                    for u, ms in zip(updates, model_shapes):
                        if list(u.shape) != list(ms):
                            raise ValueError(f"Shape mismatch on layer: received {list(u.shape)} expected {ms}")

                    if payload_type == "grads":
                        # Aplica gradientes agregados
                        print(f"[{self.client_id}] Applying aggregated gradients (lr={LOCAL_LEARNING_RATE})")
                        self.apply_gradients(updates, learning_rate=LOCAL_LEARNING_RATE)
                    else:
                        # payload_type == "weights"
                        print(f"[{self.client_id}] Applying aggregated weights (set_weights)")
                        self.model_handler.set_weights(updates)

                    print(f"[Ronda {round_to_send}] Sincronización completada (POST).")
                    return
                except Exception as e:
                    print(f"[Ronda {round_to_send}] Error aplicando agregación recibida en POST: {e}")
                    pass

            # polling GET para recibir agregación
            start = time.time()
            while True:
                nonce, mac = self.generate_nonce_and_hmac()
                try:
                    resp = await self.driver.receive(
                        "send", self.client_id, self.password,
                        extra_params={"nonce": nonce, "nonce_hmac": mac, "round": round_to_send},
                        timeout=300
                    )
                except Exception as e:
                    print(f"[Ronda {round_to_send}] Excepción recibiendo agregación: {e}")
                    await asyncio.sleep(2)
                    continue
                try:
                    print(f"[Ronda {round_to_send}] RAW receive -> {repr(resp)[:500]}")
                except Exception:
                    print(f"[Ronda {round_to_send}] RAW receive -> <no repr available>")

                if resp is None:
                    print(f"[Ronda {round_to_send}] Sin respuesta en receive(), reintentando…")
                    await asyncio.sleep(2)
                    continue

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
                        if isinstance(parsed_json, dict) and "message" in parsed_json:
                            print(f"[Ronda {round_to_send}] HTTP {status_code} en receive(): {safe_short(parsed_json)}")
                        else:
                            print(f"[Ronda {round_to_send}] HTTP {status_code} en receive(): {str(text)[:1000]}...(truncated)")
                        await asyncio.sleep(2)
                        continue

                    if isinstance(parsed_json, dict):
                        resp = parsed_json
                    else:
                        print(f"[Ronda {round_to_send}] receive() retornó HTTP no-JSON: {repr(text)[:1000]}...(truncated)")
                        await asyncio.sleep(2)
                        continue

                if resp.get("status") == "continue" and resp.get("round") == round_to_send:
                    try:
                        dec = self.decrypt_updates(resp.get("weights"))  # dec es dict {"payload_type","tensors",...}
                        payload_type = dec.get("payload_type", "weights")
                        updates = dec.get("tensors", [])

                        # Sanity check: comprobar que shapes coinciden con model weights
                        model_shapes = [list(w.shape) for w in self.model_handler.get_weights()]
                        if len(updates) != len(model_shapes):
                            raise ValueError(f"Received update length {len(updates)} != model layers {len(model_shapes)}")

                        for u, ms in zip(updates, model_shapes):
                            if list(u.shape) != list(ms):
                                raise ValueError(f"Shape mismatch on layer: received {list(u.shape)} expected {ms}")

                        if payload_type == "grads":
                            print(f"[{self.client_id}] Applying aggregated gradients (lr={LOCAL_LEARNING_RATE})")
                            # ensure updates are numpy arrays of float32
                            updates = [u.astype(np.float32) if isinstance(u, np.ndarray) else np.array(u, dtype=np.float32) for u in updates]
                            self.apply_gradients(updates, learning_rate=LOCAL_LEARNING_RATE)
                        else:
                            print(f"[{self.client_id}] Applying aggregated weights (set_weights)")
                            updates = [u.astype(np.float32) if isinstance(u, np.ndarray) else np.array(u, dtype=np.float32) for u in updates]
                            self.model_handler.set_weights(updates)

                        print(f"[Ronda {round_to_send}] Sincronización completada (GET).")
                        return
                    except Exception as e:
                        print(f"[Ronda {round_to_send}] Error aplicando actualizaciones desde GET: {e}")
                        await asyncio.sleep(2)
                        continue


                elif resp.get("status") == "error" and "Se esperaba ronda" in resp.get("message", ""):
                    expected = int(resp["message"].split()[-1])
                    print(f"Servidor espera ronda {expected}, actualizando ronda y reintentando...")
                    round_to_send = expected
                    break

                else:
                    print(f"[Ronda {round_to_send}] polling: {safe_short(resp)}")
                    await asyncio.sleep(2)
                    continue

    def _train_val_split(self, x, y, ratio=0.8):
        n = len(x)
        idx = np.random.permutation(n)
        split = int(n * ratio)

        if split == 0: split = 1
        if split >= n: split = n - 1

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

# ----- MÉTODO RUN ADAPTADO PARA COMPARTIR GRADIENTES EN LUGAR DE PESOS -----
    async def run(self) -> None:
        total_start = time.time()
        await self.wait_ready()

        x_test_global, y_test_global = self.model_handler.load_test_data(None)

        test_by_range = {}
        raw_ranges = os.getenv("CLIENT_RANGES", "")
        if raw_ranges:
            range_strs = [r.strip() for r in raw_ranges.split(",")]
            for cid, rs in zip(client_ids, range_strs):
                s, e = map(int, rs.split("-"))
                rg = range(s, e + 1)
                xt, yt = self.model_handler.load_test_data(rg)
                test_by_range[cid] = (xt, yt)

        all_validations = {}

        r = 1
        while r <= NUM_ROUNDS:
            x, y = self.model_handler.load_data(NUM_SAMPLES, None)

            (tr_x_full, tr_y_full), (ev_x, ev_y) = self._train_val_split(x, y, ratio=0.8)

            n_train = len(tr_x_full)
            half = n_train // 2
            seed = sum(ord(c) for c in self.client_id)
            rng = np.random.default_rng(seed)
            indices = rng.permutation(n_train)
            tr_x = tr_x_full[indices[:half]]
            tr_y = tr_y_full[indices[:half]]

            print(f"[{self.client_id}] Round {r} -> train={len(tr_x)}, val={len(ev_x)}, usando todo el dataset")

            all_validations[self.client_id] = (ev_x, ev_y)

            # ENTRENAMIENTO LOCAL: por pasos y obtenemos gradientes si SHARE_MODE == 'grads'
            round_start = time.time()

            if SHARE_MODE == "grads":
                # computar gradientes locales (esto entrenará localmente internamente)
                grads = self.get_gradients(tr_x, tr_y, epochs=EPOCHS, steps=LOCAL_STEPS, batch_size=LOCAL_BATCH_SIZE)

                # opcional: guardar en la instancia para que sync_round los pueda enviar
                self._last_local_gradients = grads

                print(f"[{self.client_id}] Local gradient computation time: {time.time() - round_start:.2f}s")
            else:
                # si se comparten pesos, entrenamos y dejamos que sync_round tome los pesos actuales
                try:
                    self.model_handler.train(tr_x, tr_y, epochs=EPOCHS, round_num=r)
                except TypeError:
                    self.model_handler.train(tr_x, tr_y, epochs=EPOCHS, round_num=r)
                print(f"[{self.client_id}] Training time: {time.time() - round_start:.2f}s")

            before = r
            await self.sync_round(r)
            if before == r:
                r += 1

            print("\n--- Evaluaciones post-ronda ---")

            self._eval(ev_x, ev_y, "Validación local")
            self._eval(x_test_global, y_test_global, "Test global")

            for cid in test_by_range:
                xt, yt = test_by_range[cid]
                self._eval(xt, yt, f"Test del rango de {cid}")

            if len(all_validations) > 1:
                evX = [all_validations[c][0] for c in all_validations if c != self.client_id]
                evY = [all_validations[c][1] for c in all_validations if c != self.client_id]

                if evX:
                    evX = np.concatenate(evX, axis=0)
                    evY = np.concatenate(evY, axis=0)
                    self._eval(evX, evY, "Validación combinada (otras validaciones)")


if __name__ == "__main__":
    client = EncryptedClient(THIS_CLIENT, pwd, client_range)
    asyncio.run(client.run())
