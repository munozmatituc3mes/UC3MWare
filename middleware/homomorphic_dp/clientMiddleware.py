import os
import time
import asyncio
import math
import aiohttp
import httpx
import secrets
import base64
import hmac
import hashlib
from importlib import import_module
from typing import List
from HttpsDriver import HttpsDriver
import numpy as np
from cryptography.fernet import Fernet
from dotenv import load_dotenv

# ---------------------------- 
# Carga de configuración
# ----------------------------
env_path = os.path.join(os.getcwd(), 'middleware', '.env')
load_dotenv(env_path)

# CLIENT_IDS -> "client_1,client_2,..."
raw_ids = os.getenv("CLIENT_IDS", "")
client_ids = [cid.strip() for cid in raw_ids.split(",") if cid.strip()]
if not client_ids:
    raise ValueError("CLIENT_IDS no definido en .env o vacío")

# CLIENT_RANGES -> "0-4,5-9,..." (opcional)
raw_ranges = os.getenv("CLIENT_RANGES", "")
range_strs = [r.strip() for r in raw_ranges.split(",") if r.strip()]
if range_strs and len(range_strs) != len(client_ids):
    raise ValueError("CLIENT_RANGES debe tener el mismo número de elementos que CLIENT_IDS")

# MODO DE ENCRIPTACIÓN
# ENCRYPTION_MODE puede ser "simple" (solo agregación + cifrado) o "dp" (aplica DP sobre el agregado)
ENCRYPTION_MODE = os.getenv("ENCRYPTION_MODE", "dp").lower()
if ENCRYPTION_MODE not in {"simple", "dp"}:
    raise ValueError("ENCRYPTION_MODE debe ser 'simple' o 'dp'")

# Parámetros de privacidad diferencial
# DP_EPSILON: privacidad ε
# DP_DELTA: probabilidad de falla δ (solo para Gaussiano)
# DP_CLIP_NORM: norma L2 para clipping
# DP_MECHANISM: "gaussian" o "laplace"
dp_epsilon   = float(os.getenv("DP_EPSILON", "200.0"))
dp_delta     = float(os.getenv("DP_DELTA", "1e-5"))
dp_clip_norm = float(os.getenv("DP_CLIP_NORM", "2.0"))
dp_mechanism = os.getenv("DP_MECHANISM", "gaussian").lower()
if dp_mechanism not in {"gaussian", "laplace"}:
    raise ValueError("DP_MECHANISM debe ser 'gaussian' o 'laplace'")

# Credenciales y rangos de clase por cliente
USER_CREDENTIALS = {}
CLIENT_RANGES    = {}
for idx, cid in enumerate(client_ids):
    pwd = os.getenv(f"{cid.upper()}_PWD")
    if not pwd:
        raise ValueError(f"Falta {cid.upper()}_PWD en el .env")
    USER_CREDENTIALS[cid] = pwd

    if range_strs:
        s, e = map(int, range_strs[idx].split("-"))
        CLIENT_RANGES[cid] = range(s, e+1)
    else:
        CLIENT_RANGES[cid] = None

# Clave simétrica para cifrado
KEY = os.getenv("KEY")
if not KEY:
    raise ValueError("Error: KEY no encontrada en .env")
KEY = KEY.encode()

# Parámetros de entrenamiento\ nNUM_SAMPLES    = int(os.getenv("NUM_SAMPLES", "10000"))
NUM_SAMPLES    = int(os.getenv("NUM_SAMPLES", "10000"))
NUM_ROUNDS     = int(os.getenv("NUM_ROUNDS", "10"))
EPOCHS         = int(os.getenv("EPOCHS", "20"))
MODEL_TYPE     = os.getenv("MODEL_TYPE", "mnist")
SERVER_ADDRESS = os.getenv("SERVER_ADDRESS")
if not SERVER_ADDRESS:
    raise ValueError("Error: SERVER_ADDRESS no definido en .env")

# Import dinámico según MODEL_TYPE
module_map = {"mnist": "FederatedModelMNIST", "clinical": "FederatedModelClinical"}
module_name = module_map.get(MODEL_TYPE, MODEL_TYPE)
model_mod    = import_module(module_name)
FederatedModel = getattr(model_mod, "FederatedModel")

base_dir = os.path.dirname(os.path.abspath(__file__))
ca_cert_path = os.path.join(base_dir, "cert.pem")
print(f"Ruta del certificado CA: {ca_cert_path}")


class EncryptedClient:
    def __init__(self, client_id: str, password: str, class_range=None):
        self.client_id     = client_id
        self.password      = password
        self.class_range   = class_range
        self.num_samples   = NUM_SAMPLES
        self.num_rounds    = NUM_ROUNDS
        self.cipher        = Fernet(KEY)
        self.password_hash = hashlib.sha256(self.password.encode()).hexdigest()
        self.driver        = HttpsDriver(
            server_address=SERVER_ADDRESS,
            encryption_key=KEY,
            verify_ssl=True,
            ca_cert_path="c:/Users/user/ARTIFACTS/middleware/cert.pem"
        )
        self.model_handler = FederatedModel(self.client_id)
        self.max_frag_size = 10 * 1024 * 1024  # 50MB limit for fragments
        self.all_ready     = False

        # Modos de encriptación/DP
        # ENCRYPTION_MODE viene de .env ("simple" o "dp")
        # Si el servidor comunica su modo en /ready, ese será el modo que se aplique.
        self.local_encryption_mode = os.getenv("ENCRYPTION_MODE", "simple").lower()  # 'simple' o 'dp'
        if self.local_encryption_mode not in {"simple", "dp"}:
            raise ValueError("ENCRYPTION_MODE (cliente) debe ser 'simple' o 'dp'")
        self.server_encryption_mode = None  # se rellenará si el servidor lo comunica

    def filter_classes(self, x, y):
        if MODEL_TYPE != "mnist" or not self.class_range:
            return x, y
        mask = np.isin(y, self.class_range)
        return x[mask], y[mask]

    def generate_nonce_and_hmac(self):
        nonce = secrets.token_hex(32)
        hmacv = hmac.new(self.password.encode(), nonce.encode(), hashlib.sha256).hexdigest()
        return nonce, hmacv

    # DP local (se usa solo si se decide aplicar DP en cliente)
    def _apply_dp(self, weights: List[np.ndarray]) -> List[np.ndarray]:
        dp_weights = []
        if dp_mechanism == "gaussian":
            sigma = dp_clip_norm * math.sqrt(2 * math.log(1.25 / dp_delta)) / dp_epsilon
        for w in weights:
            flat = w.flatten()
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

    def encrypt_weights(self, weights: List[np.ndarray]) -> dict:
        """
        Decide whether to apply local DP before encrypting:
         - If server_encryption_mode == "dp" -> server will apply DP: skip local DP.
         - Else -> use local_encryption_mode (from env) to decide.
        """
        # Determinar el modo autoritativo: si el servidor comunicó su modo, usarlo; si no, usar local
        authoritative_mode = self.server_encryption_mode or self.local_encryption_mode

        apply_local_dp = False
        if authoritative_mode == "dp":
            # Si el servidor va a aplicar DP (authoritative 'dp'), no aplicar local DP.
            # Esto evita doble ruido, lo que fallaba antes.
            apply_local_dp = False
            print(f"[{self.client_id}] Authoritative encryption_mode='{authoritative_mode}' -> skipping local DP")
        else:
            # authoritative_mode == 'simple' -> cliente puede aplicar DP local solo si su local setting lo requiere
            apply_local_dp = (self.local_encryption_mode == "dp")
            if apply_local_dp:
                print(f"[{self.client_id}] Local ENCRYPTION_MODE=dp -> applying local DP before encrypting")
            else:
                print(f"[{self.client_id}] No DP applied locally (ENCRYPTION_MODE=simple)")

        if apply_local_dp:
            dp_w = self._apply_dp(weights)
        else:
            dp_w = weights

        # Debug antes de encriptar
        for i, w in enumerate(dp_w):
            try:
                print(f"[{self.client_id}] Peso antes cifrado capa {i}: mean={np.mean(w):.6f}, std={np.std(w):.6f}")
            except Exception:
                print(f"[{self.client_id}] Peso antes cifrado capa {i}: (shape={w.shape})")

        shapes, raw = [], b""
        for w in dp_w:
            shapes.append(list(w.shape))
            raw += w.tobytes()
        encrypted = self.cipher.encrypt(raw)
        return {"shapes": shapes, "data": base64.b64encode(encrypted).decode()}

    def decrypt_weights(self, enc: dict) -> List[np.ndarray]:
        shapes = enc["shapes"]
        token  = base64.b64decode(enc["data"])
        raw    = self.cipher.decrypt(token)
        arrays, offset = [], 0
        for shape in shapes:
            size = int(np.prod(shape)) * np.dtype(np.float32).itemsize
            arr  = np.frombuffer(raw[offset:offset+size], dtype=np.float32).reshape(shape)
            arrays.append(arr)
            offset += size

        # Debug print después de descifrar
        for i, w in enumerate(arrays):
            try:
                print(f"[{self.client_id}] Peso descifrado capa {i}: mean={np.mean(w):.6f}, std={np.std(w):.6f}")
            except Exception:
                print(f"[{self.client_id}] Peso descifrado capa {i}: (shape={w.shape})")
        return arrays

    def fragment_encrypted(self, enc: dict) -> List[dict]:
        data = enc["data"]
        total = len(data)
        nfrag = -(-total // self.max_frag_size)
        frags = []
        for i in range(nfrag):
            frag = {
                "fragment": data[i*self.max_frag_size:(i+1)*self.max_frag_size],
                "number_fragment": i+1,
                "total_fragments": nfrag
            }
            if i == 0:
                frag["shapes"] = enc["shapes"]
            frags.append(frag)
        return frags

    async def wait_until_ready(self, timeout=60):
        start = time.time()
        while not self.all_ready and time.time() - start < timeout:
            nonce, hmacv = self.generate_nonce_and_hmac()
            payload = {
                "client_id": self.client_id,
                "password_hash": self.password_hash,
                "nonce": nonce,
                "nonce_hmac": hmacv
            }
            resp = await self.driver.send("ready", payload, self.client_id, self.password)
            if resp:
                if resp.get("status") == "all_ready":
                    # Guardar modo de encriptación del servidor
                    serv_mode = resp.get("encryption_mode") or resp.get("encryption_mode_server") or None
                    if serv_mode:
                        serv_mode = serv_mode.lower()
                        if serv_mode in {"simple", "dp"}:
                            self.server_encryption_mode = serv_mode
                            print(f"[{self.client_id}] Server encryption_mode reported: {serv_mode}")
                    else:
                        self.server_encryption_mode = None
                        print(f"[{self.client_id}] Server did not report encryption_mode; using local ENCRYPTION_MODE='{self.local_encryption_mode}' as fallback")
                    
                    # Mensaje claro cuando todos los clientes están listos
                    print(f"[{self.client_id}] Todos los clientes están listos para comenzar el entrenamiento.")
                    self.all_ready = True
                else:
                    print(f"[{self.client_id}] Esperando a que todos los clientes estén listos...")
            await asyncio.sleep(2)


    async def sync_round(self, rnd):
            # Obtener pesos locales
            weights = self.model_handler.get_weights()
            enc = self.encrypt_weights(weights)
            frags = self.fragment_encrypted(enc)

            last_resp = None

            # Enviar todos los fragmentos (y comprobar si la respuesta POST ya trae la agregación)
            for frag in frags:
                print(f"[{self.client_id}] Enviando fragmento {frag['number_fragment']}/{frag['total_fragments']}")
                nonce, hmacv = self.generate_nonce_and_hmac()
                payload = {
                    "client_id": self.client_id,
                    "password_hash": self.password_hash,
                    "nonce": nonce,
                    "nonce_hmac": hmacv,
                    "round": rnd,
                    "weights_fragment": frag
                }
                resp = await self.driver.send("send", payload, self.client_id, self.password)
                last_resp = resp
                print(f"[{self.client_id}] Fragmento {frag['number_fragment']} enviado, respuesta POST recibida: {bool(resp)}")
                await asyncio.sleep(0.5)  # pequeño delay entre fragmentos

            # Si la última POST devolvió la agregación, procesarla ya
            if last_resp:
                status = last_resp.get("status")
                if status == "continue" and last_resp.get("round") == rnd and "weights" in last_resp:
                    agg = self.decrypt_weights(last_resp["weights"])
                    self.model_handler.set_weights(agg)
                    print(f"[{self.client_id}] Ronda {rnd} completada (vía POST), pesos agregados recibidos.")
                    return

            # Si no, hacer polling GET hasta recibir la agregación para la ronda
            got_weights = False
            while not got_weights:
                nonce, hmacv = self.generate_nonce_and_hmac()
                extra = {
                    "round": rnd,
                    "nonce": nonce,
                    "nonce_hmac": hmacv,
                    "password_hash": self.password_hash
                }
                resp = await self.driver.receive("send", self.client_id, self.password, extra_params=extra)
                if resp:
                    status = resp.get("status")
                    if status == "continue" and resp.get("round") == rnd and "weights" in resp:
                        agg = self.decrypt_weights(resp["weights"])
                        self.model_handler.set_weights(agg)
                        print(f"[{self.client_id}] Ronda {rnd} completada (vía GET), pesos agregados recibidos.")
                        got_weights = True
                    elif status == "waiting":
                        await asyncio.sleep(1)
                    elif status == "done":
                        print(f"[{self.client_id}] Entrenamiento finalizado en ronda {rnd}.")
                        got_weights = True
                else:
                    # receive() devolvió None o falló: backoff
                    print(f"[{self.client_id}] receive() devolvió None o falló; reintentando con backoff...")
                    await asyncio.sleep(2)


    async def wait_for_round_response(self, rnd, timeout=30):
        start, got = time.time(), False
        while time.time() - start < timeout and not got:
            nonce, hmacv = self.generate_nonce_and_hmac()
            extra = {
                "round": rnd,
                "nonce": nonce,
                "nonce_hmac": hmacv,
                "password_hash": self.password_hash
            }
            resp = await self.driver.receive("send", self.client_id, self.password, extra_params=extra)
            if not resp:
                await asyncio.sleep(2)
                continue
            status = resp.get("status")
            if status == "waiting":
                await asyncio.sleep(2)
                continue
            if status == "timeout":
                print(f"[{self.client_id}] receive() timeout.")
                break
            if status == "continue" and resp.get("round") == rnd:
                if "weights" in resp:
                    agg = self.decrypt_weights(resp["weights"])
                    print(f"[{self.client_id}] Pesos recibidos agregados (wait):")
                    for i, w in enumerate(agg):
                        try:
                            print(f" Capa {i}: mean={np.mean(w):.6f}, std={np.std(w):.6f}")
                        except Exception:
                            print(f" Capa {i}: (shape={w.shape})")
                    self.model_handler.set_weights(agg)
                got = True
                break
            if status == "done":
                print(f"[{self.client_id}] Entrenamiento finalizado.")
                break
            await asyncio.sleep(2)


    async def train_and_sync(self):
        for rnd in range(1, self.num_rounds + 1):
            x, y = self.model_handler.load_data(self.num_samples, self.class_range)
            if MODEL_TYPE == "mnist":
                x, y = self.filter_classes(x, y)
            await self.model_handler.train(x, y, round_num=rnd, epochs=EPOCHS)
            await self.sync_round(rnd)

    async def run(self):
        await self.wait_until_ready()
        await self.train_and_sync()
        # sync_round ya bloquea hasta recibir la agregación para cada ronda,
        # no hace falta polling aquí
        print(f"[{self.client_id}] Evaluando modelo final...")
        x_test, y_test = self.model_handler.load_test_data(self.class_range)
        self.model_handler.evaluate(x_test, y_test)


async def run_all():
    clients = [EncryptedClient(cid, USER_CREDENTIALS[cid], CLIENT_RANGES[cid]) for cid in client_ids]
    await asyncio.gather(*(client.run() for client in clients))
    

if __name__ == "__main__":
    asyncio.run(run_all())
    print("Todos los clientes han terminado.")
    
    
    

