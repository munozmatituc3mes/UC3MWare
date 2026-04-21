import os
import sys
import time
import asyncio
import math
import tenseal as ts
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
# Carga de configuración .env
# ----------------------------
env_path = os.path.join(os.getcwd(), 'middleware', '.env')
load_dotenv(env_path)

# Lista de clientes permitidos
raw_ids = os.getenv("CLIENT_IDS", "")
client_ids = [cid.strip() for cid in raw_ids.split(",") if cid.strip()]
if not client_ids:
    raise ValueError("CLIENT_IDS no definido en .env")

# Recibo client_id por argumento
if len(sys.argv) != 2 or sys.argv[1] not in client_ids:
    print(f"Uso: python {sys.argv[0]} <client_id>")
    print(f"client_id válido: {client_ids}")
    sys.exit(1)
THIS_CLIENT = sys.argv[1]

# Carga su contraseña y rango
pwd = os.getenv(f"{THIS_CLIENT.upper()}_PWD")
if not pwd:
    raise ValueError(f"Falta {THIS_CLIENT.upper()}_PWD en .env")
client_range = None
raw_ranges = os.getenv("CLIENT_RANGES", "")
range_strs = [r.strip() for r in raw_ranges.split(",") if r.strip()]
if range_strs:
    idx = client_ids.index(THIS_CLIENT)
    s,e = map(int, range_strs[idx].split("-"))
    client_range = range(s, e+1)

# Otros parámetros
dp_epsilon   = float(os.getenv("DP_EPSILON", "10.0"))
dp_delta     = float(os.getenv("DP_DELTA", "1e-5"))
dp_clip_norm = float(os.getenv("DP_CLIP_NORM", "2.0"))
dp_mechanism = os.getenv("DP_MECHANISM", "gaussian").lower()
KEY          = os.getenv("KEY", "").encode()
NUM_SAMPLES  = int(os.getenv("NUM_SAMPLES", "10000"))
NUM_ROUNDS   = int(os.getenv("NUM_ROUNDS", "10"))
EPOCHS       = int(os.getenv("EPOCHS", "20"))
MODEL_TYPE   = os.getenv("MODEL_TYPE", "mnist")
SERVER_ADDR  = os.getenv("SERVER_ADDRESS")
if not SERVER_ADDR:
    raise ValueError("SERVER_ADDRESS no definidos en .env")
ENCRYPTION_MODE = os.getenv("ENCRYPTION_MODE", "homomorphic")   # opciones: dp, normal, homomorphic
if ENCRYPTION_MODE not in ["dp", "normal", "homomorphic"]:
    raise ValueError("ENCRYPTION_MODE debe ser 'dp', 'simple' o 'homomorphic'")


# Dinámico modelo
module_map = {"mnist": "FederatedModelMNIST", "clinical": "FederatedModelClinical"}
mod_name   = module_map.get(MODEL_TYPE, MODEL_TYPE)
FederatedModel = getattr(import_module(mod_name), "FederatedModel")

# Ruta CA
base_dir     = os.path.dirname(os.path.abspath(__file__))
ca_cert_path = os.path.join(base_dir, "cert.pem")

class EncryptedClient:
    def __init__(self, client_id, password, class_range):
        self.client_id     = client_id
        self.password      = password
        self.class_range   = class_range
        self.password_hash = hashlib.sha256(password.encode()).hexdigest()
        self.cipher        = Fernet(KEY)
        self.driver        = HttpsDriver(
            server_address=SERVER_ADDR,
            encryption_key=KEY,
            verify_ssl=True,
            ca_cert_path=ca_cert_path
        )
        # Agregar inicialización para cifrado homomórfico
        if ENCRYPTION_MODE == "homomorphic":
            self.he_context = ts.context(
                ts.SCHEME_TYPE.CKKS,
                poly_modulus_degree=8192,
                coeff_mod_bit_sizes=[60, 40, 40, 60]
            )
            self.he_context.generate_galois_keys()
            self.he_context.generate_relin_keys()
            self.he_context.global_scale = 2**40
        self.model_handler = FederatedModel(client_id)
        self.max_frag_size = 200 * 1024 * 1024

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
                flat *= (dp_clip_norm / norm)
            if dp_mechanism == "gaussian":
                noise = np.random.normal(0, sigma, flat.shape)
            else:
                b = dp_clip_norm / dp_epsilon
                noise = np.random.laplace(0, b, flat.shape)
            dp_w.append((flat + noise).astype(np.float32).reshape(w.shape))
        return dp_w

    def encrypt_weights(self, weights: List[np.ndarray]):
        shapes = [list(w.shape) for w in weights]
        sizes = [w.size for w in weights]  # número de elementos por capa

        if ENCRYPTION_MODE == "dp":
            weights = self._apply_dp(weights)

        if ENCRYPTION_MODE == "homomorphic":
            enc_vectors = []
            chunk_size = 50000  # por ejemplo

            for w in weights:
                flat = w.flatten().astype(np.float64)
                for i in range(0, len(flat), chunk_size):
                    chunk = flat[i:i+chunk_size]
                    vec_enc = ts.ckks_vector(self.he_context, chunk)
                    ser = vec_enc.serialize()
                    b64 = base64.b64encode(ser).decode("utf-8")
                    enc_vectors.append(b64)

            return {
                "shapes": shapes,
                "sizes": sizes,        # Añadido para saber luego cómo reconstruir
                "chunk_size": chunk_size,
                "data": enc_vectors
            }

        # Modo normal
        raw = b"".join([w.astype(np.float32).tobytes() for w in weights])
        token = self.cipher.encrypt(raw) if ENCRYPTION_MODE == "normal" else raw
        data_b64 = base64.b64encode(token).decode("utf-8")
        return {"shapes": shapes, "data": data_b64, "mode": ENCRYPTION_MODE}


    def decrypt_weights(self, enc):
        if ENCRYPTION_MODE != "homomorphic":
            # Para modos "normal" o sin cifrado
            raw = base64.b64decode(enc["data"])
            if ENCRYPTION_MODE == "normal":
                raw = self.cipher.decrypt(raw)

            weights = []
            offset = 0
            for shape in enc["shapes"]:
                size = np.prod(shape)
                chunk = raw[offset:offset + size * 4]  # float32 -> 4 bytes
                arr = np.frombuffer(chunk, dtype=np.float32).reshape(shape)
                weights.append(arr)
                offset += size * 4
            return weights

        # Homomorphic mode
        chunk_size = enc["chunk_size"]
        shapes = enc["shapes"]
        sizes = enc["sizes"]
        data = enc["data"]
        weights = []
        idx = 0  # índice en la lista de fragmentos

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
        """
        if ENCRYPTION_MODE == "homomorphic":
            frags = []
            total = len(enc["data"])
            # enc["shapes"] es la lista completa de shapes: uno por cada vector cifrado
            for i, b64 in enumerate(enc["data"], start=1):
                frags.append({
                    "fragment": b64,
                    "number_fragment": i,
                    "total_fragments": total,
                    "shapes": enc["shapes"],  
                })
            return frags
        
        # Para dp o normal/raw: fragmentar el blob base64
        raw_token = base64.b64decode(enc["data"])
        total = len(raw_token)
        nfrag = -(-total // self.max_frag_size)
        frags = []
        for i in range(nfrag):
            chunk = raw_token[i*self.max_frag_size:(i+1)*self.max_frag_size]
            frags.append({
                "fragment": base64.b64encode(chunk).decode("utf-8"),
                "number_fragment": i+1,
                "total_fragments": nfrag,
                "shapes": enc["shapes"] if i == 0 else None
            })
        return frags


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
                if hasattr(resp, "status_code") and resp.status_code >= 400:
                    print(f"[Ronda {round_to_send}] HTTP {resp.status_code} en envío: {resp.text}")
                    return

                status = resp.get("status", "<sin respuesta>")
                print(f"[Ronda {round_to_send}] Fragmento {frag['number_fragment']}/{frag['total_fragments']} enviado: {status}")

            # polling GET con nonce/hmac para recibir agregación
            start = time.time()
            while True:
                nonce, mac = self.generate_nonce_and_hmac()
                try:
                    resp = await self.driver.receive(
                        "send", self.client_id, self.password,
                        extra_params={"nonce": nonce, "nonce_hmac": mac, "round": round_to_send},
                        timeout=90
                    )
                except Exception as e:
                    print(f"[Ronda {round_to_send}] Excepción recibiendo agregación: {e}")
                    await asyncio.sleep(2)
                    continue

                if resp is None:
                    print(f"[Ronda {round_to_send}] Sin respuesta en receive(), reintentando…")
                    await asyncio.sleep(2)
                    continue

                if resp.get("status") == "continue" and resp.get("round") == round_to_send:
                    new_w = self.decrypt_weights(resp.get("weights"))
                    self.model_handler.set_weights(new_w)
                    print(f"[Ronda {round_to_send}] Sincronización completada.")
                    return

                elif resp.get("status") == "error" and "Se esperaba ronda" in resp.get("message", ""):
                    expected = int(resp["message"].split()[-1])
                    print(f"Servidor espera ronda {expected}, actualizando ronda y reintentando...")
                    round_to_send = expected
                    break  # sale del polling y vuelve a enviar

                await asyncio.sleep(2)


    async def run(self) -> None:
        total_start = time.time()
        await self.wait_ready()
        
        r = 1
        while r <= NUM_ROUNDS:
            x, y = self.model_handler.load_data(NUM_SAMPLES, self.class_range)
            if MODEL_TYPE == "mnist" and self.class_range:
                mask = np.isin(y, list(self.class_range))
                x, y = x[mask], y[mask]
            
            round_start = time.time()
            await self.model_handler.train(x, y, round_num=r, epochs=EPOCHS)
            print(f"[Client {self.client_id}] Round {r}: {time.time() - round_start:.2f}s")

            # Intentar sincronizar
            before_r = r
            await self.sync_round(r)

            # Solo avanzar si no se cambió de ronda dentro de sync_round
            # Esto previene saltarse rondas si el servidor respondió "esperaba ronda anterior"
            if before_r == r:
                r += 1

        total_time = time.time() - total_start
        print(f"[Cliente {self.client_id}] Entrenamiento federado finalizado en {total_time:.2f}s.")

        # Evaluación final
        x_test, y_test = self.model_handler.load_test_data(self.class_range)
        loss, acc = self.model_handler.evaluate(x_test, y_test)
        print(f"[Cliente {self.client_id}] Evaluación final: pérdida = {loss:.4f}, precisión = {acc:.4f}")

if __name__ == "__main__":
    client = EncryptedClient(THIS_CLIENT, pwd, client_range)
    asyncio.run(client.run())
