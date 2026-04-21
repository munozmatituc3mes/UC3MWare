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
from opacus import PrivacyEngine

try:
    import torch
    from torch.utils.data import TensorDataset, DataLoader
    TORCH_AVAILABLE = True
except Exception:
    torch = None
    TensorDataset = None
    DataLoader = None
    TORCH_AVAILABLE = False

try:
    from opacus import PrivacyEngine
    from opacus.accountants import utils as opacus_accounting_utils
    OPACUS_AVAILABLE = True
except Exception:
    PrivacyEngine = None
    opacus_accounting_utils = None
    OPACUS_AVAILABLE = False
    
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

# Parámetros de entrenamiento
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

# LIBRERIA OPACUS
dp_epsilon = float(os.getenv("DP_EPSILON", "10.0"))
dp_delta = float(os.getenv("DP_DELTA", "1e-5"))
dp_clip_norm = float(os.getenv("DP_CLIP_NORM", "2.0"))
dp_mechanism = os.getenv("DP_MECHANISM", "gaussian").lower()
if dp_mechanism not in {"gaussian","laplace"}:
    raise ValueError("DP_MECHANISM debe ser 'gaussian' o 'laplace'")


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
        self.max_frag_size = 50 * 1024 * 1024  # 50MB
        self.all_ready     = False

        # DP params (locales por cliente)
        self.dp_epsilon   = float(os.getenv("DP_EPSILON", dp_epsilon))
        self.dp_delta     = float(os.getenv("DP_DELTA", dp_delta))
        self.dp_clip_norm = float(os.getenv("DP_CLIP_NORM", dp_clip_norm))
        # dp_mechanism debe estar definido a nivel módulo o en .env
        self.dp_mechanism = os.getenv("DP_MECHANISM", "gaussian").lower()

        # No mantener PrivacyEngine a largo plazo: lo creamos por ronda y lo detachamos.
        self.privacy_engine = None

    # -----------------
    # Helpers
    # -----------------
    def _prepare_dataloader(self, maybe_loader_or_arrays, batch_size=128):
        # Si ya es DataLoader de torch, devolvemos
        if TORCH_AVAILABLE and isinstance(maybe_loader_or_arrays, DataLoader):
            return maybe_loader_or_arrays

        # Si es (x_np, y_np) -> convertir a DataLoader
        try:
            x, y = maybe_loader_or_arrays
            if TORCH_AVAILABLE and isinstance(x, np.ndarray):
                xt = torch.from_numpy(np.asarray(x)).float()
                yt = torch.from_numpy(np.asarray(y)).long()
                ds = TensorDataset(xt, yt)
                return DataLoader(ds, batch_size=batch_size, shuffle=True)
        except Exception:
            pass

        # Intentar llamar a model_handler.load_data
        try:
            x, y = self.model_handler.load_data(self.num_samples, self.class_range)
            if TORCH_AVAILABLE and isinstance(x, np.ndarray):
                xt = torch.from_numpy(np.asarray(x)).float()
                yt = torch.from_numpy(np.asarray(y)).long()
                ds = TensorDataset(xt, yt)
                return DataLoader(ds, batch_size=batch_size, shuffle=True)
        except Exception:
            pass

        raise RuntimeError(f"[{self.client_id}] No se pudo preparar DataLoader para Opacus")

    def _get_model_and_optimizer(self):
        model = None
        opt = None

        if hasattr(self.model_handler, "get_model"):
            try:
                model = self.model_handler.get_model()
            except Exception:
                model = None
        elif hasattr(self.model_handler, "model"):
            model = getattr(self.model_handler, "model", None)

        if hasattr(self.model_handler, "get_optimizer"):
            try:
                opt = self.model_handler.get_optimizer()
            except Exception:
                opt = None
        elif hasattr(self.model_handler, "optimizer"):
            opt = getattr(self.model_handler, "optimizer", None)

        # Alternativa: get_model_and_optimizer()
        if (model is None or opt is None) and hasattr(self.model_handler, "get_model_and_optimizer"):
            try:
                model, opt = self.model_handler.get_model_and_optimizer()
            except Exception:
                pass

        return model, opt

    def _compute_noise_multiplier(self, dataset_size, batch_size, epochs):
        # Usa util de Opacus si está disponible
        if OPACUS_AVAILABLE and opacus_accounting_utils is not None:
            sample_rate = float(batch_size) / float(dataset_size)
            try:
                nm = opacus_accounting_utils.get_noise_multiplier(
                    target_epsilon=float(self.dp_epsilon),
                    target_delta=float(self.dp_delta),
                    sample_rate=sample_rate,
                    epochs=int(epochs),
                )
                return float(nm)
            except Exception as e:
                print(f"[{self.client_id}] opacus.get_noise_multiplier falló: {e} -> fallback heuristic")
        # Heurística simple (muy aproximada)
        heuristic = max(0.1, float(self.dp_clip_norm) / max(1e-9, float(self.dp_epsilon)))
        return float(heuristic)

    # -----------------
    # Entrenamiento local con Opacus
    # -----------------
    def _train_with_opacus(self, batch_size=128, epochs=1):
        if not (TORCH_AVAILABLE and OPACUS_AVAILABLE):
            print(f"[{self.client_id}] torch/opacus no disponibles -> no ejecutar Opacus")
            return False

        # Preparar train_loader
        try:
            if hasattr(self.model_handler, "load_data_dl"):
                train_loader = self.model_handler.load_data_dl(self.num_samples, self.class_range, batch_size=batch_size)
            else:
                maybe = None
                try:
                    maybe = self.model_handler.load_data(self.num_samples, self.class_range)
                except TypeError:
                    try:
                        maybe = self.model_handler.load_data(self.num_samples, self.class_range, batch_size)
                    except Exception:
                        maybe = None
                train_loader = self._prepare_dataloader(maybe, batch_size=batch_size)
        except Exception as e:
            print(f"[{self.client_id}] No se pudo preparar train_loader para Opacus: {e}")
            return False

        model, optimizer = self._get_model_and_optimizer()
        if model is None or optimizer is None:
            print(f"[{self.client_id}] model/optimizer no expuestos por model_handler -> fallback")
            return False

        dataset_size = len(train_loader.dataset) if hasattr(train_loader, "dataset") else self.num_samples
        noise_multiplier = self._compute_noise_multiplier(dataset_size, batch_size, epochs)

        # make_private (creamos PrivacyEngine por ronda)
        try:
            privacy_engine = PrivacyEngine()
            model, optimizer, train_loader = privacy_engine.make_private(
                module=model,
                optimizer=optimizer,
                data_loader=train_loader,
                noise_multiplier=float(noise_multiplier),
                max_grad_norm=float(self.dp_clip_norm),
            )
            self.privacy_engine = privacy_engine
        except Exception as e:
            print(f"[{self.client_id}] privacy_engine.make_private falló: {e}")
            return False

        # Entrenamiento PyTorch
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.train()
        try:
            for epoch in range(max(1, int(epochs))):
                for xb, yb in train_loader:
                    xb = xb.to(device)
                    yb = yb.to(device)
                    optimizer.zero_grad()
                    out = model(xb)
                    loss_fn = getattr(self.model_handler, "loss_fn", None)
                    if loss_fn is None:
                        loss_fn = torch.nn.CrossEntropyLoss()
                    loss = loss_fn(out, yb)
                    loss.backward()
                    optimizer.step()
        except Exception as e:
            print(f"[{self.client_id}] Error durante entrenamiento DP local: {e}")
        finally:
            # detach/remove para evitar hooks duplicados en rondas siguientes
            try:
                privacy_engine.detach()
            except Exception:
                try:
                    privacy_engine.remove()
                except Exception:
                    pass
            self.privacy_engine = None

        # Extraer pesos desde el modelo en la misma estructura que usa tu protocolo
        try:
            torch_weights = [p.detach().cpu().numpy().astype(np.float32) for p in model.parameters()]
            return torch_weights
        except Exception as e:
            print(f"[{self.client_id}] Error extrayendo pesos de PyTorch: {e}")
            return False

    # -----------------
    # Fallback layerwise clipping+noise
    # -----------------
    def _apply_dp_layerwise(self, weights: List[np.ndarray]) -> List[np.ndarray]:
        dp_weights = []
        sigma = None
        if self.dp_mechanism == "gaussian":
            sigma = self.dp_clip_norm * math.sqrt(2 * math.log(1.25 / self.dp_delta)) / self.dp_epsilon
        for w in weights:
            flat = w.flatten()
            norm = np.linalg.norm(flat, ord=2)
            if norm > self.dp_clip_norm:
                flat = flat * (self.dp_clip_norm / norm)
            if self.dp_mechanism == "gaussian":
                noise = np.random.normal(loc=0.0, scale=sigma, size=flat.shape)
            else:
                b = self.dp_clip_norm / self.dp_epsilon
                noise = np.random.laplace(loc=0.0, scale=b, size=flat.shape)
            noisy = flat + noise
            dp_weights.append(noisy.reshape(w.shape).astype(np.float32))
        return dp_weights

    # -----------------
    # encrypt_weights (integra Opacus si corresponde)
    # -----------------
    def encrypt_weights(self, weights: List[np.ndarray]) -> dict:
        mode = (self.server_encryption_mode or os.getenv("ENCRYPTION_MODE", "simple")).lower()
        use_opacus = mode in {"opacus", "dp_opacus", "dp-opacus", "opacus-dp"}

        if use_opacus and OPACUS_AVAILABLE and TORCH_AVAILABLE:
            dp_w = self._train_with_opacus(batch_size=128, epochs=1)
            if not dp_w:
                print(f"[{self.client_id}] Opacus falló -> fallback layerwise")
                dp_w = self._apply_dp_layerwise(weights)
        else:
            dp_w = self._apply_dp_layerwise(weights)

        # debug y cifrado
        for i, w in enumerate(dp_w):
            try:
                print(f"[{self.client_id}] Peso antes cifrado capa {i}: mean={np.mean(w):.6f}, std={np.std(w):.6f}")
            except Exception:
                print(f"[{self.client_id}] Peso antes cifrado capa {i}: (shape={w.shape})")

        shapes, raw = [], b""
        for w in dp_w:
            arr = np.asarray(w, dtype=np.float32)
            shapes.append(list(arr.shape))
            raw += arr.tobytes()
        encrypted = self.cipher.encrypt(raw)
        return {"shapes": shapes, "data": base64.b64encode(encrypted).decode()}

    # -----------------
    # Resto de métodos (decrypt, fragment, wait/sync, train/run)
    # -----------------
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
                    serv_mode = resp.get("encryption_mode") or resp.get("encryption_mode_server") or None
                    if serv_mode:
                        serv_mode = serv_mode.lower()
                        if serv_mode in {"simple", "dp", "opacus"}:
                            self.server_encryption_mode = serv_mode
                            print(f"[{self.client_id}] Server encryption_mode reported: {serv_mode}")
                    else:
                        self.server_encryption_mode = None
                        print(f"[{self.client_id}] Server did not report encryption_mode; using local ENCRYPTION_MODE fallback")
                    print(f"[{self.client_id}] Todos los clientes están listos.")
                    self.all_ready = True
                else:
                    print(f"[{self.client_id}] Esperando a que todos los clientes estén listos...")
            await asyncio.sleep(2)

    async def sync_round(self, rnd):
        weights = self.model_handler.get_weights()
        enc = self.encrypt_weights(weights)
        frags = self.fragment_encrypted(enc)
        last_resp = None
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
            print(f"[{self.client_id}] Fragmento enviado, respuesta POST recibida: {bool(resp)}")
            await asyncio.sleep(0.5)
        if last_resp:
            status = last_resp.get("status")
            if status == "continue" and last_resp.get("round") == rnd and "weights" in last_resp:
                agg = self.decrypt_weights(last_resp["weights"])
                self.model_handler.set_weights(agg)
                print(f"[{self.client_id}] Ronda {rnd} completada (vía POST).")
                return
        got_weights = False
        while not got_weights:
            nonce, hmacv = self.generate_nonce_and_hmac()
            extra = {"round": rnd, "nonce": nonce, "nonce_hmac": hmacv, "password_hash": self.password_hash}
            resp = await self.driver.receive("send", self.client_id, self.password, extra_params=extra)
            if resp:
                status = resp.get("status")
                if status == "continue" and resp.get("round") == rnd and "weights" in resp:
                    agg = self.decrypt_weights(resp["weights"])
                    self.model_handler.set_weights(agg)
                    print(f"[{self.client_id}] Ronda {rnd} completada (vía GET).")
                    got_weights = True
                elif status == "waiting":
                    await asyncio.sleep(1)
                elif status == "done":
                    print(f"[{self.client_id}] Entrenamiento finalizado en ronda {rnd}.")
                    got_weights = True
            else:
                print(f"[{self.client_id}] receive() devolvió None; reintentando...")
                await asyncio.sleep(2)

    async def wait_for_round_response(self, rnd, timeout=30):
        start, got = time.time(), False
        while time.time() - start < timeout and not got:
            nonce, hmacv = self.generate_nonce_and_hmac()
            extra = {"round": rnd, "nonce": nonce, "nonce_hmac": hmacv, "password_hash": self.password_hash}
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
        print(f"[{self.client_id}] Evaluando modelo final...")
        x_test, y_test = self.model_handler.load_test_data(self.class_range)
        self.model_handler.evaluate(x_test, y_test)
