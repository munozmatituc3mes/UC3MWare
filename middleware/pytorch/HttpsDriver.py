import asyncio
import hmac
import time
import hashlib
import httpx
import certifi

class HttpsDriver:
    def __init__(self, server_address: str, encryption_key: bytes = None,
                 timeout: int = 10, verify_ssl: bool = True, ca_cert_path: str = None):
        """
        Inicializa el objeto HttpsDriver para HTTPS seguro.

        Parámetros:
        - server_address: URL HTTPS del servidor.
        - encryption_key: (OPCIONAL) clave de Fernet — ya no la usamos si es None.
        - timeout: timeout de las peticiones.
        - verify_ssl: si se verifica el certificado SSL.
        - ca_cert_path: ruta a certificado raíz personalizado.
        """
        if not server_address.startswith("https://"):
            raise ValueError("La dirección del servidor debe usar HTTPS.")
        self.server_address = server_address
        # Ya no usamos cifrado simétrico aquí
        self.cipher = None
        self.timeout = timeout
        self.verify = False if not verify_ssl else (ca_cert_path or certifi.where())

    async def send(self, endpoint: str, data: dict,
                   client_id: str, password: str, timeout: int = None):
        url = f"{self.server_address}/{endpoint}"
        timeout = timeout or self.timeout

        # Añadir credenciales HMAC/nonce
        password_hash = hashlib.sha256(password.encode()).hexdigest()
        data.update({"client_id": client_id, "password_hash": password_hash})

        try:
            async with httpx.AsyncClient(timeout=timeout, verify=self.verify) as client:
                resp = await client.post(url, json=data)
                resp.raise_for_status()
                return resp.json()
        except httpx.ConnectError as e:
            print(f"[ERROR] Conexión fallida a {url}: {e}")
        except httpx.ReadTimeout:
            print(f"[ERROR] Timeout lectura en {url}")
        except httpx.HTTPStatusError as e:
            print(f"[ERROR] HTTP {e.response.status_code} en {url}: {e.response.text}")
        except httpx.TransportError as e:
            print(f"[ERROR] Error transporte SSL: {e}")
        except Exception as e:
            print(f"[ERROR] Excepción inesperada en send(): {e}")
        return None

    async def receive(self, endpoint: str, client_id: str, password: str,
                      retry_limit: int = 20, retry_base: float = 1.5,
                      timeout: int = 30, extra_params: dict = None):
        url = f"{self.server_address}/{endpoint}"
        start = time.time()
        retries = 0
        import secrets

        while retries < retry_limit:
            if time.time() - start > timeout:
                print("[ERROR] Tiempo de espera excedido en receive().")
                return {"status": "timeout"}

            nonce = secrets.token_hex(16)
            mac = hmac.new(password.encode(), nonce.encode(), hashlib.sha256).hexdigest()
            password_hash = hashlib.sha256(password.encode()).hexdigest()

            params = {
                "client_id": client_id,
                "password_hash": password_hash,
                "nonce": nonce,
                "nonce_hmac": mac
            }
            if extra_params:
                # evitamos que extra_params sobrescriba nonce/hmac/client_id/password_hash
                ep = extra_params.copy()
                ep.pop("nonce", None)
                ep.pop("nonce_hmac", None)
                ep.pop("client_id", None)
                ep.pop("password_hash", None)
                params.update(ep)


            try:
                async with httpx.AsyncClient(timeout=self.timeout, verify=self.verify) as client:
                    resp = await client.get(url, params=params)
                    resp.raise_for_status()
                    data = resp.json()
                    if data.get("status") == "waiting":
                        await asyncio.sleep(retry_base ** retries)
                        retries += 1
                        continue
                    return data
            except httpx.TransportError as e:
                print(f"[ERROR] Error transporte en receive(): {e}")
            except httpx.HTTPStatusError as e:
                print(f"[ERROR] HTTP {e.response.status_code} en receive(): {e.response.text}")
            except Exception as e:
                print(f"[ERROR] Excepción inesperada en receive(): {e}")

            retries += 1

        return {"status": "timeout"}
