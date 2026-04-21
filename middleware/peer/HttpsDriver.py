import asyncio
import hmac
import secrets
import time
import hashlib
import httpx
import certifi

class HttpsDriver:
    def __init__(self, server_address: str, encryption_key: bytes = None,
                 timeout: int = 15, verify_ssl: bool = True, ca_cert_path: str = None):
        """
        Inicializa el objeto HttpsDriver para HTTPS seguro.
        """
        if not server_address.startswith("https://"):
            raise ValueError("La dirección del servidor debe usar HTTPS.")
        self.server_address = server_address
        self.cipher = None
        self.timeout = timeout  # valor por defecto para cada petición si no se pasa otro
        # verify puede ser False (no verificar), True (usar certifi) o ruta a CA
        if not verify_ssl:
            self.verify = False
        else:
            self.verify = ca_cert_path or certifi.where()

    async def send(self, endpoint: str, data: dict,
                   client_id: str, password: str, timeout: int = None):
        url = f"{self.server_address.rstrip('/')}/{endpoint.lstrip('/')}"
        timeout = timeout or self.timeout

        # Añadir credenciales HMAC/nonce (si se proporcionan en data, no las sobreescribimos)
        password_hash = hashlib.sha256(password.encode()).hexdigest()
        data = data.copy()
        data.setdefault("client_id", client_id)
        data.setdefault("password_hash", password_hash)

        try:
            async with httpx.AsyncClient(timeout=timeout, verify=self.verify) as client:
                resp = await client.post(url, json=data)
                resp.raise_for_status()
                try:
                    return resp.json()
                except Exception as e:
                    print(f"[ERROR] JSON decode en POST {url}: {e}")
                    return None
        except httpx.ConnectError as e:
            print(f"[ERROR] Conexión fallida a {url}: {e}")
        except httpx.ReadTimeout:
            print(f"[ERROR] Timeout lectura en {url}")
        except httpx.HTTPStatusError as e:
            print(f"[ERROR] HTTP {e.response.status_code} en {url}: {e.response.text}")
        except httpx.TransportError as e:
            print(f"[ERROR] Error transporte SSL en send(): {e}")
        except Exception as e:
            print(f"[ERROR] Excepción inesperada en send(): {e}")
        return None

    async def receive(self, endpoint: str, client_id: str, password: str,
                      retry_limit: int = 20, retry_base: float = 1.5,
                      timeout: int = 30, extra_params: dict = None):
        """
        Hace polling GET hasta recibir algo distinto a 'waiting' o hasta expirar.
        - Usa el parámetro `timeout` como límite total de espera.
        - Usa `timeout` local para cada petición HTTP (máx entre self.timeout y 1s).
        """
        url = f"{self.server_address.rstrip('/')}/{endpoint.lstrip('/')}"
        start = time.time()
        retries = 0

        while retries < retry_limit:
            # comprobación de timeout global
            if time.time() - start > timeout:
                print("[ERROR] Tiempo de espera excedido en receive().")
                return {"status": "timeout"}

            # generar nonce/hmac (coherente con clientes)
            nonce = secrets.token_hex(32)
            mac = hmac.new(password.encode(), nonce.encode(), hashlib.sha256).hexdigest()
            password_hash = hashlib.sha256(password.encode()).hexdigest()

            params = {
                "client_id": client_id,
                "password_hash": password_hash,
                "nonce": nonce,
                "nonce_hmac": mac
            }
            if extra_params:
                ep = extra_params.copy()
                # evitar sobreescritura accidental de credenciales
                ep.pop("nonce", None)
                ep.pop("nonce_hmac", None)
                ep.pop("client_id", None)
                ep.pop("password_hash", None)
                params.update(ep)

            # usar el timeout del método para la petición HTTP; si es muy grande, usar self.timeout como tope razonable
            http_timeout = min(max(1, self.timeout), timeout)

            try:
                async with httpx.AsyncClient(timeout=http_timeout, verify=self.verify) as client:
                    resp = await client.get(url, params=params)
                    resp.raise_for_status()
                    try:
                        data = resp.json()
                    except Exception as e:
                        print(f"[ERROR] JSON decode en GET {url}: {e}")
                        # pequeño backoff y reintento
                        await asyncio.sleep(0.5)
                        retries += 1
                        continue

                    # si servidor responde 'waiting', esperamos un backoff y reintentamos
                    if data.get("status") == "waiting":
                        # backoff controlado (tope 5s)
                        sleep_for = min(retry_base ** retries, 5.0)
                        await asyncio.sleep(sleep_for)
                        retries += 1
                        continue

                    # si el servidor devolvió timeout explícito, lo propagamos
                    if data.get("status") == "timeout":
                        print("[INFO] receive() recibió status=timeout desde servidor.")
                        return data

                    # cualquier otra respuesta se devuelve al caller
                    return data

            except httpx.HTTPStatusError as e:
                # si recibe 4xx/5xx, mostar y reintentar (salvo 401 que suele ser auth)
                code = e.response.status_code
                print(f"[ERROR] HTTP {code} en receive(): {e.response.text}")
                if code == 401:
                    # auth fallida: no seguir intentando sin intervención
                    return {"status": "error", "message": "auth_failed", "http_status": 401}
            except httpx.ReadTimeout:
                print("[ERROR] ReadTimeout en receive() (petición GET).")
            except httpx.TransportError as e:
                print(f"[ERROR] Error transporte en receive(): {e}")
            except Exception as e:
                print(f"[ERROR] Excepción inesperada en receive(): {e}")

            # aumentar contador si entramos por excepción
            retries += 1
            # leve pausa antes del siguiente intento
            await asyncio.sleep(0.2)

        # si agotamos retries, devolvemos timeout coherente
        print("[ERROR] receive() agotó retry_limit -> timeout.")
        return {"status": "timeout"}
