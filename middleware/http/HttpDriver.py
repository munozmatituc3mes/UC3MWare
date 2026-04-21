import asyncio
import hmac
import time
import random
import hashlib
import httpx
from cryptography.fernet import Fernet

class HttpDriver:
    def __init__(self, server_address: str, encryption_key: bytes, timeout: int = 10):
        """
        Inicializa el objeto HttpDriver.
        
        Parámetros:
        - server_address: Dirección del servidor al que se realizarán las solicitudes.
        - encryption_key: Clave de encriptación (bytes) para crear el objeto Fernet.
        - timeout: Tiempo máximo de espera para las solicitudes HTTP .
        """
        self.server_address = server_address
        self.cipher = Fernet(encryption_key)
        self.timeout = timeout

    async def send(self, endpoint: str, data: dict, client_id: str, password: str, timeout: int = None):
        """
        Envía datos al servidor mediante una solicitud POST asíncrona.
        
        Parámetros:
        - endpoint: Ruta del endpoint en el servidor.
        - data: Diccionario con los datos a enviar.
        - client_id: Identificador del cliente.
        - password: Contraseña del cliente.
        - timeout: Tiempo máximo de espera para la solicitud.
        """
        url = f"{self.server_address}/{endpoint}"
        timeout = timeout or self.timeout  # Usa el timeout especificado o el valor por defecto

        # Verificar que el diccionario 'data' contenga un 'nonce'
        if "nonce" not in data:
            print("Error: Falta el nonce en la solicitud.")
            return None

        # Calcular el hash de la contraseña y actualizar los datos con el client_id y password_hash
        password_hash = hashlib.sha256(password.encode()).hexdigest()
        data.update({"client_id": client_id, "password_hash": password_hash})

        try:
    # Crear un cliente HTTP asíncrono con el timeout indicado
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(url, json=data)
                response.raise_for_status()  # Lanza error si el status no es 2XX
                return response.json()  # Devuelve la respuesta en formato JSON

        except httpx.RequestError as e:
            print(f"[ERROR] No se pudo conectar con el servidor {url}: {e}")
        except httpx.HTTPStatusError as e:
            print(f"[ERROR] HTTP {e.response.status_code} en {url}")
            print(f"Cabeceras: {e.response.headers}")  # Imprime las cabeceras de la respuesta
            print(f"Cuerpo: {e.response.text}")  
        except ValueError as e:
            print(f"[ERROR] La respuesta del servidor no es un JSON válido: {e}")
            print(f"Respuesta sin procesar: {response.text}")  
        except Exception as e:
            print(f"[ERROR] Excepción inesperada: {e}")

        return None  # Devuelve None si hubo un error


    async def receive(self, endpoint: str, client_id: str, password: str, retry_limit: int = 20, retry_base: float = 1.5, timeout: int = 30, extra_params: dict = None):
        url = f"{self.server_address}/{endpoint}"
        retries = 0
        start_time = time.time()

        while retries < retry_limit:
            if time.time() - start_time > timeout:
                print(f"Tiempo de espera excedido tras {retry_limit} intentos.")
                return {"status": "timeout"}

            # Generar un nuevo nonce y su HMAC *cada* intento
            import secrets
            nonce = secrets.token_hex(16)
            mac   = hmac.new(password.encode(), nonce.encode(), hashlib.sha256).hexdigest()
            password_hash = hashlib.sha256(password.encode()).hexdigest()

            # Construye SOLO los campos de autenticación
            params = {
                "client_id":     client_id,
                "password_hash": password_hash,
                "nonce":         nonce,
                "nonce_hmac":    mac
            }

            # Añade únicamente parámetros extra *que no sean* auth (por ejemplo el número de ronda)
            if extra_params:
                for k,v in extra_params.items():
                    if k not in params:
                        params[k] = v

            print(f"GET attempt {retries+1}: {url} params={params}")
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    response = await client.get(url, params=params)
                    response.raise_for_status()
                    data = response.json()

                    if data.get("status") == "waiting":
                        await asyncio.sleep(retry_base ** retries)
                        retries += 1
                        continue

                    return data

            except httpx.HTTPStatusError as e:
                print(f"Error HTTP {e.response.status_code} al recibir datos: {e.response.text}")
            except Exception as e:
                print(f"Error inesperado en la recepción de datos: {e}")
                # aquí podrías romper o incrementar retries

            retries += 1

        return {"status": "timeout"}



