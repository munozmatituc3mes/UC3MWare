# Cliente HTTPS Asíncrono Seguro con Autenticación HMAC y Prevención de Reutilización de Nonces

Este módulo implementa un **cliente HTTPS asíncrono** para comunicarse con un servidor backend seguro. Incorpora autenticación HMAC basada en contraseñas y control de nonces para prevenir ataques de repetición.

---

## Descripción general

El cliente construye peticiones HTTPS seguras a un servidor que requiere autenticación basada en:

- `client_id`: identificador del cliente
- `password_hash`: hash SHA-256 de la contraseña
- `nonce` y `nonce_hmac` (en la función `receive`) para evitar reutilización de mensajes y validar autenticidad

Las peticiones se envían con el módulo `httpx` usando async/await para realizar múltiples operaciones concurrentes. Se soportan:

- envío de datos por POST (método `send`)
- recepción y consulta mediante GET con mecanismo de reintentos exponenciales (método `receive`)

---

## Componentes principales

### Parámetros de inicialización

- `server_address`: URL base HTTPS del servidor (requiere que empiece con `https://`)
- `encryption_key`: (no usado en esta versión)
- `timeout`: tiempo máximo de espera para las peticiones
- `verify_ssl`: activar o desactivar validación SSL
- `ca_cert_path`: ruta opcional a certificado raíz personalizado

### Método `send`

Envía un POST con datos JSON a un endpoint específico, añadiendo autenticación básica con:

- `client_id`
- `password_hash` (SHA-256 de la contraseña)

Maneja excepciones comunes como fallos de conexión, timeout o errores HTTP, retornando el JSON del servidor o `None` en caso de error.

### Método `receive`

Realiza una consulta GET al servidor con parámetros de autenticación extendidos:

- `client_id`
- `password_hash`
- `nonce` generado aleatoriamente
- `nonce_hmac` (HMAC-SHA256 con la contraseña sobre el nonce)

Implementa reintentos exponenciales con un máximo configurable para esperar hasta recibir respuesta no `"waiting"`. En caso de timeout o errores, devuelve un dict con `"status": "timeout"`.

---

## Funcionamiento general

1. Se crea una instancia de `HttpsDriver` con la URL del servidor y credenciales.
2. Se usa `send` para enviar datos JSON autenticados por POST.
3. Se usa `receive` para consultar datos GET con autenticación HMAC y nonce.
4. Ambos métodos manejan errores comunes y aseguran comunicación segura y autenticada.
5. `receive` protege contra ataques de repetición con nonces y HMAC.

---

## Uso

```python
import asyncio

