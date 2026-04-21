# Proxy Seguro con Autenticación HMAC y Prevención de Reutilización de Nonces

Este proyecto implementa un **proxy HTTPS** basado en Flask que reenvía peticiones a un servidor backend seguro, añadiendo validación mediante HMAC y protegiendo contra ataques de repetición mediante el control de nonces.

---

## Descripción general

El proxy actúa como intermediario entre los clientes y el servidor backend, validando que cada petición incluya credenciales correctas (cliente, nonce, HMAC) y que los nonces no se reutilicen para evitar ataques de repetición. Luego reenvía la petición al servidor real y devuelve su respuesta al cliente.

El servicio está desarrollado con Flask y utiliza HTTPS con certificados locales para asegurar la comunicación.

---

## Componentes principales

### Configuración y Parámetros

- `SERVER_ADDRESS`: URL del servidor backend al que se reenvían las peticiones.
- `USER_CREDENTIALS`: Diccionario con usuarios y contraseñas para validación HMAC.
- `used_nonces`: Conjunto que almacena los nonces usados para prevenir reutilización.

### Validación de Credenciales

- Cada petición debe incluir:
  - `client_id`: Identificador del cliente.
  - `nonce`: Valor único para cada petición.
  - `nonce_hmac`: Código HMAC calculado con la contraseña del cliente sobre el nonce.
- El proxy verifica que el nonce no haya sido usado antes.
- Se valida que el HMAC sea correcto para la combinación `nonce` + contraseña.

### Reenvío de Peticiones

- Soporta métodos GET y POST.
- Obtiene los datos de la petición entrante (JSON para POST, parámetros para GET).
- Reenvía la petición al servidor backend con los mismos datos.
- Devuelve la respuesta del servidor al cliente, manteniendo el código y tipo de contenido.

### Manejo de Errores

- Responde con errores claros y códigos HTTP:
  - 401 para problemas de autenticación.
  - 502 si no se puede conectar al servidor backend.
  - 504 si hay timeout.
  - 500 para errores internos inesperados.

---

## Funcionamiento general

1. El cliente envía una petición al proxy con `client_id`, `nonce` y `nonce_hmac`.
2. El proxy valida las credenciales y que el nonce sea nuevo.
3. El proxy reenvía la petición al servidor real.
4. El servidor real procesa y devuelve la respuesta.
5. El proxy envía la respuesta de vuelta al cliente.
6. El nonce queda registrado para impedir reutilización.

---

## Ejecución

El proxy se ejecuta con Flask usando HTTPS en el puerto 5000, con certificados TLS locales:

python proxyHTTPS.py
