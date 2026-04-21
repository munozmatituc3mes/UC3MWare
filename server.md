# Servidor Federado con Cifrado y Privacidad Diferencial

Este proyecto implementa un **middleware para aprendizaje federado** que gestiona la comunicación, autenticación, cifrado y agregación de pesos de modelos entrenados en clientes distribuidos. Está diseñado para asegurar la privacidad y seguridad del intercambio de datos mediante cifrado con Fernet y protección adicional con privacidad diferencial (DP).

---

## Descripción general

El middleware actúa como servidor central que recibe fragmentos de pesos cifrados desde varios clientes federados, los reensambla, descifra, agrega y añade ruido para privacidad diferencial antes de enviar el modelo agregado de vuelta a los clientes. Usa autenticación HMAC con nonce para evitar ataques de repetición.

El servicio está desarrollado con Flask y soporta sincronización con threading para manejo concurrente de solicitudes.

---

## Componentes principales

### Configuración y Parámetros

- Carga variables de entorno desde `.env` para parámetros como:
  - Clave de cifrado (`KEY`)
  - Número esperado de clientes (`EXPECTED_CLIENTS`)
  - Número de rondas (`NUM_ROUNDS`)
  - Tiempo de espera por ronda (`ROUND_TIMEOUT`)
  - Tipo de agregación (`AGG_TYPE`)
  - Parámetros de privacidad diferencial (`DP_EPSILON`, `DP_DELTA`, `DP_CLIP_NORM`, `DP_MECHANISM`)
  - Credenciales dinámicas para clientes (`CLIENT_IDS`, `CLIENT_<ID>_PWD`)

### Cifrado con Fernet

- `encrypt_weights(weights)`: Cifra una lista de arrays numpy (pesos), serializándolos y codificándolos.
- `decrypt_weights(enc)`: Descifra y reconstruye los arrays numpy a partir de los datos cifrados.
- Fragmentación y reensamblado de datos para manejar envío dividido en fragmentos.

### Privacidad Diferencial

- `apply_dp(weights)`: Aplica ruido gaussiano o Laplace a los pesos agregados para asegurar privacidad diferencial, con clipping L2 para limitar el impacto de cada cliente.

### Autenticación HMAC y Nonce

- `validate_auth(data)`: Verifica credenciales enviadas por el cliente usando hash SHA-256 y HMAC sobre nonce para asegurar autenticidad y evitar reutilización de nonces.

### Rutas HTTP (Flask)

- `/ready` (POST): Marca al cliente como listo para iniciar el entrenamiento federado.
- `/send` (POST/GET): Recibe fragmentos cifrados de pesos del cliente, los reensambla, descifra, almacena y cuando todos los clientes envían sus pesos, realiza la agregación y aplica privacidad diferencial. También permite al cliente solicitar el modelo agregado para la siguiente ronda.
- `/get` (GET): Permite obtener los pesos agregados de la última ronda completada.

### Sincronización y Estado Global

- Uso de `threading.Lock` y `threading.Condition` para manejar el acceso concurrente a estructuras de datos globales:
  - Clientes listos
  - Fragmentos recibidos
  - Pesos por ronda
  - Pesos agregados
  - Última ronda por cliente
  - Nonces usados para autenticación

- `reset_state()`: Reinicia el estado global para nuevas sesiones.
- `schedule_reset()`: Programa un reset diferido tras terminar el entrenamiento.

---

## Funcionamiento general

1. Los clientes se autentican y marcan como listos con `/ready`.
2. En cada ronda, los clientes envían fragmentos cifrados de sus pesos con `/send`.
3. El servidor reensambla, descifra, y almacena los pesos.
4. Cuando todos los clientes han enviado sus pesos, se agregan, se aplica privacidad diferencial y el modelo agregado se distribuye a los clientes.
5. Se repite por el número de rondas definido.
6. Finalmente, el servidor reinicia el estado para una nueva sesión.

---

## Ejecución

El servidor corre con Flask usando HTTPS en el puerto 5001 con certificados TLS.

El servidor se ejecuta de la siguiente manera:
python serverMiddleware.py
