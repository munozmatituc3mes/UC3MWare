# Cliente Federado con Cifrado y Privacidad Diferencial

Este proyecto implementa un **middleware para aprendizaje federado** que gestiona la comunicación, autenticación, cifrado y agregación de pesos de modelos entrenados en clientes distribuidos. Está diseñado para asegurar la privacidad y seguridad del intercambio de datos mediante cifrado con Fernet y protección adicional con privacidad diferencial (DP).


---

## Descripción general

Este módulo implementa un **cliente para aprendizaje federado** que entrena localmente un modelo, aplica privacidad diferencial, cifra los pesos entrenados y se comunica con un servidor federado para el intercambio seguro de modelos.
El cliente realiza las siguientes tareas:

- Carga y filtra localmente los datos según su rango de clases.
- Entrena un modelo localmente por varias rondas y épocas.
- Aplica **privacidad diferencial** a los pesos entrenados para proteger la información sensible.
- Cifra los pesos usando Fernet (cifrado simétrico) para garantizar confidencialidad durante la transmisión.
- Envía los pesos cifrados en fragmentos al servidor.
- Recibe y descifra los pesos agregados del modelo global para sincronizar su modelo.
- Usa autenticación con HMAC y nonce para evitar ataques de repetición y asegurar integridad.

---

## Componentes principales

### Variables y configuración

- Carga variables de entorno desde `.env`:
  - IDs y rangos de clases de clientes.
  - Parámetros de privacidad diferencial: `DP_EPSILON`, `DP_DELTA`, `DP_CLIP_NORM`, `DP_MECHANISM`.
  - Contraseñas individuales por cliente.
  - Clave simétrica de cifrado (`KEY`).
  - Parámetros de entrenamiento: número de muestras, rondas, épocas, tipo de modelo.
  - Dirección del servidor.

### Clase `EncryptedClient`

#### Inicialización

- Guarda el ID del cliente, contraseña y rango de clases.
- Inicializa cifrador Fernet con la clave simétrica.
- Configura el driver HTTP seguro para comunicación con el servidor.
- Importa y carga el modelo federado especificado.

#### Filtrado de datos

- Para conjuntos como MNIST, filtra localmente los datos para incluir solo las clases asignadas al cliente.

#### Privacidad diferencial

- `apply_dp(weights)`:
  - Aplica clipping L2 a los pesos.
  - Añade ruido gaussiano o Laplaciano para asegurar privacidad diferencial según los parámetros configurados.

#### Cifrado y fragmentación

- `encrypt_weights(weights)`:
  - Serializa y cifra los pesos (arrays numpy).
  - Codifica en base64 para transporte.
- `decrypt_weights(enc)`:
  - Descifra y reconstruye los pesos en arrays numpy.
- `split_data(data)`:
  - Fragmenta datos cifrados en trozos de máximo 50MB para envío.

#### Autenticación con HMAC y nonce

- Genera un nonce único por transmisión.
- Calcula un HMAC usando la contraseña y el nonce para verificar autenticidad y prevenir ataques de repetición.

#### Comunicación con el servidor

- `wait_all_clients()`:
  - Espera a que todos los clientes estén listos antes de iniciar.
- `send_weights(ronda)`:
  - Envía fragmentos de pesos cifrados con la cabecera de autenticación.
- `get_weights(ronda)`:
  - Solicita pesos agregados de la ronda actual, los descifra y actualiza el modelo local.
- `training()`:
  - Realiza el ciclo de entrenamiento local por rondas y épocas.
  - Envía y recibe pesos para sincronizar con el servidor.
- `evaluate()`:
  - Evalúa el modelo tras completar todas las rondas usando datos de test.

### Función `run_all()`

- Crea clientes para todos los IDs configurados.
- Ejecuta el entrenamiento federado concurrentemente usando `asyncio`.

---

## Flujo de ejecución

1. Carga configuración y claves.
2. Cada cliente carga y filtra sus datos locales.
3. Espera a que todos los clientes estén listos.
4. Para cada ronda:
   - Entrena localmente.
   - Aplica privacidad diferencial.
   - Cifra y envía pesos al servidor.
   - Descarga y actualiza pesos agregados del servidor.
5. Tras la última ronda, evalúa el modelo final.
6. Todos los clientes terminan y se reporta finalización.

---

## Ejecución

El cliente se ejecuta de la siguiente manera:
python clientMiddleware.py client_N


Es importante señalar que el valor de N se ajustará según la cantidad de clientes que se deseen entrenar, es decir si se desean 2 clientes, se ejecutará de la siguiente manera:

python clientMiddleware.py client_1
python clientMiddleware.py client_2