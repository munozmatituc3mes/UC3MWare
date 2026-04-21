# Cliente Federado Peer-to-Peer con Cifrado

Este proyecto implementa un **cliente peer-to-peer para aprendizaje federado** que intercambia directamente pesos de modelos entre dos nodos, sin necesidad de un servidor central. La comunicación se asegura mediante **cifrado simétrico con Fernet**, y la sincronización se gestiona a través de rondas de entrenamiento coordinadas.

---

## Descripción general

Este módulo implementa un **cliente federado** que:

- Carga configuración desde un archivo `.env`.
- Entrena un modelo local en múltiples rondas y épocas.
- Serializa y cifra los pesos usando Fernet antes de transmitirlos.
- Envía y recibe pesos entre pares mediante **TCP con longitud fija de mensajes**.
- Mantiene sincronización entre clientes iniciadores y no iniciadores.
- Deserializa, descifra y actualiza el modelo local con los pesos recibidos.

---

## Componentes principales

### Variables y configuración

- Se cargan desde un archivo `.env`:
  - `CLIENT_ID`, `PEER_ID`: Identificadores únicos de los clientes.
  - `HOST`, `PORT`: Dirección y puerto local.
  - `PEER_HOST`, `PEER_PORT`: Dirección y puerto del par remoto.
  - `PASSWORD`: Contraseña de autenticación por cliente.
  - `KEY`: Clave simétrica usada para cifrado Fernet.
  - `IS_INITIATOR`: Define si el cliente inicia la primera ronda.
  - Parámetros de entrenamiento: `NUM_SAMPLES`, `NUM_ROUNDS`, `EPOCHS`, `MODEL_TYPE`.

### Serialización y cifrado

- **`serialize(weights)`**: Convierte los pesos del modelo en bytes, aplica cifrado Fernet y guarda las formas de los tensores.
- **`deserialize(token, shapes)`**: Descifra el token recibido y reconstruye los pesos en forma de arrays numpy.

### Comunicación TCP

- **Servidor TCP (`handle_connection`)**:
  - Escucha conexiones entrantes.
  - Recibe mensajes JSON con longitud fija (prefijo de 4 bytes).
  - Extrae el número de ronda, token cifrado y formas de los tensores.
  - Inserta los datos en una cola para su procesamiento.

- **Cliente TCP (`send_to_peer`)**:
  - Conecta al par remoto.
  - Envía un mensaje JSON serializado con los pesos cifrados.
  - Precede el mensaje con 4 bytes indicando su longitud.

### Bucle principal de federated learning

- **Cliente iniciador**:
  - Entrena en la ronda 1 directamente.
  - Serializa y envía sus pesos al par remoto.
- **Cliente no iniciador**:
  - Espera los pesos de la ronda 1 desde el par remoto.
  - Los descifra, los carga en el modelo y luego entrena.
  - Envía sus pesos entrenados de vuelta.
- **Rondas siguientes (2..N)**:
  - Ambos clientes reciben pesos del par.
  - Descifran, sincronizan y entrenan localmente.
  - Vuelven a enviar los pesos cifrados.
- El proceso se repite hasta completar todas las rondas.

### Función `main()`

- Inicia un servidor TCP en segundo plano para recibir mensajes.
- Ejecuta el bucle federado de entrenamiento.
- Coordina la ejecución asincrónica con `asyncio`.

---

## Flujo de ejecución

1. Se carga la configuración desde `.env`.
2. El cliente inicia un servidor TCP para escuchar a su par.
3. Si es iniciador, entrena y envía los pesos iniciales.
4. Si no es iniciador, espera pesos del iniciador y luego entrena.
5. En cada ronda, ambos clientes:
   - Reciben pesos cifrados.
   - Descifran y sincronizan el modelo.
   - Entrenan localmente.
   - Envían los pesos actualizados.
6. Tras la última ronda, ambos clientes finalizan el entrenamiento.

---

## Ejecución

El cliente se ejecuta de la siguiente manera:

python clientPeer.py ruta/.env.peer1