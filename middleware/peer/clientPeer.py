# clientPeer.py
import os, sys, json, base64, asyncio, hashlib, secrets
from pathlib import Path
from importlib import import_module
from typing import List, Tuple
import numpy as np
from dotenv import load_dotenv
from cryptography.fernet import Fernet

# ----------------------------------------
# Carga .env (pasado como argumento)
# ----------------------------------------
if len(sys.argv) != 2:
    print("Uso: python clientPeer.py <ruta a .env>")
    sys.exit(1)

env_path = Path(sys.argv[1])
if not env_path.exists():
    raise FileNotFoundError(f"No encontrado: {env_path}")
load_dotenv(env_path)

CLIENT_ID   = os.getenv("CLIENT_ID")   or sys.exit("Falta CLIENT_ID")
PEER_ID     = os.getenv("PEER_ID")     or sys.exit("Falta PEER_ID")
HOST        = os.getenv("HOST", "127.0.0.1")
PORT        = int(os.getenv("PORT", "0"))  
PEER_HOST   = os.getenv("PEER_HOST")   or sys.exit("Falta PEER_HOST")
PEER_PORT   = int(os.getenv("PEER_PORT","0")) or sys.exit("Falta PEER_PORT")
PASSWORD    = os.getenv(f"{CLIENT_ID.upper()}_PWD") or sys.exit(f"Falta {CLIENT_ID}_PWD")
KEY         = os.getenv("KEY")         or sys.exit("Falta KEY")
initiator = os.getenv("IS_INITIATOR", "false").lower() == "true"


NUM_SAMPLES = int(os.getenv("NUM_SAMPLES","10000"))
NUM_ROUNDS  = int(os.getenv("NUM_ROUNDS","10"))
EPOCHS      = int(os.getenv("EPOCHS","20"))
MODEL_TYPE  = os.getenv("MODEL_TYPE","mnist")

# ----------------------------------------
# Carga dinámica del modelo
# ----------------------------------------
to_module = {"mnist":"FederatedModelMNIST","clinical":"FederatedModelClinical"}
model_mod = import_module(to_module.get(MODEL_TYPE, MODEL_TYPE))
FederatedModel = getattr(model_mod, "FederatedModel")

# ----------------------------------------
# Inicialización
# ----------------------------------------
cipher = Fernet(KEY.encode())
model  = FederatedModel(CLIENT_ID)

# Cola donde ponemos pesos entrantes
queue: asyncio.Queue[Tuple[int, bytes, List[Tuple[int,...]]]] = asyncio.Queue()

# ----------------------------------------
# Serialización / Deserialización
# ----------------------------------------
def serialize(weights: List[np.ndarray]) -> Tuple[bytes, List[Tuple[int,...]]]:
    shapes = [w.shape for w in weights]
    raw = b"".join(w.astype(np.float32).tobytes() for w in weights)
    token = cipher.encrypt(raw)
    return token, shapes

def deserialize(token: bytes, shapes: List[Tuple[int,...]]) -> List[np.ndarray]:
    raw = cipher.decrypt(token)
    arrays, off = [], 0
    for shape in shapes:
        cnt  = int(np.prod(shape))
        size = cnt * np.dtype(np.float32).itemsize
        arr  = np.frombuffer(raw[off:off+size], dtype=np.float32).reshape(shape)
        off += size
        arrays.append(arr)
    return arrays

# ----------------------------------------
# Servidor TCP: recibe JSON por línea
# ----------------------------------------
import struct  # necesario para manejar longitud de mensajes binarios

# ----------------------------------------
# Servidor TCP: recibe JSON con longitud fija
# ----------------------------------------
async def handle_connection(r: asyncio.StreamReader, w: asyncio.StreamWriter):
    try:
        # Leer longitud (4 bytes)
        length_bytes = await r.readexactly(4)
        length = struct.unpack(">I", length_bytes)[0] #4 bytes en un número entero length

        # Leer el resto del mensaje
        data = await r.readexactly(length)
        msg  = json.loads(data.decode())

        rnd    = int(msg["round"])
        token  = base64.b64decode(msg["token"])
        shapes = msg["shapes"]
        await queue.put((rnd, token, shapes))
    except Exception as e:
        print(f"[{CLIENT_ID}] Error al recibir: {e}")
    finally:
        w.close()
        await w.wait_closed()

# ----------------------------------------
# Envío TCP de pesos (con prefijo de longitud)
# ----------------------------------------
async def send_to_peer(rnd: int, token: bytes, shapes: List[Tuple[int,...]]):
    msg = {
        "round": rnd,
        "token": base64.b64encode(token).decode(),
        "shapes": shapes
    }
    raw = json.dumps(msg).encode() # json a bytes
    r, w = await asyncio.open_connection(PEER_HOST, PEER_PORT)
    w.write(struct.pack(">I", len(raw)))  # longitud del mensaje
    w.write(raw)                          # contenido del mensaje
    await w.drain()                       # buffer de escritura se vacíe
    w.close()
    await w.wait_closed()


# ----------------------------------------
# Bucle principal de federated learning
# ----------------------------------------
async def run_federated():
    global initiator

    if initiator:
        # CLIENTE INICIADOR: ejecuta ronda 1 directamente
        x, y = model.load_data(NUM_SAMPLES)
        await model.train(x, y, round_num=1, epochs=EPOCHS)
        token, shapes = serialize(model.get_weights())
        print(f"[{CLIENT_ID}] R1 entrenada → enviando a {PEER_ID}")
        await send_to_peer(1, token, shapes)

        # Luego hace las rondas 2..N
        start_round = 2

    else:
        # CLIENTE NO INICIADOR: espera la R1 primero
        incoming_rnd, token, shapes = await queue.get()
        if incoming_rnd != 1:
            print(f"[{CLIENT_ID}] ¡Desincronizado! Recibí R{incoming_rnd}, esperaba R1")

        # Inicializa modelo si no existe
        if model.model is None:
            _ = model.load_data(1)

        weights = deserialize(token, shapes)
        model.set_weights(weights)

        x, y = model.load_data(NUM_SAMPLES)
        await model.train(x, y, round_num=1, epochs=EPOCHS)
        print(f"[{CLIENT_ID}] R1 entrenada tras recibir de {PEER_ID}")

        token, shapes = serialize(model.get_weights())
        await send_to_peer(1, token, shapes)
        print(f"[{CLIENT_ID}] R1 enviada a {PEER_ID}")

        # Luego sigue con la ronda 2 en adelante
        start_round = 2

    # Rondas 2..N para ambos
    for rnd in range(start_round, NUM_ROUNDS + 1):
        incoming_rnd, token, shapes = await queue.get()
        if incoming_rnd != rnd:
    # Evitar advertencia falsa en ronda 2 tras intercambio de R1
            if not (initiator and rnd == 2 and incoming_rnd == 1):
                print(f"[{CLIENT_ID}] ¡Desincronizado! Recibí R{incoming_rnd}, esperaba R{rnd}")


        if model.model is None:
            _ = model.load_data(1)

        weights = deserialize(token, shapes)
        model.set_weights(weights)

        x, y = model.load_data(NUM_SAMPLES)
        await model.train(x, y, round_num=rnd, epochs=EPOCHS)
        print(f"[{CLIENT_ID}] R{rnd} entrenada tras recibir de {PEER_ID}")

        token, shapes = serialize(model.get_weights())
        await send_to_peer(rnd, token, shapes)
        print(f"[{CLIENT_ID}] R{rnd} enviada a {PEER_ID}")

    print(f"[{CLIENT_ID}] ¡Entrenamiento completo!")




# ----------------------------------------
# Lanzamiento: servidor TCP + federated
# ----------------------------------------
async def main():
    server = await asyncio.start_server(handle_connection, HOST, PORT)
    print(f"[{CLIENT_ID}] escuchando en {HOST}:{PORT}")
    srv = asyncio.create_task(server.serve_forever())
    await run_federated()
    srv.cancel()

if __name__ == "__main__":
    asyncio.run(main())




