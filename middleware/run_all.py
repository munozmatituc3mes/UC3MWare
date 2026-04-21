"""
Arranca el servidor y N clientes en subprocesos, usando los scripts server.py y client.py dentro de middleware/
- Lee CLIENT_IDS desde middleware/.env para obtener la lista de clientes válidos.
- Permite indicar:
    --all           : inicia server + todos los clients de CLIENT_IDS
    --server        : inicia sólo el servidor
    --clients N     : inicia N clientes (los primeros N en CLIENT_IDS)
    --list id,id..  : inicia clientes concretos por id separados por coma
    --client id     : inicia un único cliente (útil para abrirlo en otra terminal)
    --with-server   : junto a --client, inicia además el servidor en background
    --no-server     : no iniciar el servidor (útil si el server ya está en marcha)
    --log-dir PATH  : directorio donde guardar logs (default: ./logs)
    --wait FLOAT    : tiempo de espera entre arrancar procesos (default: 0.5s)
Ejemplos:
    python run_all.py --all
    python run_all.py --server
    python run_all.py --clients 2
    python run_all.py --list client_1,client_2
    # ejecutar clientes por separado en distintas terminales:
    python run_all.py --client client_1
    python run_all.py --client client_2
    # arrancar cliente y servidor juntos desde la misma terminal:
    python run_all.py --client client_1 --with-server
"""
import argparse
import os
import sys
import subprocess
import threading
import time
from typing import Dict, List


class RunAll:
    def __init__(self, root_dir: str = None):
        self.ROOT = root_dir or os.path.abspath(os.path.dirname(__file__))
        self.ENV_PATH = os.path.join(self.ROOT, ".env")
        self.DEFAULT_LOG_DIR = os.path.join(self.ROOT, "logs")

    def parse_dotenv(self, path: str) -> Dict[str, str]:
        env = {}
        if not os.path.exists(path):
            return env
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
        return env

    def get_client_ids_from_env(self, env: Dict[str, str]) -> List[str]:
        return [x.strip() for x in env.get("CLIENT_IDS", "").split(",") if x.strip()]

    def ensure_log_dir(self, path: str):
        os.makedirs(path, exist_ok=True)

    def build_env_for_subprocess(self, dotenv: Dict[str, str]) -> Dict[str,str]:
        env = os.environ.copy()
        env.update(dotenv)
        return env

    def start_process(self, cmd: List[str], env: Dict[str,str], log_path: str, name: str):
        logfile = open(log_path, "ab", buffering=0)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)

        def _stream_worker():
            prefix = f"[{name}] "
            try:
                assert proc.stdout is not None
                for line in iter(proc.stdout.readline, b""):
                    if not line:
                        break
                    try: logfile.write(line)
                    except Exception: pass
                    try: text = line.decode(errors="replace").rstrip("\n")
                    except Exception: text = str(line)
                    print(prefix + text)
            finally:
                logfile.close()
        threading.Thread(target=_stream_worker, daemon=True).start()
        return proc

    def run(self, argv):
        parser = argparse.ArgumentParser(description="Launcher: server + multiple clients")
        group = parser.add_mutually_exclusive_group()
        group.add_argument("--all", action="store_true")
        group.add_argument("--server", action="store_true")
        group.add_argument("--clients", type=int)
        group.add_argument("--list", type=str)
        group.add_argument("--client", type=str, help="Inicia un único cliente")
        parser.add_argument("--with-server", action="store_true")
        parser.add_argument("--no-server", action="store_true")
        parser.add_argument("--log-dir", type=str, default=self.DEFAULT_LOG_DIR)
        parser.add_argument("--wait", type=float, default=0.5)
        args = parser.parse_args(argv)

        dotenv = self.parse_dotenv(self.ENV_PATH)
        client_ids = self.get_client_ids_from_env(dotenv)
        if not client_ids:
            print(f"No se encontraron CLIENT_IDS en {self.ENV_PATH}. Revisar .env", file=sys.stderr)
            sys.exit(1)

        procs = []
        env_for_proc = self.build_env_for_subprocess(dotenv)
        self.ensure_log_dir(args.log_dir)

        def launch_server():
            server_path = os.path.join(self.ROOT, "server.py")
            if not os.path.exists(server_path):
                print(f"No se encuentra {server_path}", file=sys.stderr)
                sys.exit(1)
            server_log = os.path.join(args.log_dir, "server.log")
            p = self.start_process([sys.executable, server_path], env_for_proc, server_log, "server")
            procs.append(("server", p))
            time.sleep(args.wait)

        def launch_client(cid):
            client_path = os.path.join(self.ROOT, "clientSplit.py")
            if not os.path.exists(client_path):
                print(f"No se encuentra {client_path}", file=sys.stderr)
                sys.exit(1)
            client_log = os.path.join(args.log_dir, f"{cid}.log")
            p = self.start_process([sys.executable, client_path, cid], env_for_proc, client_log, cid)
            procs.append((cid, p))
            time.sleep(args.wait)

        try:
            # --- Lógica de elección ---
            if args.client:
                cid = args.client.strip()
                if cid not in client_ids:
                    print(f"Cliente no válido: {cid}. Clientes válidos: {client_ids}", file=sys.stderr)
                    sys.exit(1)
                if args.with_server and not args.no_server:
                    launch_server()
                launch_client(cid)
            else:
                start_server = args.server or args.all or args.clients or args.list
                clients_to_start = []
                if args.all:
                    start_server = True
                    clients_to_start = client_ids
                elif args.server:
                    start_server = True
                elif args.clients:
                    n = args.clients
                    if n <= 0: sys.exit("El número de clientes debe ser > 0")
                    clients_to_start = client_ids[:n]
                    start_server = not args.no_server
                elif args.list:
                    specified = [x.strip() for x in args.list.split(",") if x.strip()]
                    invalid = [x for x in specified if x not in client_ids]
                    if invalid:
                        print(f"Clientes no válidos: {invalid}", file=sys.stderr)
                        sys.exit(1)
                    clients_to_start = specified
                    start_server = not args.no_server
                if args.no_server:
                    start_server = False

                if start_server:
                    launch_server()
                for cid in clients_to_start:
                    launch_client(cid)

            print("\n--- Procesos arrancados ---")
            for name, p in procs: print(f"{name}: pid={p.pid}")
            print("Pulsa Ctrl+C para terminar todos los procesos.\n")

            while True:
                alive = any(p.poll() is None for _, p in procs)
                if not alive: break
                time.sleep(1)

        except KeyboardInterrupt:
            print("Interrupción por usuario: terminando subprocesos...")
            for _, p in procs:
                try: p.terminate()
                except: pass
            time.sleep(1)
        finally:
            for _, p in procs:
                if p.poll() is None:
                    try: p.kill()
                    except: pass
            print("Hecho.")

if __name__ == "__main__":
    RunAll().run(sys.argv[1:])
