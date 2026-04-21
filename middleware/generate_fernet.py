#!/usr/bin/env python3
"""
Lee CLIENT_IDS de .env (maestro) y crea middleware/.env.<client> para cada cliente,
añadiendo una FERNET_KEY exclusiva por cliente.
"""
import os, base64, secrets
from dotenv import dotenv_values

MASTER_ENV = os.path.join(os.getcwd(), 'middleware', '.env')
OUT_DIR = "middleware"

master = dotenv_values(MASTER_ENV)
client_ids_raw = master.get("CLIENT_IDS", "")
client_ids = [c.strip() for c in client_ids_raw.split(",") if c.strip()]

if not client_ids:
    raise SystemExit("CLIENT_IDS no encontrado en .env maestro. Edita .env y añade CLIENT_IDS=a,b")

os.makedirs(OUT_DIR, exist_ok=True)

for cid in client_ids:
    out_path = os.path.join(OUT_DIR, f".env.{cid}")
    if os.path.exists(out_path):
        print(f"[skipping] {out_path} ya existe (no se sobreescribirá).")
        continue

    with open(out_path, "w") as of:
        # Copiar variables del maestro (excepto FERNET_KEY global)
        for k, v in master.items():
            if v is None:
                continue
            if k == "FERNET_KEY":
                continue
            of.write(f"{k}={v}\n")

        # Añadir FERNET_KEY exclusivo por cliente
        key = base64.urlsafe_b64encode(secrets.token_bytes(32)).decode()
        of.write(f"FERNET_KEY={key}\n")

    print(f"[wrote] {out_path} (FERNET_KEY añadido)")
