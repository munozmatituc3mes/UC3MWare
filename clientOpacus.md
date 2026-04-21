# Cliente Federado con Opacus y Cifrado

Este proyecto implementa un **cliente federado** que utiliza **Opacus PrivacyEngine** para entrenamiento con **privacidad diferencial (DP)**. Los pesos se manejan de manera segura mediante **cifrado simétrico Fernet**, y la configuración se carga desde un archivo `.env`.

---

## Descripción general

Este módulo implementa un **cliente federado** que:

- Carga configuración desde un archivo `.env`.
- Entrena un modelo local en múltiples rondas y épocas.
- Integra Opacus para privacidad diferencial sobre los gradientes.
- Serializa y cifra los pesos usando Fernet para comunicaciones seguras.
- Permite actualizar pesos locales con pesos recibidos desde un servidor.

---

## Variables y configuración

Se cargan desde un archivo `.env`:

- `CLIENT_IDS`: Identificadores únicos de los clientes.
- `CLIENT_RANGES`: Rangos de clases asignadas por cliente (opcional).
- `KEY`: Clave simétrica para cifrado Fernet.
- `DP_EPSILON`: Parámetro ε de privacidad diferencial (default `10.0`).
- `DP_DELTA`: Parámetro δ de privacidad diferencial (default `1e-5`).
- `DP_CLIP_NORM`: Norma de clipping de gradientes (default `2.0`).
- Parámetros de entrenamiento: `NUM_SAMPLES`, `NUM_ROUNDS`, `EPOCHS`, `MODEL_TYPE`.
- `SERVER_ADDRESS`: Dirección del servidor para federated learning.

---

## Clase `EncryptedClient`

