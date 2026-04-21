# Parámetros de Configuración (.env)

Este archivo define las variables de entorno que controlan el funcionamiento del sistema de aprendizaje federado con cifrado, autenticación y privacidad diferencial.  

---

## Seguridad y Autenticación
  
- **CLIENT_IDS**: lista separada por comas. Identificadores únicos de los clientes que participarán en el entrenamiento.  
- **CLIENT_<ID>_PWD**: string. Contraseña asociada a cada cliente definido en CLIENT_IDS.  

---

## Datos y Entrenamiento

- **EPOCHS**: entero. Número de épocas de entrenamiento locales en cada cliente antes de enviar los pesos al servidor.  
- **CLIENT_RANGES**: lista separada por comas con rangos A-B. Define las clases de datos asignadas a cada cliente en el mismo orden que CLIENT_IDS.  
- **MODEL_TYPE**: string. Tipo de modelo que se entrenará, como mnist, cifar10 o custom.  

---

## Servidor

- **SERVER_ADDRESS**: string tipo URL. Dirección del servidor de agregación.  
- **EXPECTED_CLIENTS**: entero. Número esperado de clientes que participarán en cada ronda.  
- **ROUND_TIMEOUT**: entero en segundos. Tiempo máximo de espera para recibir los pesos de todos los clientes en una ronda.  
- **AGG_TYPE**: string. Tipo de agregación a usar en el servidor, puede ser SimpleAvgAggregator o WeightedAggregator.  
- **PORT**: entero. Puerto donde correrá el servidor.  

---

## Parámetros de Federated Learning

- **NUM_SAMPLES**: entero. Número de muestras de entrenamiento que se usarán por cliente.  
- **NUM_ROUNDS**: entero. Número de rondas de federated learning que se ejecutarán.  

---

## Privacidad Diferencial

- **DP_MECHANISM**: string. Mecanismo de ruido usado en privacidad diferencial, puede ser gaussian o laplace.  
- **DP_EPSILON**: número decimal. Parámetro de privacidad epsilon, cuanto más bajo mayor privacidad.  
- **DP_DELTA**: número decimal. Parámetro de privacidad delta.  
- **DP_CLIP_NORM**: número decimal. Norma de recorte aplicada a los gradientes o pesos antes de añadir ruido.  

---

## Modos de Encriptación

- **ENCRYPTION_MODE**: string. Define el esquema de protección aplicado al intercambio de pesos, puede ser normal, dp o homomorphic.  
