# Modelo Federado con Preprocesamiento y Entrenamiento Local

Este módulo implementa la clase **FederatedModel**, diseñada para gestionar la carga de datos, preprocesamiento, construcción de modelos en TensorFlow y entrenamiento local en el contexto de aprendizaje federado.  
Está pensado para integrarse con clientes que participan en un ciclo de federated learning, facilitando la extracción, limpieza y estandarización de datos provenientes de ficheros Excel clínicos.

---

## Descripción general

El modelo realiza las siguientes tareas principales:

- Carga datos desde un fichero Excel (`database{source}.xlsx`).
- Preprocesa las características eliminando columnas irrelevantes, mapeando etiquetas y limpiando valores inconsistentes.
- Estandariza las variables de entrada con `StandardScaler`.
- Construye un modelo de red neuronal en TensorFlow.
- Entrena el modelo localmente por épocas.
- Devuelve y actualiza pesos para la sincronización federada.
- Permite evaluar el modelo en datos de test.

---

## Componentes principales

### Clase `FederatedModel`

#### Inicialización
- Recibe `client_id` y `source` como parámetros.
- Selecciona automáticamente el fichero `database{source}.xlsx`.
- Inicializa el modelo como `None` hasta la primera carga de datos.

#### Construcción del modelo
- `build_model(input_shape)`:
  - Red neuronal con:
    - Capa de entrada.
    - Capa oculta densa de 64 neuronas con activación *ReLU*.
    - Capa de salida densa con logits (para clasificación binaria).
  - Compilación con optimizador **Adam**, función de pérdida `BinaryCrossentropy(from_logits=True)` y métrica de precisión.

#### Limpieza de datos
- `clean_cell(cell)`:
  - Si la celda contiene una cadena como `"2,5,1"`, toma el primer número (`2`) y lo convierte en float.
- `clean_dataframe(df)`:
  - Aplica `clean_cell` a todas las columnas del dataframe.

#### Carga y preprocesamiento
- `load_data(num_samples=None, class_range=None)`:
  - Lee datos desde `database{source}.xlsx`.
  - Elimina columnas no relevantes (`patient_id`, `study_id`, etc.).
  - Convierte etiquetas `case_csPCa` a 1 (YES) y 0 (NO).
  - Limpia celdas inconsistentes y convierte a valores numéricos.
  - Rellena `NaN` con la mediana de cada columna.
  - Filtra por rango de clases (`class_range`) si se especifica.
  - Limita a `num_samples` si se solicita.
  - Estandariza características con `StandardScaler`.
  - Inicializa el modelo si aún no ha sido creado.

#### Entrenamiento
- `async train(x_train, y_train, round_num)`:
  - Entrena el modelo una época sobre los datos locales.
  - Mide y registra el tiempo de entrenamiento.
  - Compatible con ejecución asincrónica (`asyncio`).

#### Gestión de pesos
- `get_weights()`:
  - Devuelve los pesos actuales del modelo.
- `set_weights(weights)`:
  - Establece los pesos del modelo con los recibidos del servidor o pares.

#### Evaluación
- `load_test_data(class_range=None)`:
  - Carga todo el dataset, aplica el mismo preprocesamiento y separa en **train/test** (80/20).
- `evaluate(x_test, y_test)`:
  - Evalúa el modelo en el conjunto de test.
  - Devuelve `loss` y `accuracy`.

---

## Flujo de ejecución

1. Se instancia la clase con `client_id` y `source`.
2. Se cargan los datos desde el fichero Excel correspondiente.
3. Se limpian y preprocesan los datos.
4. Se construye el modelo de TensorFlow.
5. El cliente entrena localmente durante varias rondas.
6. Se obtienen los pesos entrenados para enviarlos en federated learning.
7. Se reciben pesos globales y se actualiza el modelo local.
8. Al finalizar, se evalúa el modelo en un conjunto de test.

---
