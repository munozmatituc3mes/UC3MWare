# Modelo Federado con MNIST

Este módulo implementa la clase **FederatedModel**, diseñada para entrenar y evaluar modelos locales sobre el dataset **MNIST** en el contexto de *federated learning*.  
El objetivo es que cada cliente cargue sus propios datos, entrene el modelo de manera independiente y comparta los pesos con el servidor o sus pares.

---

## Descripción general

El modelo realiza las siguientes tareas principales:

- Carga el dataset **MNIST** desde `tf.keras.datasets`.
- Filtra clases específicas y selecciona un número de muestras si se indica.
- Normaliza y baraja las imágenes.
- Construye una red neuronal en TensorFlow con salida de 10 clases (dígitos 0–9).
- Entrena el modelo localmente por épocas.
- Devuelve y actualiza pesos del modelo.
- Evalúa el rendimiento en un conjunto de test.

---

## Componentes principales

### Clase `FederatedModel`

#### Inicialización
- Recibe `client_id` como parámetro.
- Inicializa el modelo como `None` hasta la primera carga de datos.

#### Construcción del modelo
- `build_model(input_shape)`:
  - Red neuronal con:
    - Capa de entrada con `input_shape` (28×28).
    - Capa `Flatten()` para aplanar la imagen.
    - Capa densa de 256 neuronas con activación *ReLU*.
    - Capa de salida densa con 10 neuronas y activación *Softmax*.
  - Compilación con optimizador **Adam**, pérdida `sparse_categorical_crossentropy` y métrica de precisión.

#### Carga y preprocesamiento
- `load_data(num_samples=None, class_range=None)`:
  - Descarga el dataset de entrenamiento **MNIST**.
  - Filtra por rango de clases (`class_range`) si se especifica.
  - Limita el número de muestras a `num_samples` si se indica.
  - Normaliza las imágenes dividiendo entre 255.0.
  - Baraja aleatoriamente los datos.
  - Inicializa el modelo si es la primera vez que se cargan los datos.

#### Entrenamiento
- `async train(x_train, y_train, round_num, epochs=1)`:
  - Entrena el modelo en los datos locales.
  - Compatible con `asyncio` (aunque el entrenamiento en sí es síncrono).
  - Registra tiempo de entrenamiento por ronda.

#### Gestión de pesos
- `get_weights()`:
  - Devuelve los pesos actuales del modelo.
- `set_weights(weights)`:
  - Actualiza los pesos con los recibidos del servidor o pares.

#### Evaluación
- `load_test_data(class_range=None)`:
  - Carga el dataset de **test MNIST**.
  - Filtra por rango de clases (`class_range`) si se especifica.
  - Normaliza las imágenes.
- `evaluate(x_test, y_test)`:
  - Evalúa el modelo en el conjunto de test.
  - Devuelve `loss` y `accuracy`.

---

## Flujo de ejecución

1. Se instancia la clase con el `client_id`.
2. Se cargan datos de entrenamiento desde MNIST.
3. Se construye el modelo con la forma de entrada `(28,28)`.
4. Cada cliente entrena localmente con su subconjunto de datos.
5. Se obtienen los pesos y se comparten en el ciclo de federated learning.
6. Se reciben pesos globales y se actualiza el modelo local.
7. Al finalizar, se evalúa en los datos de test.

---

