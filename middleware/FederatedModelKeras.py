import tensorflow as tf
from tensorflow import keras # type: ignore
from tensorflow.keras import layers #type: ignore
import numpy as np
from typing import List, Optional

class FederatedModel:
    """
    Modelo federado balanceado:
      - Parte privada: CNN más profunda pero ligera
      - Parte común: tamaño proporcional al vector compartido
    """
    def __init__(self, client_id: str, input_shape=(28, 28, 1), d_common=64, num_classes=10, lr=1e-3):
        self.client_id = client_id
        if client_id == "client_1":
            input_shape = (28, 23, 1)
        elif client_id == "client_2":
            input_shape = (23, 28, 1)
        self.input_shape = input_shape

        self.d_common = d_common
        self.num_classes = num_classes

        # ---------- MODELO PRIVADO ----------
        private_input = keras.Input(shape=self.input_shape, name="private_input")

        x = layers.Conv2D(32, 3, padding="same", activation="relu")(private_input)
        x = layers.MaxPooling2D(2)(x)

        x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
        x = layers.MaxPooling2D(2)(x)

        x = layers.Flatten()(x)
        x = layers.Dense(128, activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)

        shared_output = layers.Dense(d_common, activation="relu",
                                     name="shared_vector")(x)

        self.private_model = keras.Model(private_input, shared_output,
                                         name="private_model")

        # ---------- MODELO COMÚN ----------
        common_input = keras.Input(shape=(d_common,), name="common_input")
        y = layers.Dense(128, activation="relu")(common_input)
        logits = layers.Dense(num_classes, name="logits")(y)
        self.common_model = keras.Model(common_input, logits,
                                        name="common_model")

        # ---------- MODELO COMPLETO ----------
        output = self.common_model(self.private_model(private_input))
        self.full_model = keras.Model(private_input, output)

        self.full_model.compile(
            optimizer=keras.optimizers.Adam(lr),
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=["accuracy"]
        )

    # ========== Métodos Federados ==========

    def private_forward(self, x):
        return self.private_model(x, training=False)

    def common_forward(self, shared):
        return self.common_model(shared, training=False)

    def train(self, x, y, epochs=1, batch_size=64, round_num=None):
        history = self.full_model.fit(x, y, epochs=epochs,
                                      batch_size=batch_size, verbose=1)
        print(f"[{self.client_id}] loss={history.history['loss'][-1]:.4f}, "
              f"acc={history.history['accuracy'][-1]:.4f}")

    def evaluate(self, x, y):
        return self.full_model.evaluate(x, y, verbose=0)

    def get_common_weights(self) -> List[np.ndarray]:
        """Obtiene los pesos del módulo común (para enviar al servidor)."""
        return self.common_model.get_weights()

    def set_common_weights(self, weights: List[np.ndarray]):
        """Establece los pesos agregados recibidos del servidor."""
        self.common_model.set_weights(weights)
        
    def get_weights(self):
        return self.get_common_weights()

    def set_weights(self, weights):
        self.set_common_weights(weights)

    # ========== Datos MNIST + simulación clientes ==========
    def load_data(self, num_samples, class_range=None):
        (x, y), _ = keras.datasets.mnist.load_data()
        x = np.expand_dims(x / 255.0, -1)

        if class_range is not None:
            mask = np.isin(y, list(class_range))
            x, y = x[mask], y[mask]

        if len(x) > num_samples:
            idx = np.random.choice(len(x), num_samples, replace=False)
            x, y = x[idx], y[idx]

        x = self.crop_for_client(x)
        # x = crop_for_client(x)
        return x, y

    def load_test_data(self, class_range=None):
        _, (x, y) = keras.datasets.mnist.load_data()
        x = np.expand_dims(x / 255.0, -1)

        if class_range is not None:
            mask = np.isin(y, list(class_range))
            x, y = x[mask], y[mask]

        #x = self.crop_for_client(x)
        return x, y

    
    def _train_val_split(self, x, y, ratio=0.8):
        n = len(x)
        idx = np.random.permutation(n)
        split = int(n * ratio)

        # evitar errores con tamaños muy pequeños
        if split == 0: split = 1
        if split >= n: split = n - 1

        train_idx = idx[:split]
        val_idx = idx[split:]

        return (x[train_idx], y[train_idx]), (x[val_idx], y[val_idx])
    
    
    def evaluate_on_ranges(self, x_test, y_test, ranges: List[range]):
        results = {}
        for r in ranges:
            mask = np.isin(y_test, list(r))
            xr, yr = x_test[mask], y_test[mask] 
            # dependiendo del rango, se quedan solo las muestras con etiquetas 0, 1 o 2
            loss, acc = self.evaluate(xr, yr)
            results[f"{r.start}-{r.stop-1}"] = (loss, acc)
        return results
    
    # APLICA A 27X28 y al reves de los clientes
    # def crop_for_client(self, x: np.ndarray) -> np.ndarray:
    #     # x shape: (N, H, W, C)
    #     if self.client_id == "client_1":
    #         return x[:, :, :27, :]  # 28x27
    #     elif self.client_id == "client_2":
    #         return x[:, :27, :, :]  # 27x28
    #     else:
    #         return x
    
    # comparar con la 14 la de arriba, al ser comparativa justa, se elimina esa pero arriba
    # se ponen a cero lo de abajo que esta bien
    # APLICA a borrar fila o columna central y rellenarlo de ceros
    # def crop_for_client(self, x: np.ndarray) -> np.ndarray:
    #     # x shape: (N, 28, 28, 1)
    #     x = x.copy()
    
    #     if self.client_id == "client_1":
    #         # Cliente 1: eliminar la columna central (columna 14)
    #         x[:, :, 14, :] = 0.0

    #     elif self.client_id == "client_2":
    #         # Cliente 2: eliminar la fila central (fila 14)
    #         x[:, 14, :, :] = 0.0

    #    return x
    
    # APLICA a eliminar fila o columna central
    # def crop_for_client(self, x: np.ndarray) -> np.ndarray:
    #     # x shape: (N, 28, 28, 1)
    #     x = x.copy()

    #     if self.client_id == "client_1":
    #         # Cliente 1, eliminar la columna central (col 14)
    #         # axis 3, canales (profundidad)
    #         x = np.delete(x, 14, axis=2)  # ahora es (N, 28, 27, 1)

    #     elif self.client_id == "client_2":
    #         # Cliente 2, eliminar la fila central (fila 14)
    #         x = np.delete(x, 14, axis=1)  # ahora es (N, 27, 28, 1)
    #     return x
    
    # # APLICA a eliminar varias filas o columnas y rellenar de ceros
    # def crop_for_client(self, x: np.ndarray) -> np.ndarray:
    #     # x shape: (N, 28, 28, 1)
    #     x = x.copy()

    #     if self.client_id == "client_1":
    #         # Ejemplo: eliminar 2 columnas 
    #         cols_to_remove = [13, 14]  
    #         for col in cols_to_remove:
    #             x[:, :, col, :] = 0.0

    #     elif self.client_id == "client_2":
    #         # Ejemplo: eliminar 3 filas 
    #         rows_to_remove = [13, 14]  
    #         for row in rows_to_remove:
    #             x[:, row, :, :] = 0.0

    #     return x
    
    # APLICA a eliminar varias filas o columnas
    def crop_for_client(self, x: np.ndarray) -> np.ndarray:
        # x shape: (N, 28, 28, 1)
        x = x.copy()

        if self.client_id == "client_1":
            # Eliminar 2 columnas reales
            cols_to_remove = [18, 17, 16, 15, 14]
            # Es importante ordenar de mayor a menor para evitar desplazamientos de indice
            for col in sorted(cols_to_remove, reverse=True):
                x = np.delete(x, col, axis=2)  # ; ahora (N, 28, 27, 1) ;  (N, 28, 26, 1)

        elif self.client_id == "client_2":
            # Eliminar 3 filas reales
            rows_to_remove = [13, 14, 15, 16, 17, 18]
            for row in sorted(rows_to_remove, reverse=True):
                x = np.delete(x, row, axis=1)  # ; (N, 27, 28, 1) 

        return x


# TO DO: tengo que hacer reset para ver que los datos vayan bien



# añadir mas columnas a comparar en este modelo

# modelo global tal cual, ponerlo a 0 las columnas que has eliminado
# modelo partido en parte comun y en parte privada, eliminar las columnas de un cliente y de otro
# modelo global tal cual
# quitar 2 o 3 columnas/filas y comparar , tienen que ser las mismas

# hacer metodo de reset weights para reiniciar pesos a los iniciales, MIRAR A VER COMO SE HACE