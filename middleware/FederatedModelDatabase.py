import pandas as pd
import tensorflow as tf
from tensorflow import keras # type: ignore
from tensorflow.keras import layers  # type: ignore
import numpy as np
from typing import List, Optional, Tuple

THIS_CLIENT = "client_1"
csv_path = "C:/Users/pinks/ARTIFACTS/middleware/synthetic_clinical_dataset.csv"

class FederatedModel:
    """
    Modelo federado tabular:
      - private_model: cada cliente ve columnas distintas o vector global con ceros.
      - common_model: parte común para clasificación final.
    """

    def __init__(self, client_id: str, csv_path: str = csv_path, d_common: int = 64,
                 num_classes: int = 2, lr: float = 1e-3, use_global_input: bool = False):
        self.client_id = client_id
        self.use_global_input = use_global_input

        # --- 1) Leer dataframe global
        df_full = pd.read_csv(csv_path)

        # --- Limpieza básica de datos

        # Corregir la columna 'mortality' si tiene valores no numéricos
        df_full["mortality"] = pd.to_numeric(df_full["mortality"], errors='coerce')

        # Reemplazar NaN en columnas numéricas con la media de cada columna
        for col in df_full.select_dtypes(include=[np.number]).columns:
            df_full[col].fillna(df_full[col].mean(), inplace=True)

        # Aplicar get_dummies a columnas categóricas originales si existen
        categorical_cols = ["sex", "diagnosis"]
        existing_cats = [c for c in categorical_cols if c in df_full.columns]
        df_full = pd.get_dummies(df_full, columns=existing_cats, drop_first=True)

        # --- Convertir cualquier columna booleana restante (incluyendo las dummies) a enteros
        for col in df_full.columns:
            if df_full[col].dtype == bool:
                df_full[col] = df_full[col].astype(int)

        if "mortality" not in df_full.columns:
            raise ValueError("CSV must contain 'mortality' column (label).")
        self.global_feature_names = [c for c in df_full.columns if c != "mortality"]
        self.global_input_dim = len(self.global_feature_names)

        # --- 2) Construir dataset del cliente (eliminando columnas según cliente)
        X_client, y_client, client_feature_names = self._load_client_df(df_full, client_id)

        # --- 3) Definir input según use_global_input
        if use_global_input:
            X_for_model = self.zero_fill_missing_columns(X_client, client_feature_names)
            input_dim = self.global_input_dim
            self.feature_names_used = self.global_feature_names
        else:
            X_for_model = X_client.copy()
            input_dim = X_for_model.shape[1]
            self.feature_names_used = client_feature_names

        # --- Guardar CSV limpio
        clean_csv_path = "C:/Users/pinks/ARTIFACTS/synthetic_clinical_dataset_clean.csv"
        df_full.to_csv(clean_csv_path, index=False)
        print(f"CSV limpio guardado en: {clean_csv_path}")

        self.X_train = X_for_model.astype(np.float32)
        self.y_train = y_client.astype(int)

        print(f"[{self.client_id}] Dataset cargado.")
        print(f"[{self.client_id}] use_global_input={use_global_input}")
        print(f"[{self.client_id}] muestras: {self.X_train.shape[0]}, input_dim: {input_dim}")

        self.d_common = d_common
        self.num_classes = num_classes

        # ---------- MODELO PRIVADO ----------
        private_input = keras.Input(shape=(input_dim,), name="private_input")
        x = layers.Dense(64, activation="relu")(private_input)
        x = layers.Dense(64, activation="relu")(x)
        shared_output = layers.Dense(d_common, activation="relu", name="shared_vector")(x)
        self.private_model = keras.Model(inputs=private_input, outputs=shared_output, name="private_model")

        # ---------- MODELO COMÚN ----------
        common_input = keras.Input(shape=(d_common,), name="common_input")
        y = layers.Dense(64, activation="relu")(common_input)
        logits = layers.Dense(num_classes, name="logits")(y)
        self.common_model = keras.Model(inputs=common_input, outputs=logits, name="common_model")

        # ---------- MODELO COMPLETO ----------
        x = self.private_model(private_input)
        output = self.common_model(x)
        self.full_model = keras.Model(inputs=private_input, outputs=output, name="federated_full_tabular")
        self.full_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=lr),
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=["accuracy"],
        )

    # -----------------------
    # Helpers: dataset por cliente
    # -----------------------
    def _load_client_df(self, df_full: pd.DataFrame, client_id: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        df = df_full.copy()
        if client_id == "client_1" and "glucose" in df.columns:   
            df = df.drop(columns=["glucose"])
        elif client_id == "client_2" and "cholesterol" in df.columns:
            df = df.drop(columns=["cholesterol"])

        y = df["mortality"].astype(int).values
        X = df.drop(columns=["mortality"]).values.astype(np.float32)
        feature_names = [c for c in df.columns if c != "mortality"]
        return X, y, feature_names

    def zero_fill_missing_columns(self, X_client: np.ndarray, client_feature_names: List[str]) -> np.ndarray:
        N = X_client.shape[0]
        X_full = np.zeros((N, self.global_input_dim), dtype=np.float32)
        global_idx = {f: i for i, f in enumerate(self.global_feature_names)}
        client_idx = {f: i for i, f in enumerate(client_feature_names)}
        for feat, i_client in client_idx.items():
            if feat in global_idx:
                i_global = global_idx[feat]
                X_full[:, i_global] = X_client[:, i_client]
        return X_full

    # -----------------------
    # Datos de entrenamiento/test
    # -----------------------
    def load_data(self, num_samples: Optional[int] = None, class_range: Optional[range] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Retorna (X, y) para entrenar.
        - Si se proporciona class_range, filtrar por esos valores.
        - Si se proporciona num_samples, retorna ese número de muestras (después de filtrar).
        """
        X, y = self.X_train, self.y_train

        # Filtrar por class_range (por ejemplo, class_range puede estar en range(0,5))
        if class_range is not None:
            # class_range podría venir como string tipo "0-4" en otra parte, 
            # pero aquí se espera un objeto range
            mask = np.isin(y, list(class_range))
            X, y = X[mask], y[mask]

        # Si se proporciona num_samples, recortar después del filtrado
        if num_samples is not None and isinstance(num_samples, int) and num_samples < len(y):
            return X[:num_samples], y[:num_samples]

        return X, y

    def load_test_data(self, num_samples: Optional[int] = None, class_range: Optional[range] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Función de compatibilidad para cargar datos de test. Acepta:
        - load_test_data()                     -> conjunto de test completo
        - load_test_data(num_samples=<int>)    -> primeros num_samples
        - load_test_data(class_range=<range>)  -> muestras cuyas etiquetas estén en ese rango
        - Se pueden proporcionar ambos argumentos (primero filtrar, luego recortar)
        """
        return self.load_data(num_samples=num_samples, class_range=class_range)


    # -----------------------
    # Entrenamiento y evaluación
    # -----------------------
    def train(self, X: np.ndarray, y: np.ndarray, epochs: int = 1, batch_size: int = 32, round_num: Optional[int] = None):
        history = self.full_model.fit(X, y, epochs=epochs, batch_size=batch_size, verbose=1)
        loss = history.history["loss"][-1]
        acc = history.history["accuracy"][-1]
        if round_num is not None:
            print(f"[{self.client_id}] Ronda {round_num}: pérdida={loss:.4f}, precisión={acc:.4f}")
        else:
            print(f"[{self.client_id}] pérdida={loss:.4f}, precisión={acc:.4f}")
        return loss, acc

    def evaluate(self, X: Optional[np.ndarray] = None, y: Optional[np.ndarray] = None):
        if X is None or y is None:
            X, y = self.X_train, self.y_train
        loss, acc = self.full_model.evaluate(X, y, verbose=0)
        return loss, acc


    # -----------------------
    # Pesos federados
    # -----------------------
    def get_common_weights(self) -> List[np.ndarray]:
        return self.common_model.get_weights()

    def set_common_weights(self, weights: List[np.ndarray]):
        self.common_model.set_weights(weights)

    def get_weights(self):
        return self.get_common_weights()

    def set_weights(self, weights):
        self.set_common_weights(weights)

    
    # -----------------------
    # Gradientes federados
    # -----------------------
    def get_gradients(self, X: np.ndarray, y: np.ndarray, learning_rate: float = 1.0) -> List[np.ndarray]:
        """
        Retorna gradientes estimados del common_model tras un batch de entrenamiento.
        """
        # Guardar pesos actuales
        old_weights = [w.copy() for w in self.common_model.get_weights()]

        # Entrenar un batch con learning_rate escalado
        tmp_optimizer = keras.optimizers.SGD(learning_rate=learning_rate)
        self.full_model.compile( # compilar el modelo temporal
            optimizer=tmp_optimizer,
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        )
        self.full_model.train_on_batch(X, y) # actualiza temporalmente los pesos de full_model

        # Obtener pesos nuevos del common_model
        new_weights = self.common_model.get_weights()

        # Calcular "gradientes" como diferencia de pesos
        grads = [new - old for new, old in zip(new_weights, old_weights)] 

        # TODO: mirar la formula
        # Restaurar pesos originales
        # Se revierten los pesos a su estado original, porque solo queríamos calcular los gradientes, no aplicarlos todavía.
        self.common_model.set_weights(old_weights)

        return grads

    def set_gradients(self, grads: List[np.ndarray], learning_rate: float = 1.0):
        """
        Aplica gradientes al common_model: weights_new = weights_old + lr * grads
        """
        weights = self.common_model.get_weights()
        updated_weights = [w + learning_rate * g for w, g in zip(weights, grads)]
        self.common_model.set_weights(updated_weights)


# --------------------------
# Crear instancia
# --------------------------
model_handler = FederatedModel(client_id=THIS_CLIENT, csv_path=csv_path, use_global_input=True)
model_handler.train(*model_handler.load_data(num_samples=256), epochs=3, batch_size=32)

