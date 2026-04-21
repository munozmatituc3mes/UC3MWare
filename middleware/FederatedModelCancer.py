import pandas as pd
import tensorflow as tf
from tensorflow import keras # type: ignore
from tensorflow.keras import layers # type: ignore
import numpy as np
from typing import List, Optional, Tuple

THIS_CLIENT = "client_1"
csv_path = "C:/Users/pinks/ARTIFACTS/risk_factors_cervical_cancer.csv"
LABEL = "Biopsy"


# ==========================
# Cargar y limpiar dataset
# ==========================
df = pd.read_csv(csv_path)
df = df.replace("?", np.nan).astype(float)
df = df.fillna(df.mean())
df[LABEL] = df[LABEL].astype(int)

# ==========================
# DESCARGAR DATASET LIMPIO
# ==========================
clean_csv_path = "C:/Users/pinks/ARTIFACTS/risk_factors_cervical_cancer_clean.csv"
df.to_csv(clean_csv_path, index=False)
print(f"CSV limpio guardado en: {clean_csv_path}")

# ==========================
# Simulación de clientes
# ==========================
# client_splits = {
#     "Hospital 1": df.drop(columns=["STDs:HPV", "STDs:HIV"], errors="ignore"),
#     "Hospital 2": df.drop(columns=["Smokes", "Smokes (years)"], errors="ignore")
# }

# ==========================
# Función de checklist
# ==========================
def validate_dataset(df, label, clients=None):
    print("\n===== DATA VALIDATION CHECKLIST =====\n")
    
    # 1. Valores faltantes
    missing = df.isnull().sum() 
    missing_pct = (missing / len(df)) * 100
    print(">> Missing values per column:")
    print(pd.DataFrame({"count": missing, "percent": missing_pct}))
    
    # 2. Estadísticos básicos
    print("\n>> Basic statistics (min, max, mean):")
    print(df.describe().T[["min", "max", "mean"]])
    
    # 3. Distribución del target
    print("\n>> Target distribution:")
    counts = df[label].value_counts()
    proportions = df[label].value_counts(normalize=True)
    print(pd.DataFrame({"count": counts, "proportion": proportions}))
    
    # 4. Tamaños y proporción de clases por cliente
    if clients:
        print("\n>> Per-client summary:")
        for name, df_client in clients.items():
            print(f"\n{name}:")
            print(f"Number of samples: {len(df_client)}")
            counts = df_client[label].value_counts()
            proportions = df_client[label].value_counts(normalize=True)
            print(pd.DataFrame({"count": counts, "proportion": proportions}))

# ==========================
# Ejecutar checklist
# ==========================
validate_dataset(df, LABEL) #, client_splits)

class FederatedModel:
    def __init__(self, client_id: str, csv_path: str = csv_path, d_common: int = 64,
                 num_classes: int = 2, lr: float = 1e-3, use_global_input: bool = False):

        self.client_id = client_id
        self.use_global_input = use_global_input

        # --- 1) Leer dataset ---
        df_full = pd.read_csv(csv_path)

        # --- 2) Limpieza ---
        df_full = df_full.replace("?", np.nan)
        df_full = df_full.astype(float)
        df_full = df_full.fillna(df_full.mean())

        # ELIMINAR DATA LEAKAGE, hinselmann, schiller y citology 
        diagnosis_cols = ["Hinselmann", "Schiller", "Citology"]
        df_full = df_full.drop(columns=diagnosis_cols, errors="ignore")

        # asegurar label binaria
        df_full[LABEL] = df_full[LABEL].astype(int)

        if LABEL not in df_full.columns:
            raise ValueError(f"CSV must contain '{LABEL}' column.")

        self.global_feature_names = [c for c in df_full.columns if c != LABEL]
        self.global_input_dim = len(self.global_feature_names)

        # --- 3) dataset cliente ---
        X_client, y_client, client_feature_names = self._load_client_df(df_full, client_id)

        # --- 4) input ---
        if use_global_input:
            X_for_model = self.zero_fill_missing_columns(X_client, client_feature_names)
            input_dim = self.global_input_dim
            self.feature_names_used = self.global_feature_names
        else:
            X_for_model = X_client.copy()
            input_dim = X_for_model.shape[1]
            self.feature_names_used = client_feature_names

        # --- 5) normalización ---
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_for_model = scaler.fit_transform(X_for_model)

        self.X_train = X_for_model.astype(np.float32)
        self.y_train = y_client.astype(int)

        print(f"[{self.client_id}] Dataset cargado.")
        print(f"[{self.client_id}] muestras: {self.X_train.shape[0]}, input_dim: {input_dim}")

        self.d_common = d_common
        self.num_classes = num_classes

        # ---------- MODELO PRIVADO ----------
        private_input = keras.Input(shape=(input_dim,), name="private_input")
        x = layers.Dense(64, activation="relu")(private_input)
        x = layers.Dense(64, activation="relu")(x)
        shared_output = layers.Dense(d_common, activation="relu", name="shared_vector")(x)

        self.private_model = keras.Model(inputs=private_input, outputs=shared_output)

        # ---------- MODELO COMÚN ----------
        common_input = keras.Input(shape=(d_common,), name="common_input")
        y = layers.Dense(64, activation="relu")(common_input)
        logits = layers.Dense(num_classes)(y)

        self.common_model = keras.Model(inputs=common_input, outputs=logits)

        # ---------- MODELO COMPLETO ----------
        x = self.private_model(private_input)
        output = self.common_model(x)

        self.full_model = keras.Model(inputs=private_input, outputs=output)

        self.full_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=lr),
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=["accuracy"],
        )

    # -----------------------
    # CLIENT DATA
    # -----------------------
    def _load_client_df(self, df_full: pd.DataFrame, client_id: str):
        df = df_full.copy()

        # simulación federada
        if client_id == "client_1":
            df = df.drop(columns=["STDs:HPV", "STDs:HIV"], errors="ignore")
        elif client_id == "client_2":
            df = df.drop(columns=["Smokes", "Smokes (years)"], errors="ignore")

        y = df[LABEL].values # lo que se quiere predecir
        X = df.drop(columns=[LABEL]).values.astype(np.float32) # features inputs del modelo
        feature_names = [c for c in df.columns if c != LABEL]

        return X, y, feature_names

    def zero_fill_missing_columns(self, X_client, client_feature_names):
        N = X_client.shape[0]
        X_full = np.zeros((N, self.global_input_dim), dtype=np.float32)

        global_idx = {f: i for i, f in enumerate(self.global_feature_names)}
        client_idx = {f: i for i, f in enumerate(client_feature_names)}

        for feat, i_client in client_idx.items():
            if feat in global_idx:
                X_full[:, global_idx[feat]] = X_client[:, i_client]

        return X_full

    # -----------------------
    # DATA
    # -----------------------
    def load_data(self, num_samples=None, class_range=None):
        X, y = self.X_train, self.y_train

        if class_range is not None:
            mask = np.isin(y, list(class_range))
            X, y = X[mask], y[mask]

        # evitar error si num_samples no es int
        if isinstance(num_samples, int) and num_samples < len(y):
            return X[:num_samples], y[:num_samples]

        return X, y

    def load_test_data(self, num_samples=None, class_range=None):
        return self.load_data(num_samples, class_range)

    # -----------------------
    # TRAIN / EVAL
    # -----------------------
    def train(self, X, y, epochs=1, batch_size=32, round_num=None):
        print(f"[{self.client_id}] Round {round_num}")
        
        history = self.full_model.fit(X, y, epochs=epochs, batch_size=batch_size, verbose=1)
        loss = history.history["loss"][-1]
        acc = history.history["accuracy"][-1]
        
        print(f"[{self.client_id}] loss={loss:.4f}, acc={acc:.4f}")
        return loss, acc

    def evaluate(self, X=None, y=None):
        if X is None or y is None:
            X, y = self.X_train, self.y_train
        return self.full_model.evaluate(X, y, verbose=0)

    # -----------------------
    # FEDERATED WEIGHTS
    # -----------------------
    def get_common_weights(self):
        return self.common_model.get_weights()

    def set_common_weights(self, weights):
        self.common_model.set_weights(weights)

    def get_weights(self):
        return self.get_common_weights()

    def set_weights(self, weights):
        self.set_common_weights(weights)

    # -----------------------
    # GRADIENTS 
    # -----------------------
    def get_gradients(self, X, y, learning_rate=1.0):
        old_weights = [w.copy() for w in self.common_model.get_weights()]

        tmp_optimizer = keras.optimizers.SGD(learning_rate=learning_rate)
        self.full_model.compile(
            optimizer=tmp_optimizer,
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        )

        self.full_model.train_on_batch(X, y)

        new_weights = self.common_model.get_weights()
        grads = [new - old for new, old in zip(new_weights, old_weights)]

        self.common_model.set_weights(old_weights)
        return grads

    def set_gradients(self, grads, learning_rate=1.0):
        weights = self.common_model.get_weights()
        updated_weights = [w + learning_rate * g for w, g in zip(weights, grads)]
        self.common_model.set_weights(updated_weights)


# --------------------------
# RUN
# --------------------------
model_handler = FederatedModel(
    client_id=THIS_CLIENT,
    clean_csv_path=clean_csv_path,
    use_global_input=True
)

model_handler.train(*model_handler.load_data(num_samples=256), epochs=3, batch_size=32)