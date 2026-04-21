import pandas as pd
import numpy as np
import tensorflow as tf
import time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class FederatedModel:
    def __init__(self, client_id, source=1):
        self.client_id = client_id
        self.source = source  # selecciona database{source}.xlsx
        self.model = None

    def build_model(self, input_shape):
        model = tf.keras.Sequential([
            tf.keras.layers.Input(input_shape),
            tf.keras.layers.Dense(64, activation='relu'),
            tf.keras.layers.Dense(1, activation=None),  # salida logits
        ])
        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-4, clipnorm=1.0),
            loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
            metrics=['accuracy']
        )
        return model

    def clean_cell(self, cell):
        if isinstance(cell, str):
            # Tomar solo el primer número antes de una coma y convertir a float
            first_num = cell.split(',')[0]
            try:
                return float(first_num)
            except:
                return np.nan
        return cell

    def clean_dataframe(self, df):
        for col in df.columns:
            df[col] = df[col].apply(self.clean_cell)
        return df

    def load_data(self, num_samples=None, class_range=None):
        """
        Carga datos de la fuente especificada (database{source}.xlsx),
        aplica preprocesamiento y devuelve X, y. Inicializa el modelo si es la primera vez.
        """
        filename = f"database{self.source}.xlsx"
        df = pd.read_excel(filename)
        # Eliminar columnas no relevantes si existen
        df = df.drop(columns=['patient_id', 'study_id', 'mri_date', 'histopath_type', 'lesion_GS'], errors='ignore')
        # Mapeo de etiquetas
        df['case_csPCa'] = df['case_csPCa'].map({'YES': 1, 'NO': 0})

        # Limpiar celdas con valores tipo '2,5,1'
        df = self.clean_dataframe(df)

        # Convertir a numérico y rellenar NaNs con medianas
        df = df.apply(pd.to_numeric, errors='coerce').fillna(df.median())

        X = df.drop(columns=['case_csPCa']).values
        y = df['case_csPCa'].values

        # Filtrado por clase si se especifica
        if class_range is not None:
            mask = np.isin(y, class_range)
            X, y = X[mask], y[mask]

        # Muestreo si se indica
        if num_samples:
            X, y = X[:num_samples], y[:num_samples]

        # Estandarizar características
        scaler = StandardScaler().fit(X)
        X = scaler.transform(X)

        # Inicializar el modelo según forma de entrada
        if self.model is None:
            self.model = self.build_model(X.shape[1:])

        return X, y

    async def train(self, x_train, y_train, round_num):
        """
        Entrena una época y registra tiempo. Compatible con asyncio.
        """
        start = time.time()
        self.model.fit(x_train, y_train, batch_size=32, verbose=0)
        print(f"[Client {self.client_id}] Round {round_num}: {time.time() - start:.2f}s")

    def get_weights(self):
        return self.model.get_weights()

    def set_weights(self, weights):
        self.model.set_weights(weights)

    def load_test_data(self, class_range=None):
        """
        Carga todo el dataset, aplica preprocesamiento y separa en test.
        """
        X, y = self.load_data(None, class_range)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        return X_test, y_test

    def evaluate(self, x_test, y_test):
        loss, acc = self.model.evaluate(x_test, y_test, verbose=0)
        print(f"[Client {self.client_id}] Evaluation → loss: {loss:.4f}, accuracy: {acc:.4f}")
        return loss, acc


