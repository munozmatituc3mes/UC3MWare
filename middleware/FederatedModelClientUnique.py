import asyncio
import time
import random
import hashlib
import base64
import hmac
import numpy as np
import tensorflow as tf
from cryptography.fernet import Fernet

# Clave de cifrado compartida con el servidor
KEY = b'PazTuDyiUglZLSfEbFGuE7NMrVAVG8k3SdJe1scpqW4='

class FederatedModel:
    """
    Encapsula el modelo de TensorFlow para el aprendizaje federado.
    """
    def __init__(self, client_id):
        self.client_id = client_id
        self.model = self.build_model()

    def build_model(self):
        """Builds and compiles an improved MNIST classification model inspired by Kaggle notebooks."""

        # Set reproducible seed based on client ID
        seed = int(hashlib.sha256(self.client_id.encode()).hexdigest(), 16) % (2**32 - 1)
        tf.random.set_seed(seed)

        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(28, 28)),
            tf.keras.layers.Flatten(),

            tf.keras.layers.Dense(256, kernel_initializer=tf.keras.initializers.HeNormal(seed=seed)),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Activation('relu'),

            tf.keras.layers.Dense(128, kernel_initializer=tf.keras.initializers.HeNormal(seed=seed)),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Activation('relu'),
            tf.keras.layers.Dropout(0.3),

            tf.keras.layers.Dense(64, kernel_initializer=tf.keras.initializers.HeNormal(seed=seed)),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Activation('relu'),
            tf.keras.layers.Dropout(0.2),

            tf.keras.layers.Dense(10, activation='softmax')
        ])

        optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
        model.compile(optimizer=optimizer,
                    loss='sparse_categorical_crossentropy',
                    metrics=['accuracy'])

        return model

    def get_weights(self):
        """Obtiene los pesos actuales del modelo."""
        return self.model.get_weights()

    def set_weights(self, weights):
        """Establece los pesos del modelo."""
        self.model.set_weights(weights)

    def train(self, x_train, y_train, epochs=3, batch_size=128):
        """Entrena el modelo con los datos proporcionados y mide el tiempo que tarda."""
        start_time = time.time()  # Hora de inicio
        self.model.fit(x_train, y_train, epochs=epochs, batch_size=batch_size, verbose=1)
        end_time = time.time()  # Hora de finalización
        
        # Calculando el tiempo transcurrido
        training_time = end_time - start_time
        print(f"Tiempo de entrenamiento: {training_time:.2f} segundos")

    def evaluate(self, x_test, y_test):
        """Evalúa el modelo y devuelve la pérdida, la precisión y mide el tiempo que tarda."""
        start_time = time.time()  # Hora de inicio
        loss, accuracy = self.model.evaluate(x_test, y_test, verbose=0)
        end_time = time.time()  # Hora de finalización
        
        # Calculando el tiempo transcurrido
        evaluation_time = end_time - start_time
        print(f"Tiempo de evaluación: {evaluation_time:.2f} segundos")
        
        # Retornar los valores de pérdida y precisión
        return loss, accuracy

