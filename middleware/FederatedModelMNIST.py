import numpy as np
import tensorflow as tf
import time
from sklearn.model_selection import train_test_split

class FederatedModel:
    def __init__(self, client_id):
        self.client_id = client_id
        self.model     = None

    def build_model(self, input_shape):
        model = tf.keras.Sequential([
            tf.keras.layers.Input(input_shape + (1,)),  # añadir canal
            tf.keras.layers.Reshape(target_shape=(28,28,1)),  # asegurar shape 28x28x1
            tf.keras.layers.Conv2D(32, (3,3), activation='relu', padding='same'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D((2,2)),
            tf.keras.layers.Conv2D(64, (3,3), activation='relu', padding='same'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D((2,2)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(10, activation='softmax')
        ])
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        return model


    def load_data(self, num_samples=None, class_range=None):
        """
        Carga el conjunto MNIST, filtra clases y número de muestras, baraja,
        inicializa el modelo con input_shape si es la primera vez.
        """
        (x, y), _ = tf.keras.datasets.mnist.load_data()

        # Filtrado por clase si se especifica
        if class_range is not None:
            mask = np.isin(y, class_range)
            x, y = x[mask], y[mask]

        # Recorte de muestras
        if num_samples:
            x, y = x[:num_samples], y[:num_samples]

        # Normalizar
        x = x.astype('float32') / 255.0

        # Mezclar
        idx = np.random.permutation(len(x))
        x, y = x[idx], y[idx]

        # Inicializar modelo con la forma de entrada
        if self.model is None:
            # input_shape incluye canales si fuera necesario: (28,28)
            self.model = self.build_model(x.shape[1:])

        return x, y

    async def train(self, x_train, y_train, round_num, epochs=5):
        """
        Entrena una época de MNIST. Compatible con asyncio (aunque fit es síncrono).
        """
        start = time.time()
        self.model.fit(x_train, y_train, epochs=epochs, batch_size=32, verbose=0)
        print(f"[Client {self.client_id}] Round {round_num}: {time.time() - start:.2f}s")

    def get_weights(self):
        return self.model.get_weights()

    def set_weights(self, weights):
        self.model.set_weights(weights)

    def load_test_data(self, class_range=None):
        """
        Carga y filtra el dataset de test MNIST.
        """
        _, (x, y) = tf.keras.datasets.mnist.load_data()
        if class_range is not None:
            mask = np.isin(y, class_range)
            x, y = x[mask], y[mask]
        x = x.astype('float32') / 255.0
        return x, y

    def evaluate(self, x_test, y_test):
        loss, acc = self.model.evaluate(x_test, y_test, verbose=0)
        print(f"[Client {self.client_id}] Evaluation → loss: {loss:.4f}, accuracy: {acc:.4f}")
        return loss, acc

