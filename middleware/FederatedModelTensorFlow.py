# federated_model_split_tfcore.py
import tensorflow as tf
import numpy as np
from typing import List, Optional, Tuple

class FederatedModel:
    """
    Modelo federado dividido en:
      - Parte privada: procesa los datos locales -> vector común (d_common)
      - Parte común: toma el vector común y produce logits (para clasificación)
    Implementado sin tensorflow.keras.
    """
    def __init__(self, client_id: str, input_shape=(28, 28, 1), d_common=128, num_classes=10, lr=1e-3):
        self.client_id = client_id
        self.input_shape = input_shape # datos de entrada
        self.d_common = d_common # dimension del vector compartido
        self.num_classes = num_classes

        # ---------- PRIVATE LAYERS ----------
        # Pesos de una CNN simple
        self.w_conv1 = tf.Variable(tf.random.normal([3, 3, 1, 16], stddev=0.1)) # es 28x28 y 16 canales
        self.b_conv1 = tf.Variable(tf.zeros([16])) 
        self.w_conv2 = tf.Variable(tf.random.normal([3, 3, 16, 32], stddev=0.1)) # es 32 canales
        self.b_conv2 = tf.Variable(tf.zeros([32]))

        # Dense (flatten -> 256)
        # Salida de las convs: 28x28 -> 12x12 aprox tras dos maxpool
        flat_dim = 7*7*32
        self.w_fc1 = tf.Variable(tf.random.normal([flat_dim], stddev=0.1)) # aplanar la salida a 256 neuronas
        self.b_fc1 = tf.Variable(tf.zeros([flat_dim]))
        self.w_private_to_common = tf.Variable(tf.random.normal([256, d_common], stddev=0.1)) # transforma las 256 neuronas al vector compartido
        self.b_private_to_common = tf.Variable(tf.zeros([d_common]))

        # ---------- COMMON LAYERS ----------
        self.w_common1 = tf.Variable(tf.random.normal([d_common, 256], stddev=0.1)) # primera capa que se comparte con el servidor
        # detecta patrones
        self.b_common1 = tf.Variable(tf.zeros([256])) #flexibilidad al aprendizaje
        self.w_logits = tf.Variable(tf.random.normal([256, num_classes], stddev=0.1)) # capa final
        self.b_logits = tf.Variable(tf.zeros([num_classes]))

        # Optimizador
        self.optimizer = tf.optimizers.Adam(lr)

    # -----------------------
    # Forward passes
    # -----------------------
    def private_forward(self, x): 
        """Parte privada: CNN -> Dense -> vector común."""
        # se ejecuta solo en el cliente
        # procesa los datos locales y genera un vector compartido
        # Conv + ReLU + MaxPool → extrae características de la imagen
        # Conv: extrae patrones locales
        # ReLU: convertir los valores negativos a 0
        # MaxPool: mantener caracteristicas mas importantes
        # flatten convertir de 2D a 1D el vector
        x = tf.nn.conv2d(x, self.w_conv1, strides=[1,1,1,1], padding="SAME") + self.b_conv1
        x = tf.nn.relu(x)
        x = tf.nn.max_pool2d(x, ksize=2, strides=2, padding="SAME")
        x = tf.nn.conv2d(x, self.w_conv2, strides=[1,1,1,1], padding="SAME") + self.b_conv2
        x = tf.nn.relu(x)
        x = tf.nn.max_pool2d(x, ksize=2, strides=2, padding="SAME")
        x = tf.reshape(x, [x.shape[0], -1])
        x = tf.nn.relu(tf.matmul(x, self.w_fc1) + self.b_fc1)
        shared = tf.nn.relu(tf.matmul(x, self.w_private_to_common) + self.b_private_to_common)
        return shared # lo que se comparte con la parte comun

    def common_forward(self, shared):
        """Parte común: d_common -> logits."""
        # cogemos shared y lo procesamos con las partes comunes
        # logits son las predicciones para la clasificación
        x = tf.nn.relu(tf.matmul(shared, self.w_common1) + self.b_common1)
        logits = tf.matmul(x, self.w_logits) + self.b_logits
        return logits

    # -----------------------
    # Entrenamiento local
    # -----------------------
    def train(self, x, y, epochs=1, batch_size=64, round_num=10):
        # calcular gradientes de todas las variables
        x = tf.convert_to_tensor(x, dtype=tf.float32)
        y = tf.convert_to_tensor(y, dtype=tf.int64)

        n = x.shape[0]
        for epoch in range(epochs):
            idx = tf.random.shuffle(tf.range(n))
            for i in range(0, n, batch_size):
                b = idx[i:i+batch_size]
                xb = tf.gather(x, b)
                yb = tf.gather(y, b)
                with tf.GradientTape() as tape:
                    shared = self.private_forward(xb)
                    logits = self.common_forward(shared)
                    loss = tf.reduce_mean(
                        tf.nn.sparse_softmax_cross_entropy_with_logits(labels=yb, logits=logits)
                    )
                grads = tape.gradient(loss, self.trainable_variables())
                self.optimizer.apply_gradients(zip(grads, self.trainable_variables()))
            print(f"[{self.client_id}] Epoch {epoch+1}: loss={loss.numpy():.4f}")

    # -----------------------
    # Evaluación
    # -----------------------
    def evaluate(self, x_test, y_test):
        x = tf.convert_to_tensor(x_test, dtype=tf.float32)
        y = tf.convert_to_tensor(y_test, dtype=tf.int64)
        shared = self.private_forward(x)
        logits = self.common_forward(shared)
        loss = tf.reduce_mean(
            tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y, logits=logits)
        )
        preds = tf.argmax(logits, axis=1)
        acc = tf.reduce_mean(tf.cast(preds == y, tf.float32))
        return float(loss.numpy()), float(acc.numpy())

    # -----------------------
    # Gestión de pesos comunes (para federated averaging)
    # -----------------------
    def get_common_weights(self) -> List[np.ndarray]:
        """Devuelve pesos del módulo común (para enviar al servidor)."""
        return [
            self.w_common1.numpy(), self.b_common1.numpy(),
            self.w_logits.numpy(), self.b_logits.numpy()
        ]

    def set_common_weights(self, weights: List[np.ndarray]):
        """Actualiza los pesos comunes con los agregados del servidor."""
        # pesos de la primera capa comun y pesos de la capa de salida
        (w1, b1, w2, b2) = weights
        self.w_common1.assign(w1)
        self.b_common1.assign(b1)
        self.w_logits.assign(w2)
        self.b_logits.assign(b2)

    def trainable_variables(self):
        """Devuelve todas las variables entrenables (privadas + comunes)."""
        return [
            self.w_conv1, self.b_conv1,
            self.w_conv2, self.b_conv2,
            self.w_fc1, self.b_fc1,
            self.w_private_to_common, self.b_private_to_common,
            self.w_common1, self.b_common1,
            self.w_logits, self.b_logits,
        ]

    # -----------------------
    # Carga de datos (ejemplo MNIST)
    # -----------------------
    def load_data(self, num_samples: int, class_range: Optional[range] = None):
        (x_train, y_train), _ = tf.keras.datasets.mnist.load_data()
        x = np.expand_dims(x_train.astype(np.float32) / 255.0, -1)
        y = y_train
        if class_range is not None:
            mask = np.isin(y, list(class_range))
            x, y = x[mask], y[mask]
        if len(x) > num_samples:
            idx = np.random.choice(len(x), num_samples, replace=False)
            x, y = x[idx], y[idx]
        return x, y

    def load_test_data(self, class_range: Optional[range] = None):
        _, (x_test, y_test) = tf.keras.datasets.mnist.load_data()
        x = np.expand_dims(x_test.astype(np.float32) / 255.0, -1)
        y = y_test
        if class_range is not None:
            mask = np.isin(y, list(class_range))
            x, y = x[mask], y[mask]
        return x, y
