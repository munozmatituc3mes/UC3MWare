import numpy as np
import tensorflow as tf
import time
from FederatedModelClientUnique import FederatedModel


def select_samples_per_digit(x, y, num_samples_per_digit, used_indices=None):
    """
    Seleccionar num_samples_per_digit por cada dígito (0–9),
    evitando índices ya usados.
    """
    xs, ys, selected_indices = [], [], []

    if used_indices is None:
        used_indices = set()

    for digit in range(10):
        idx = np.where(y == digit)[0]
        idx = np.array([i for i in idx if i not in used_indices])

        chosen = np.random.choice(idx, num_samples_per_digit, replace=False)

        xs.append(x[chosen])
        ys.append(y[chosen])
        selected_indices.extend(chosen)

    return (
        np.concatenate(xs),
        np.concatenate(ys),
        set(selected_indices)
    )


def main():
    # ================================
    # 1. PARÁMETROS EXPERIMENTALES
    # ================================
    NUM_SAMPLES_PER_DIGIT = 15      # datos locales
    D_COMMON_PER_DIGIT = 5          # d_common 

    EPOCHS = 30
    BATCH_SIZE = 128

    # ================================
    # 2. CARGA DE DATOS
    # ================================
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train / 255.0
    x_test = x_test / 255.0

    # ================================
    # 3. SELECCIÓN DE DATOS COMMON
    # ================================
    x_common, y_common, common_idx = select_samples_per_digit(
        x_train, y_train, D_COMMON_PER_DIGIT
    )

    # ================================
    # 4. SELECCIÓN DE DATOS LOCALES
    # ================================
    x_local, y_local, _ = select_samples_per_digit(
        x_train,
        y_train,
        NUM_SAMPLES_PER_DIGIT,
        used_indices=common_idx
    )

    print(
        f"Datos COMMON: {len(x_common)} "
        f"({D_COMMON_PER_DIGIT} por dígito)"
    )
    print(
        f"Datos LOCALES: {len(x_local)} "
        f"({NUM_SAMPLES_PER_DIGIT} por dígito)"
    )

    # ================================
    # 5. MODELO
    # ================================
    client_id = "cliente_001"
    federated_model = FederatedModel(client_id=client_id)


    federated_model.d_common = D_COMMON_PER_DIGIT

    # ================================
    # 6. ENTRENAMIENTO
    # ================================
    for epoch in range(EPOCHS):
        print(f"\nÉpoca {epoch + 1}/{EPOCHS}")

        start_train = time.time()
        federated_model.model.fit(
            x_local,
            y_local,
            epochs=1,
            batch_size=BATCH_SIZE,
            verbose=1
        )
        print(f"Tiempo entrenamiento: {time.time() - start_train:.2f}s")

        start_eval = time.time()
        federated_model.model.evaluate(x_test, y_test, verbose=0)
        print(f"Tiempo evaluación: {time.time() - start_eval:.2f}s")

    # ================================
    # 7. EVALUACIÓN FINAL
    # ================================
    loss, acc = federated_model.evaluate(x_test, y_test)
    print(f"\nFINAL → loss={loss:.4f} | acc={acc:.4f}")


if __name__ == "__main__":
    main()
