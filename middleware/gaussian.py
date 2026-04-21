import math

def gaussian_sigma(dp_clip_norm, n_clients, dp_delta, dp_epsilon):
    sens = dp_clip_norm/float(n_clients)
    factor = math.sqrt(2 * math.log(1.25/dp_delta))
    sigma = sens * factor / dp_epsilon
    return sens, factor, sigma

# Parámetros actuales (ejemplo)
dp_clip_norm = 2.0
n_clients = 2
dp_delta = 1e-5
for eps in [50, 100, 200, 400, 800]:
    sens, factor, sigma = gaussian_sigma(dp_clip_norm, n_clients, dp_delta, eps)
    print(f"eps={eps:4} sens={sens:.6f} sigma={sigma:.6f}")

# Si se conoce std_mean_vec (p.e. server imprimió ~0.025), calcular epsilon para SNR objetivo:
std_mean_vec = 0.025  # reemplaza por el valor real que imprime el server
desired_snr = 2.0  # quiere ruido la mitad de la señal
epsilon_needed = factor * (dp_clip_norm/n_clients) * desired_snr / std_mean_vec
print("epsilon_needed (for SNR=2):", epsilon_needed)
