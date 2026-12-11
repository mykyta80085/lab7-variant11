'''Лабораторна робота 7
варіант - 11
учень - Возний Микита
група - 2 '''

import numpy as np

# Параметри варіанту 11: Сигнал тахометра з високочастотною наводкою
VARIANT = 11
N = 256
T = 1.0  # тривалість спостереження, с
FS = N / T  # частота дискретизації, Гц
SIGMA = 0.15  # рівень шуму
M1, M2 = 4, 9
RMSE_MAX = 0.35


def generate_signal(
    n: int = N,
    t_total: float = T,
    sigma: float = SIGMA,
    seed: int = VARIANT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Генерація часової осі, корисного та зашумленого сигналу (варіант 11)."""
    t = np.linspace(0, t_total, n, endpoint=False)
    x0 = (
        1.5 * np.sin(2 * np.pi * 4 * t)
        + 0.9 * np.cos(2 * np.pi * 9 * t)
        + 0.4 * np.sin(2 * np.pi * 60 * t)
    )
    rng = np.random.default_rng(seed=seed)
    noise = rng.normal(loc=0.0, scale=sigma, size=n)
    x = x0 + noise
    return t, x0, x


def main() -> None:
    # 1. Генерація та збереження вимірів сигналу
    t, x0, x = generate_signal()

    data_file = "signal_data.npz"
    np.savez(data_file, t=t, x0=x0, x=x)

    # Перевірка коректності зчитування
    with np.load(data_file) as loaded:
        t_loaded = loaded["t"]
        x0_loaded = loaded["x0"]
        x_loaded = loaded["x"]

    assert np.allclose(t, t_loaded), "Помилка зчитування масиву t"
    assert np.allclose(x0, x0_loaded), "Помилка зчитування масиву x0"
    assert np.allclose(x, x_loaded), "Помилка зчитування масиву x"

    print(f"Дані успішно збережено у {data_file} та перевірено.")
    print(f"N = {t_loaded.size}, dt = {t_loaded[1] - t_loaded[0]:.6f} с, fs = {FS:.1f} Гц")
    print(f"x: min = {x_loaded.min():.4f}, max = {x_loaded.max():.4f}, std = {x_loaded.std():.4f}")


if __name__ == "__main__":
    main()
