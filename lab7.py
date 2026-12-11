'''Лабораторна робота 7
варіант - 11
учень - Возний Микита
група - 2 '''

import time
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


def dft_matrix(x: np.ndarray) -> np.ndarray:
    """Еталон векторизованого прямого ДПФ без циклів (через Broadcasting)."""
    n_size = x.size
    n = np.arange(n_size)
    k = n.reshape((n_size, 1))
    W = np.exp(-2j * np.pi * k * n / n_size)
    return W @ x


def idft_approx(X: np.ndarray, M: int) -> np.ndarray:
    """Відновлення дійсного сигналу за першими M гармоніками."""
    n_size = X.size
    if not (1 <= M <= n_size // 2):
        raise ValueError(f"M має бути в діапазоні [1, {n_size // 2}], отримано {M}")

    X_trunc = np.zeros_like(X, dtype=np.complex128)
    X_trunc[0] = X[0]
    X_trunc[1 : M + 1] = X[1 : M + 1]
    X_trunc[-M:] = X[-M:]

    k = np.arange(n_size)
    n = k.reshape((n_size, 1))
    W_inv = np.exp(2j * np.pi * n * k / n_size)
    x_rec = (W_inv @ X_trunc) / n_size
    return np.real(x_rec)


def fft_recursive(x: np.ndarray) -> np.ndarray:
    """Рекурсивний алгоритм ШПФ (Кулі — Тьюкі) для N = 2^p."""
    n_size = x.size
    if n_size <= 1:
        return x.astype(np.complex128)

    even = fft_recursive(x[::2])
    odd = fft_recursive(x[1::2])
    factor = np.exp(-2j * np.pi * np.arange(n_size // 2) / n_size) * odd
    return np.concatenate([even + factor, even - factor])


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

    # 2. Пряме та обернене ДПФ у NumPy
    X = dft_matrix(x_loaded)
    x_rec_full = idft_approx(X, N // 2)
    assert np.allclose(x_loaded, x_rec_full), "Помилка повного відновлення сигналу через ОДПФ"

    x_rec_m1 = idft_approx(X, M1)
    x_rec_m2 = idft_approx(X, M2)
    print(f"Пряме та обернене ДПФ перевірено (збіг повного відновлення: {np.allclose(x_loaded, x_rec_full)}).")
    print(f"Відновлено сигнал для M1 = {M1} (std = {x_rec_m1.std():.4f}) та M2 = {M2} (std = {x_rec_m2.std():.4f}).")

    # 3. Алгоритм ШПФ (FFT), верифікація та порівняння швидкодії
    X_fft = fft_recursive(x_loaded)
    X_ref = np.fft.fft(x_loaded)
    dft_ok = np.allclose(X, X_ref)
    fft_ok = np.allclose(X_fft, X_ref)

    n_bench = 1024
    _, _, x_bench = generate_signal(n=n_bench)

    t0 = time.perf_counter()
    dft_matrix(x_bench)
    t_dft = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    fft_recursive(x_bench)
    t_fft = (time.perf_counter() - t0) * 1000

    speedup = t_dft / t_fft
    print(f"Верифікація з np.fft.fft: ДПФ = {dft_ok}, ШПФ = {fft_ok}.")
    print(f"Бенчмарк (N = {n_bench}): ДПФ = {t_dft:.2f} мс, ШПФ = {t_fft:.2f} мс, прискорення = {speedup:.1f}x.")

    # 4. Дослідження похибки апроксимації від кількості гармонік
    m_values = np.arange(1, N // 2 + 1)
    rmse_values = np.array([
        np.sqrt(np.mean((x_loaded - idft_approx(X, int(m))) ** 2))
        for m in m_values
    ])

    valid_idx = np.where(rmse_values <= RMSE_MAX)[0]
    m_opt = int(m_values[valid_idx[0]])
    rmse_opt = float(rmse_values[valid_idx[0]])
    x_rec_opt = idft_approx(X, m_opt)

    print(
        f"Оптимальна кількість гармонік: M_opt = {m_opt} "
        f"(RMSE = {rmse_opt:.4f} <= {RMSE_MAX}, std(x_rec_opt) = {x_rec_opt.std():.4f})."
    )


if __name__ == "__main__":
    main()
