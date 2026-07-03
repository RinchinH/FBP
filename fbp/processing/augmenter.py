import numpy as np
import pandas as pd

from fbp.processing import DataPreprocessor, MaskBuilder


class TraceAugmenter:
    """Класс для аугментации сейсмических трасс и масок первых вступлений."""

    @staticmethod
    def shift_1d_zero(arr: np.ndarray, shift: int) -> np.ndarray:
        """
        Сдвигает 1D массив с заполнением нулями.

        Parameters
        ----------
        arr: np.ndarray
            1D массив.
        shift: int
            Сдвиг в отсчетах. Положительный shift сдвигает вправо.

        Returns
        -------
        np.ndarray
            Сдвинутый массив той же длины.
        """

        arr = np.asarray(arr, dtype=np.float32)
        assert arr.ndim == 1, "arr должен быть 1D массивом"

        trace_len = len(arr)

        if shift == 0:
            return arr.copy()

        if shift > 0:
            return np.concatenate(
                [np.zeros(shift, dtype=np.float32), arr]
            )[:trace_len]

        shift_abs = -shift
        return np.concatenate(
            [arr[shift_abs:], np.zeros(shift_abs, dtype=np.float32)]
        )[:trace_len]

    @staticmethod
    def resample_1d(arr: np.ndarray, new_len: int) -> np.ndarray:
        """
        Ресемплирует 1D массив до новой длины.

        Parameters
        ----------
        arr: np.ndarray
            1D массив.
        new_len: int
            Новая длина массива.

        Returns
        -------
        np.ndarray
            Ресемплированный массив.
        """

        arr = np.asarray(arr, dtype=np.float32)
        assert arr.ndim == 1, "arr должен быть 1D массивом"
        assert new_len > 0, "new_len должен быть положительным"

        old_len = len(arr)

        if old_len == new_len:
            return arr.copy()

        xp = np.arange(old_len, dtype=np.float32)
        xq = np.linspace(0, old_len - 1, int(new_len)).astype(np.float32)

        return np.interp(xq, xp, arr).astype(np.float32)

    @staticmethod
    def apply_one(
        X_trace: np.ndarray,
        y_trace: np.ndarray,
        dt_ms: float,
        aug_type: str,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Применяет одну аугментацию к трассе и соответствующей маске.

        Parameters
        ----------
        X_trace: np.ndarray
            Одна трасса размера (T, 1).
        y_trace: np.ndarray
            Одна маска размера (T, 1).
        dt_ms: float
            Шаг дискретизации в миллисекундах.
        aug_type: str
            Тип аугментации: shift, stretch, noise, amp, flip, time_gain, dropout, smooth.
        rng: np.random.Generator
            Генератор случайных чисел.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Аугментированная трасса (T, 1) и маска (T, 1).
        """

        assert X_trace.ndim == 2 and X_trace.shape[1] == 1, (
            "X_trace должен иметь форму (T, 1)"
        )
        assert y_trace.ndim == 2 and y_trace.shape[1] == 1, (
            "y_trace должен иметь форму (T, 1)"
        )
        assert X_trace.shape[0] == y_trace.shape[0], (
            "X_trace и y_trace должны иметь одинаковую длину"
        )
        assert dt_ms > 0, "dt_ms должен быть положительным"

        trace_len = X_trace.shape[0]

        x = X_trace[:, 0].astype(np.float32)
        y = y_trace[:, 0].astype(np.float32)

        if aug_type == "shift":
            max_shift_ms = 1.0
            max_shift_samples = int(round(max_shift_ms / float(dt_ms)))
            shift = int(rng.integers(-max_shift_samples, max_shift_samples + 1))

            x = TraceAugmenter.shift_1d_zero(x, shift)
            y = TraceAugmenter.shift_1d_zero(y, shift)

        elif aug_type == "stretch":
            scale = float(rng.uniform(0.80, 1.20))
            new_len = max(8, int(round(trace_len * scale)))

            x_rs = TraceAugmenter.resample_1d(x, new_len)
            y_rs = TraceAugmenter.resample_1d(y, new_len)

            x = DataPreprocessor.pad_or_crop_1d(x_rs, trace_len)
            y = DataPreprocessor.pad_or_crop_1d(y_rs, trace_len)

        elif aug_type == "noise":
            x = x + rng.normal(0.0, 0.09, size=trace_len).astype(np.float32)

        elif aug_type == "amp":
            x = x * float(rng.uniform(0.3, 1.7))

        elif aug_type == "flip":
            x = -x

        elif aug_type == "time_gain":
            g0 = float(rng.uniform(0.6, 1.4))
            g1 = float(rng.uniform(0.6, 1.4))
            gain = np.linspace(g0, g1, trace_len).astype(np.float32)
            x = x * gain

        elif aug_type == "dropout":
            drop_len_ms = float(rng.uniform(8.0, 25.0))
            drop_len = max(1, int(round(drop_len_ms / float(dt_ms))))
            start = int(rng.integers(0, max(1, trace_len - drop_len)))
            x[start:start + drop_len] = 0.0

        elif aug_type == "smooth":
            kernel = np.array([1, 2, 3, 2, 1], dtype=np.float32)
            kernel /= kernel.sum()
            x = np.convolve(x, kernel, mode="same").astype(np.float32)

        else:
            raise ValueError(f"Неизвестный тип аугментации: {aug_type}")

        x = DataPreprocessor.normalize_trace(x)
        y = MaskBuilder.l1_normalize(y[:, None][None, :, :])[0]

        return x.astype(np.float32), y.astype(np.float32)

    @staticmethod
    def make_augmented_pack(
        X: np.ndarray,
        y: np.ndarray,
        dt_ms: float,
        n_per_type: int = 200,
        aug_types: tuple[str, ...] = (
            "shift",
            "stretch",
            "noise",
            "amp",
            "flip",
            "time_gain",
            "dropout",
            "smooth",
        ),
        seed: int = 48,
    ) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Создает набор аугментированных трасс по каждому типу аугментации.

        Parameters
        ----------
        X: np.ndarray
            Входные трассы размера (N, T, 1).
        y: np.ndarray
            Маски размера (N, T, 1).
        dt_ms: float
            Шаг дискретизации в миллисекундах.
        n_per_type: int, default=200
            Количество аугментаций на каждый тип.
        aug_types: tuple[str, ...]
            Список типов аугментаций.
        seed: int, default=48
            Seed генератора случайных чисел.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, pd.DataFrame]
            Аугментированные трассы.
            Аугментированные маски.
            Таблица метаданных аугментаций.
        """

        assert X.ndim == 3 and X.shape[-1] == 1, "X должен иметь форму (N, T, 1)"
        assert y.ndim == 3 and y.shape[-1] == 1, "y должен иметь форму (N, T, 1)"
        assert X.shape == y.shape, "X и y должны совпадать по форме"
        assert n_per_type > 0, "n_per_type должен быть положительным"

        rng = np.random.default_rng(seed)
        n_traces = X.shape[0]

        X_list = []
        y_list = []
        rows = []

        for aug_type in aug_types:
            for _ in range(n_per_type):
                src_index = int(rng.integers(0, n_traces))

                x_aug, y_aug = TraceAugmenter.apply_one(
                    X_trace=X[src_index],
                    y_trace=y[src_index],
                    dt_ms=dt_ms,
                    aug_type=aug_type,
                    rng=rng,
                )

                pick_index = int(np.argmax(y_aug[:, 0]))

                rows.append(
                    {
                        "aug_type": aug_type,
                        "src_index": src_index,
                        "pick_ms": pick_index * float(dt_ms),
                    }
                )

                X_list.append(x_aug)
                y_list.append(y_aug)

        return (
            np.stack(X_list, axis=0).astype(np.float32),
            np.stack(y_list, axis=0).astype(np.float32),
            pd.DataFrame(rows),
        )

    @staticmethod
    def make_random_mix(
        X: np.ndarray,
        y: np.ndarray,
        dt_ms: float,
        n_random: int = 21000,
        aug_pool: tuple[str, ...] = (
            "shift",
            "stretch",
            "noise",
            "amp",
            "flip",
            "time_gain",
            "dropout",
            "smooth",
        ),
        min_ops: int = 3,
        max_ops: int = 7,
        seed: int = 877,
        allow_repeat: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Создает набор аугментаций со случайной комбинацией нескольких операций.

        Parameters
        ----------
        X: np.ndarray
            Входные трассы размера (N, T, 1).
        y: np.ndarray
            Маски размера (N, T, 1).
        dt_ms: float
            Шаг дискретизации в миллисекундах.
        n_random: int, default=21000
            Количество случайных аугментированных трасс.
        aug_pool: tuple[str, ...]
            Список доступных аугментаций.
        min_ops: int, default=3
            Минимальное количество операций на одну трассу.
        max_ops: int, default=7
            Максимальное количество операций на одну трассу.
        seed: int, default=877
            Seed генератора случайных чисел.
        allow_repeat: bool, default=False
            Если True, операции могут повторяться.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, pd.DataFrame]
            Аугментированные трассы.
            Аугментированные маски.
            Таблица метаданных аугментаций.
        """

        assert X.ndim == 3 and X.shape[-1] == 1, "X должен иметь форму (N, T, 1)"
        assert y.ndim == 3 and y.shape[-1] == 1, "y должен иметь форму (N, T, 1)"
        assert X.shape == y.shape, "X и y должны совпадать по форме"
        assert n_random > 0, "n_random должен быть положительным"
        assert 1 <= min_ops <= max_ops, "Должно быть 1 <= min_ops <= max_ops"

        rng = np.random.default_rng(seed)
        n_traces = X.shape[0]

        X_list = []
        y_list = []
        rows = []

        for _ in range(n_random):
            src_index = int(rng.integers(0, n_traces))

            if allow_repeat:
                ops = [
                    aug_pool[int(rng.integers(0, len(aug_pool)))]
                    for _ in range(int(rng.integers(min_ops, max_ops + 1)))
                ]
            else:
                n_ops = int(rng.integers(min_ops, max_ops + 1))
                n_ops = min(n_ops, len(aug_pool))
                ops = rng.choice(list(aug_pool), size=n_ops, replace=False).tolist()

            rng.shuffle(ops)

            x_current = X[src_index].copy()
            y_current = y[src_index].copy()

            for aug_type in ops:
                x_current, y_current = TraceAugmenter.apply_one(
                    X_trace=x_current,
                    y_trace=y_current,
                    dt_ms=dt_ms,
                    aug_type=aug_type,
                    rng=rng,
                )

            y_current = MaskBuilder.l1_normalize(y_current[None, :, :])[0]

            pick_index = int(np.argmax(y_current[:, 0]))

            rows.append(
                {
                    "aug_type": "random_mix",
                    "ops": "+".join(ops),
                    "src_index": src_index,
                    "pick_ms": pick_index * float(dt_ms),
                }
            )

            X_list.append(x_current)
            y_list.append(y_current)

        return (
            np.stack(X_list, axis=0).astype(np.float32),
            np.stack(y_list, axis=0).astype(np.float32),
            pd.DataFrame(rows),
        )