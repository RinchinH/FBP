import numpy as np
from scipy.signal import decimate

from fbp.data import SeismicData


class DataPreprocessor:
    """Класс для предварительной обработки сейсмических трасс."""

    @staticmethod
    def decimate_to_dt(
        seismic: SeismicData,
        target_dt_ms: float = 2.0,
        axis: int = 1,
        ftype: str = "fir",
        zero_phase: bool = True,
    ) -> SeismicData:
        """
        Прореживает сейсмические трассы до заданного шага дискретизации.

        Parameters
        ----------
        seismic: SeismicData
            Объект сейсмических данных.
        target_dt_ms: float, default=2.0
            Целевой шаг дискретизации в миллисекундах.
        axis: int, default=1
            Ось, вдоль которой выполняется прореживание.
        ftype: str, default="fir"
            Тип фильтра для scipy.signal.decimate.
        zero_phase: bool, default=True
            Если True, используется фильтрация без фазового сдвига.

        Returns
        -------
        SeismicData
            Новый объект SeismicData с прореженными трассами.
        """

        assert target_dt_ms > seismic.dt_ms, (
            f"target_dt_ms={target_dt_ms} должен быть больше исходного "
            f"dt_ms={seismic.dt_ms}"
        )

        q_float = target_dt_ms / seismic.dt_ms
        q = int(round(q_float))

        if not np.isclose(q_float, q, rtol=1e-3, atol=1e-3):
            raise ValueError(
                f"Нельзя точно получить {target_dt_ms} мс через decimate: "
                f"target/dt={q_float:.6f} не целое. "
                f"Ближайший q={q} даст dt_new={q * seismic.dt_ms:.6f} мс."
            )

        traces_ds = decimate(
            seismic.traces,
            q=q,
            axis=axis,
            ftype=ftype,
            zero_phase=zero_phase,
        ).astype(np.float32)

        return SeismicData(
            traces=traces_ds,
            dt_ms=seismic.dt_ms * q,
            headers=seismic.headers.copy(),
            name=seismic.name,
        )

    @staticmethod
    def normalize_traces(seismic: SeismicData) -> np.ndarray:
        """
        Нормализует каждую трассу с помощью z-score нормализации.

        Для каждой трассы выполняется:
            x = (x - mean) / std

        После нормализации добавляется размерность канала:
            (N, T) -> (N, T, 1)

        Parameters
        ----------
        seismic: SeismicData
            Объект сейсмических данных.

        Returns
        -------
        np.ndarray
            Нормализованный массив трасс размера (N, T, 1).
        """

        traces = np.asarray(seismic.traces, dtype=np.float32)

        mean = traces.mean(axis=1, keepdims=True)
        std = traces.std(axis=1, keepdims=True) + 1e-12

        normalized = (traces - mean) / std

        return normalized[..., None].astype(np.float32)

    @staticmethod
    def normalize_trace(trace: np.ndarray) -> np.ndarray:
        """
        Нормализует одну сейсмическую трассу.

        Parameters
        ----------
        trace: np.ndarray
            1D массив амплитуд одной трассы.

        Returns
        -------
        np.ndarray
            Нормализованная трасса размера (T, 1).
        """

        trace = np.asarray(trace, dtype=np.float32)

        assert trace.ndim == 1, "trace: Ожидался 1D массив"

        trace = (trace - trace.mean()) / (trace.std() + 1e-12)
        trace = trace / (np.max(np.abs(trace)) + 1e-12)

        return trace[:, None].astype(np.float32)

    @staticmethod
    def pad_or_crop_1d(trace: np.ndarray, target_len: int) -> np.ndarray:
        """
        Обрезает или дополняет одну трассу до заданной длины.

        Если трасса длиннее target_len, берется центральная часть.
        Если трасса короче target_len, она дополняется нулями по краям.

        Parameters
        ----------
        trace: np.ndarray
            1D массив амплитуд.
        target_len: int
            Требуемая длина трассы.

        Returns
        -------
        np.ndarray
            1D массив длины target_len.
        """

        trace = np.asarray(trace, dtype=np.float32)

        assert trace.ndim == 1, "trace: Ожидался 1D массив"
        assert target_len > 0, "target_len должен быть положительным"

        current_len = len(trace)

        if current_len == target_len:
            return trace.copy()

        if current_len > target_len:
            start = (current_len - target_len) // 2
            return trace[start:start + target_len].astype(np.float32)

        pad_before = (target_len - current_len) // 2
        pad_after = target_len - current_len - pad_before

        return np.pad(
            trace,
            (pad_before, pad_after),
            mode="constant",
            constant_values=0.0,
        ).astype(np.float32)

    @staticmethod
    def pad_or_crop_traces(
        traces: np.ndarray,
        target_len: int,
    ) -> np.ndarray:
        """
        Обрезает или дополняет набор трасс до заданной длины.

        Parameters
        ----------
        traces: np.ndarray
            Массив трасс размера (N, T) или (N, T, 1).
        target_len: int
            Требуемая длина трасс.

        Returns
        -------
        np.ndarray
            Массив трасс размера (N, target_len) или (N, target_len, 1).
        """

        traces = np.asarray(traces, dtype=np.float32)

        assert traces.ndim in (2, 3), "traces: Ожидался массив (N, T) или (N, T, 1)"
        assert target_len > 0, "target_len должен быть положительным"

        has_channel = traces.ndim == 3

        if has_channel:
            traces_2d = traces[:, :, 0]
        else:
            traces_2d = traces

        output = np.zeros((traces_2d.shape[0], target_len), dtype=np.float32)

        for i in range(traces_2d.shape[0]):
            output[i] = DataPreprocessor.pad_or_crop_1d(
                traces_2d[i],
                target_len,
            )

        if has_channel:
            return output[..., None].astype(np.float32)

        return output.astype(np.float32)