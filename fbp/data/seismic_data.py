import numpy as np
import pandas as pd


class SeismicData:
    """Класс-контейнер для хранения сейсмических данных."""

    def __init__(
        self,
        traces: np.ndarray,
        dt_ms: float,
        headers: pd.DataFrame,
        name: str | None = None,
    ) -> None:
        """
        Инициализирует объект сейсмических данных.

        Parameters
        ----------
        traces: np.ndarray
            2D массив сейсмических трасс размера (N, T), где N - количество трасс,
            T - количество временных отсчетов.
        dt_ms: float
            Шаг дискретизации по времени в миллисекундах.
        headers: pd.DataFrame
            Таблица заголовков трасс.
        name: str | None, default=None
            Название набора данных или путь к исходному файлу.
        """

        assert traces.ndim == 2, "traces: Ожидался 2D массив размера (N, T)"
        assert dt_ms > 0, "dt_ms должен быть положительным числом"
        assert len(headers) == traces.shape[0], (
            "Количество строк headers должно совпадать с количеством трасс"
        )

        self.traces = traces.astype(np.float32)
        self.dt_ms = float(dt_ms)
        self.headers = headers.reset_index(drop=True)
        self.name = name

    @property
    def n_traces(self) -> int:
        """
        Возвращает количество трасс.

        Returns
        -------
        int
            Количество трасс.
        """

        return self.traces.shape[0]

    @property
    def trace_len(self) -> int:
        """
        Возвращает длину одной трассы в отсчетах.

        Returns
        -------
        int
            Количество временных отсчетов в трассе.
        """

        return self.traces.shape[1]

    @property
    def duration_ms(self) -> float:
        """
        Возвращает длительность трассы в миллисекундах.

        Returns
        -------
        float
            Временная длина трассы в миллисекундах.
        """

        return self.trace_len * self.dt_ms

    def get_time_axis(self) -> np.ndarray:
        """
        Возвращает временную ось для трасс.

        Returns
        -------
        np.ndarray
            1D массив времени в миллисекундах размера T.
        """

        return np.arange(self.trace_len, dtype=np.float32) * self.dt_ms

    def get_trace(self, index: int) -> np.ndarray:
        """
        Возвращает одну трассу по индексу.

        Parameters
        ----------
        index: int
            Индекс трассы.

        Returns
        -------
        np.ndarray
            1D массив амплитуд выбранной трассы.
        """

        assert 0 <= index < self.n_traces, "index выходит за пределы количества трасс"
        return self.traces[index]

    def copy(self) -> "SeismicData":
        """
        Создает копию объекта сейсмических данных.

        Returns
        -------
        SeismicData
            Копия объекта SeismicData.
        """

        return SeismicData(
            traces=self.traces.copy(),
            dt_ms=self.dt_ms,
            headers=self.headers.copy(),
            name=self.name,
        )

    def info(self) -> str:
        """
        Возвращает краткое текстовое описание набора данных.

        Returns
        -------
        str
            Информация о количестве трасс, длине трассы и шаге дискретизации.
        """

        return (
            f"SeismicData(name={self.name}, "
            f"traces={self.traces.shape}, "
            f"dt_ms={self.dt_ms}, "
            f"duration_ms={self.duration_ms})"
        )