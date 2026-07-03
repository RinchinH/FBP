import numpy as np
import pandas as pd
import segyio

from fbp.data import SeismicData


class SEGYReader:
    """Класс для чтения сейсмических данных из SEG-Y файла."""

    def __init__(
        self,
        path: str,
        endian: str | None = None,
        global_traceno: bool = False,
    ) -> None:
        """
        Инициализирует reader для SEG-Y файла.

        Parameters
        ----------
        path: str
            Путь к SEG-Y файлу.
        endian: str | None, default=None
            Порядок байтов. Например, "little" или "big".
        global_traceno: bool, default=False
            Если True, номер трассы берется из заголовка TRACE_SEQUENCE_LINE.
            Если False, номера трасс создаются как 1, 2, 3, ...
        """

        self.path = path
        self.endian = endian
        self.global_traceno = global_traceno

    def _get_open_kwargs(self) -> dict:
        """
        Возвращает параметры открытия SEG-Y файла.

        Returns
        -------
        dict
            Словарь параметров для segyio.open.
        """

        open_kwargs = {"strict": False}
        if self.endian is not None:
            open_kwargs["endian"] = self.endian
        return open_kwargs

    @staticmethod
    def _check_trace_lengths(src: segyio.SegyFile) -> None:
        """
        Проверяет, что все трассы в SEG-Y файле имеют одинаковую длину.

        Parameters
        ----------
        src: segyio.SegyFile
            Открытый SEG-Y файл.

        Raises
        ------
        ValueError
            Если длины трасс различаются.
        """

        trace_lengths = [len(src.trace[i]) for i in range(src.tracecount)]
        unique_lengths = set(trace_lengths)

        if len(unique_lengths) > 1:
            raise ValueError(f"Разная длина трасс в файле: {unique_lengths}")

    def _read_traces(self, src: segyio.SegyFile) -> np.ndarray:
        """
        Читает массив сейсмических трасс.

        Parameters
        ----------
        src: segyio.SegyFile
            Открытый SEG-Y файл.

        Returns
        -------
        np.ndarray
            2D массив трасс размера (N, T).
        """

        traces = segyio.tools.collect(src.trace[:])
        return traces.astype(np.float32)

    def _read_dt_ms(self, src: segyio.SegyFile) -> float:
        """
        Читает шаг дискретизации по времени.

        Parameters
        ----------
        src: segyio.SegyFile
            Открытый SEG-Y файл.

        Returns
        -------
        float
            Шаг дискретизации в миллисекундах.
        """

        dt_ms = segyio.dt(src) / 1000.0
        return float(dt_ms)

    def _read_headers(self, src: segyio.SegyFile) -> pd.DataFrame:
        """
        Читает основные заголовки трасс.

        Parameters
        ----------
        src: segyio.SegyFile
            Открытый SEG-Y файл.

        Returns
        -------
        pd.DataFrame
            Таблица заголовков трасс.
        """

        if self.global_traceno:
            traceno = [
                src.header[i][segyio.TraceField.TRACE_SEQUENCE_LINE]
                for i in range(src.tracecount)
            ]
        else:
            traceno = np.arange(1, src.tracecount + 1, dtype=int)

        headers = {
            "TRACENO": traceno,
            "FFID": [
                src.header[i][segyio.TraceField.FieldRecord]
                for i in range(src.tracecount)
            ],
            "OFFSET": [
                src.header[i][segyio.TraceField.offset]
                for i in range(src.tracecount)
            ],
            "SOU_X": [
                src.header[i][segyio.TraceField.SourceX]
                for i in range(src.tracecount)
            ],
            "REC_X": [
                src.header[i][segyio.TraceField.GroupX]
                for i in range(src.tracecount)
            ],
        }

        return pd.DataFrame(headers)

    def read(self) -> SeismicData:
        """
        Читает SEG-Y файл и возвращает объект SeismicData.

        Returns
        -------
        SeismicData
            Контейнер с трассами, шагом дискретизации и заголовками.
        """

        open_kwargs = self._get_open_kwargs()

        with segyio.open(self.path, "r", **open_kwargs) as src:
            self._check_trace_lengths(src)

            traces = self._read_traces(src)
            dt_ms = self._read_dt_ms(src)
            headers = self._read_headers(src)

        return SeismicData(
            traces=traces,
            dt_ms=dt_ms,
            headers=headers,
            name=self.path,
        )