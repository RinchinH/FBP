import numpy as np
import pandas as pd

from fbp.reader import SEGYReader
from fbp.processing import DataPreprocessor
from fbp.picker import NNPicker, TrendFilter
from fbp.export import PicksWriter
from fbp.data import SeismicData


class InferencePipeline:
    """Класс для полного inference-пайплайна автопикировки первых вступлений."""

    def __init__(
        self,
        weights_path: str,
        target_dt_ms: float = 2.0,
        endian: str | None = "little",
        global_traceno: bool = False,
        use_trend_filter: bool = True,
        n_segments: int = 7,
        radius_ms: float = 30.0,
    ) -> None:
        """
        Инициализирует inference-пайплайн.

        Parameters
        ----------
        weights_path: str
            Путь к сохраненным весам модели.
        target_dt_ms: float, default=2.0
            Целевой шаг дискретизации в миллисекундах.
        endian: str | None, default="little"
            Порядок байтов для чтения SEG-Y.
        global_traceno: bool, default=False
            Если True, номер трассы берется из заголовка TRACE_SEQUENCE_LINE.
        use_trend_filter: bool, default=True
            Если True, выполняется фильтрация выбросов по годографу.
        n_segments: int, default=7
            Количество сегментов кусочно-линейного тренда.
        radius_ms: float, default=30.0
            Радиус допустимого отклонения пика от тренда в миллисекундах.
        """

        self.weights_path = weights_path
        self.target_dt_ms = target_dt_ms
        self.endian = endian
        self.global_traceno = global_traceno
        self.use_trend_filter = use_trend_filter
        self.n_segments = n_segments
        self.radius_ms = radius_ms

        self.picker: NNPicker | None = None

    def _prepare_data(self, sgy_path: str) -> tuple[SeismicData, np.ndarray]:
        """
        Читает SEG-Y, прореживает трассы и нормализует их.

        Parameters
        ----------
        sgy_path: str
            Путь к SEG-Y файлу.

        Returns
        -------
        tuple[SeismicData, np.ndarray]
            Объект SeismicData после decimate.
            Нормализованные трассы размера (N, T, 1).
        """

        seismic = SEGYReader(
            path=sgy_path,
            endian=self.endian,
            global_traceno=self.global_traceno,
        ).read()

        if self.target_dt_ms is not None:
            seismic = DataPreprocessor.decimate_to_dt(
                seismic,
                target_dt_ms=self.target_dt_ms,
            )

        X = DataPreprocessor.normalize_traces(seismic)

        return seismic, X

    def _load_picker(self, input_shape: tuple[int, int]) -> NNPicker:
        """
        Создает NNPicker и загружает веса.

        Parameters
        ----------
        input_shape: tuple[int, int]
            Форма входной трассы, например (T, 1).

        Returns
        -------
        NNPicker
            Объект NNPicker с загруженными весами.
        """

        if self.picker is None:
            self.picker = NNPicker(
                input_shape=input_shape,
                weights_path=self.weights_path,
            )

        return self.picker

    def run(
        self,
        sgy_path: str,
        output_path: str | None = None,
    ) -> dict:
        """
        Запускает полный inference-пайплайн для одного SEG-Y файла.

        Parameters
        ----------
        sgy_path: str
            Путь к SEG-Y файлу.
        output_path: str | None, default=None
            Путь для сохранения результата в формате SOU_X:REC_X.
            Если None, файл не сохраняется.

        Returns
        -------
        dict
            Словарь с результатами:
                seismic - SeismicData после preprocessing;
                X - нормализованные трассы;
                probabilities - вероятностные маски;
                pred_idx - исходные индексы пиков;
                pred_ms - исходные пики в миллисекундах;
                filtered_idx - отфильтрованные индексы пиков;
                filtered_ms - отфильтрованные пики в миллисекундах;
                df_filtered - таблица пиков после фильтрации;
                segments - параметры тренда.
        """

        seismic, X = self._prepare_data(sgy_path)

        picker = self._load_picker(
            input_shape=(X.shape[1], X.shape[2]),
        )

        probabilities, pred_idx, pred_ms = picker.predict_all(
            X=X,
            dt_ms=seismic.dt_ms,
        )

        filtered_idx = pred_idx.astype(float)
        df_filtered = None
        segments = None

        if self.use_trend_filter:
            offsets = seismic.headers["OFFSET"].to_numpy(dtype=float)

            filtered_idx, df_filtered, segments = TrendFilter.filter_by_trend(
                offsets=offsets,
                pred_idx=pred_idx,
                dt_ms=seismic.dt_ms,
                n_segments=self.n_segments,
                radius_ms=self.radius_ms,
            )

        filtered_ms = filtered_idx.astype(float) * seismic.dt_ms

        if output_path is not None:
            PicksWriter.save_soux_recx(
                path_out=output_path,
                headers=seismic.headers,
                pred_idx=filtered_idx,
                dt_ms=seismic.dt_ms,
            )

        return {
            "seismic": seismic,
            "X": X,
            "probabilities": probabilities,
            "pred_idx": pred_idx,
            "pred_ms": pred_ms,
            "filtered_idx": filtered_idx,
            "filtered_ms": filtered_ms,
            "df_filtered": df_filtered,
            "segments": segments,
        }