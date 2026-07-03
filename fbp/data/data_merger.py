import numpy as np
import pandas as pd

from fbp.data import SeismicData
from fbp.reader import SEGYReader, PicksReader
from fbp.processing import DataPreprocessor


class DataMerger:
    """Класс для объединения нескольких SEG-Y файлов с файлами пиков."""

    @staticmethod
    def merge_sgy_with_soux_recx_picks(
        sgy_paths: list[str],
        picks_paths: list[str],
        endian: str | None = "little",
        global_traceno: bool = False,
        dt_tol: float = 1e-6,
        sou_col: str = "SOU_X",
        rec_col: str = "REC_X",
        tol: float = 1e-6,
        normalize: bool = True,
    ) -> tuple[SeismicData, dict[int, float], np.ndarray | None]:
        """
        Объединяет несколько SEG-Y файлов и файлов пиков в один набор данных.

        Для каждого SEG-Y файла выполняется:
            1. чтение трасс и заголовков;
            2. чтение пиков в формате SOU_X:REC_X;
            3. сопоставление пиков с трассами по координатам SOU_X и REC_X;
            4. обрезка трасс до общей минимальной длины;
            5. удаление трасс без пиков;
            6. объединение всех файлов в один SeismicData.

        Parameters
        ----------
        sgy_paths: list[str]
            Список путей к SEG-Y файлам.
        picks_paths: list[str]
            Список путей к файлам пиков.
        endian: str | None, default="little"
            Порядок байтов для чтения SEG-Y файлов.
        global_traceno: bool, default=False
            Если True, номер трассы берется из заголовка TRACE_SEQUENCE_LINE.
        dt_tol: float, default=1e-6
            Допустимое различие dt между разными SEG-Y файлами.
        sou_col: str, default="SOU_X"
            Колонка координаты источника в headers.
        rec_col: str, default="REC_X"
            Колонка координаты приемника в headers.
        tol: float, default=1e-6
            Допуск при сопоставлении координат.
        normalize: bool, default=True
            Если True, дополнительно возвращает нормализованные трассы X размера (N, T, 1).

        Returns
        -------
        tuple[SeismicData, dict[int, float], np.ndarray | None]
            Объединенный объект SeismicData.
            Словарь пиков вида TRACENO -> PICK_MS.
            Нормализованный массив X размера (N, T, 1), если normalize=True, иначе None.
        """

        assert len(sgy_paths) == len(picks_paths), (
            "Количество SEG-Y файлов должно совпадать с количеством файлов пиков"
        )
        assert len(sgy_paths) > 0, "Список SEG-Y файлов не должен быть пустым"

        seismic_list = []
        picks_ms_list = []

        for file_index, (sgy_path, picks_path) in enumerate(
            zip(sgy_paths, picks_paths),
            start=1,
        ):
            seismic = SEGYReader(
                path=sgy_path,
                endian=endian,
                global_traceno=global_traceno,
            ).read()

            picks_df = PicksReader.read_soux_recx(picks_path)

            picks_ms = PicksReader.map_soux_recx_to_traces(
                picks_df=picks_df,
                headers_df=seismic.headers,
                sou_col=sou_col,
                rec_col=rec_col,
                tol=tol,
            )

            print(
                f"[file {file_index}] raw shape: {seismic.traces.shape}, "
                f"dt: {seismic.dt_ms}"
            )
            print(
                f"[file {file_index}] matched picks: "
                f"{np.isfinite(picks_ms).sum()} / {len(picks_ms)}"
            )

            seismic_list.append(seismic)
            picks_ms_list.append(picks_ms)

        dt0 = seismic_list[0].dt_ms

        for i, seismic in enumerate(seismic_list[1:], start=2):
            if abs(seismic.dt_ms - dt0) > dt_tol:
                raise ValueError(
                    f"dt mismatch at file {i}: {seismic.dt_ms} ms vs {dt0} ms"
                )

        common_trace_len = min(seismic.trace_len for seismic in seismic_list)
        print("Common cropped length:", common_trace_len)

        kept_traces = []
        kept_headers = []
        kept_picks = []

        for file_index, (seismic, picks_ms) in enumerate(
            zip(seismic_list, picks_ms_list),
            start=1,
        ):
            traces_cropped = seismic.traces[:, :common_trace_len]
            picks_ms_checked = picks_ms.copy()

            bad_pick_mask = (
                np.isfinite(picks_ms_checked)
                & ((picks_ms_checked / seismic.dt_ms) >= common_trace_len)
            )
            picks_ms_checked[bad_pick_mask] = np.nan

            keep_mask = np.isfinite(picks_ms_checked)

            print(
                f"[file {file_index}] kept after drop: "
                f"{keep_mask.sum()} / {len(keep_mask)}"
            )

            current_traces = traces_cropped[keep_mask]
            current_headers = seismic.headers.loc[keep_mask].copy().reset_index(drop=True)
            current_picks = picks_ms_checked[keep_mask]

            current_headers["SRC"] = f"F{file_index}"

            kept_traces.append(current_traces)
            kept_headers.append(current_headers)
            kept_picks.append(current_picks)

        merged_traces = np.concatenate(kept_traces, axis=0).astype(np.float32)
        merged_headers = pd.concat(kept_headers, ignore_index=True)

        n_total = merged_traces.shape[0]
        merged_headers["TRACENO"] = np.arange(1, n_total + 1, dtype=int)

        merged_picks = {}
        offset = 0

        for current_picks in kept_picks:
            for j in range(len(current_picks)):
                merged_picks[offset + j + 1] = float(current_picks[j])
            offset += len(current_picks)

        merged_seismic = SeismicData(
            traces=merged_traces,
            dt_ms=dt0,
            headers=merged_headers,
            name="merged_seismic",
        )

        X = None
        if normalize:
            X = DataPreprocessor.normalize_traces(merged_seismic)

        print("Merged shape:", merged_seismic.traces.shape)
        print("Merged traces:", merged_seismic.n_traces)

        return merged_seismic, merged_picks, X