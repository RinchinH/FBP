import numpy as np
import pandas as pd


class PicksReader:
    """Класс для чтения файлов с временами первых вступлений."""

    @staticmethod
    def read_soux_recx(path: str) -> pd.DataFrame:
        """
        Читает файл пиков формата SOU_X:REC_X.

        Ожидаемый формат файла:
            SOU_X:REC_X
              -10.00000:     0.00000 190.26496887207

        Parameters
        ----------
        path: str
            Путь к файлу пиков.

        Returns
        -------
        pd.DataFrame
            Таблица с колонками SOU_X, REC_X, PICK_MS.
        """

        rows = []

        with open(path, "r", encoding="utf-8") as file:
            header = next(file, "").strip()
            if header != "SOU_X:REC_X":
                raise ValueError(
                    f"Ожидался заголовок 'SOU_X:REC_X', получено: {header!r}"
                )

            for line in file:
                line = line.rstrip("\n")

                if not line.strip() or ":" not in line:
                    continue

                left, right = line.split(":", 1)
                sou_str = left.strip()
                rest = right.strip().split()

                if len(rest) < 2:
                    continue

                rec_str = rest[0]
                pick_str = rest[1]

                try:
                    sou_x = float(sou_str)
                    rec_x = float(rec_str)
                    pick_ms = float(pick_str)
                except ValueError:
                    continue

                rows.append((sou_x, rec_x, pick_ms))

        return pd.DataFrame(rows, columns=["SOU_X", "REC_X", "PICK_MS"])

    @staticmethod
    def read_tsv(path: str) -> dict[int, float]:
        """
        Читает файл пиков в TSV формате.

        Ожидаемый формат строк:
            TRACENO    INDEX    PICK_TIME

        Parameters
        ----------
        path: str
            Путь к TSV файлу с пиками.

        Returns
        -------
        dict[int, float]
            Словарь вида TRACENO -> PICK_TIME.
        """

        picks_data = pd.read_csv(
            path,
            delimiter="\t",
            header=None,
            names=["TRACENO", "INDEX", "PICK_TIME"],
        )

        return picks_data.set_index("TRACENO")["PICK_TIME"].astype(float).to_dict()

    @staticmethod
    def read_colon(path: str) -> dict[int, float]:
        """
        Читает файл пиков формата TRACENO: PICK_TIME.

        Parameters
        ----------
        path: str
            Путь к файлу пиков.

        Returns
        -------
        dict[int, float]
            Словарь вида TRACENO -> PICK_TIME.
        """

        picks = {}

        with open(path, "r", encoding="utf-8") as file:
            next(file, None)

            for line in file:
                parts = line.strip().split(":")
                if len(parts) < 2:
                    continue

                traceno = int(parts[0].strip())
                rest = parts[1].split()

                if not rest:
                    continue

                if len(rest) == 2:
                    pick_time = float(rest[1])
                else:
                    pick_time = float(rest[0])

                picks[traceno] = pick_time

        return picks

    @staticmethod
    def map_soux_recx_to_traces(
        picks_df: pd.DataFrame,
        headers_df: pd.DataFrame,
        sou_col: str = "SOU_X",
        rec_col: str = "REC_X",
        tol: float = 1e-6,
    ) -> np.ndarray:
        """
        Сопоставляет пики с трассами по координатам источника и приемника.

        Parameters
        ----------
        picks_df: pd.DataFrame
            Таблица пиков с колонками SOU_X, REC_X, PICK_MS.
        headers_df: pd.DataFrame
            Таблица заголовков трасс.
        sou_col: str, default="SOU_X"
            Название колонки с координатой источника в headers_df.
        rec_col: str, default="REC_X"
            Название колонки с координатой приемника в headers_df.
        tol: float, default=1e-6
            Допуск для сравнения координат.

        Returns
        -------
        np.ndarray
            1D массив длины N. Для каждой трассы содержит PICK_MS или NaN.
        """

        assert "SOU_X" in picks_df.columns, "picks_df должен содержать колонку SOU_X"
        assert "REC_X" in picks_df.columns, "picks_df должен содержать колонку REC_X"
        assert "PICK_MS" in picks_df.columns, "picks_df должен содержать колонку PICK_MS"
        assert sou_col in headers_df.columns, f"headers_df не содержит колонку {sou_col}"
        assert rec_col in headers_df.columns, f"headers_df не содержит колонку {rec_col}"

        def key(source_x: float, receiver_x: float) -> tuple[int, int]:
            return (
                int(round(float(source_x) / tol)),
                int(round(float(receiver_x) / tol)),
            )

        pick_map = {}
        for _, row in picks_df.iterrows():
            pick_map[key(row["SOU_X"], row["REC_X"])] = float(row["PICK_MS"])

        picks_ms = np.full(len(headers_df), np.nan, dtype=float)

        for i in range(len(headers_df)):
            source_x = headers_df.iloc[i][sou_col]
            receiver_x = headers_df.iloc[i][rec_col]
            current_key = key(source_x, receiver_x)

            if current_key in pick_map:
                picks_ms[i] = pick_map[current_key]

        return picks_ms

    @staticmethod
    def map_traceno_to_traces(
        picks: dict[int, float],
        headers_df: pd.DataFrame,
        traceno_col: str = "TRACENO",
    ) -> np.ndarray:
        """
        Сопоставляет пики с трассами по номеру трассы.

        Parameters
        ----------
        picks: dict[int, float]
            Словарь вида TRACENO -> PICK_MS.
        headers_df: pd.DataFrame
            Таблица заголовков трасс.
        traceno_col: str, default="TRACENO"
            Название колонки с номером трассы.

        Returns
        -------
        np.ndarray
            1D массив длины N. Для каждой трассы содержит PICK_MS или NaN.
        """

        assert traceno_col in headers_df.columns, (
            f"headers_df не содержит колонку {traceno_col}"
        )

        picks_ms = np.full(len(headers_df), np.nan, dtype=float)

        for i in range(len(headers_df)):
            traceno = int(headers_df.iloc[i][traceno_col])
            if traceno in picks:
                picks_ms[i] = float(picks[traceno])

        return picks_ms