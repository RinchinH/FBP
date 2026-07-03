import numpy as np
import pandas as pd


class PicksWriter:
    """Класс для сохранения предсказанных времен первых вступлений."""

    @staticmethod
    def _format_pick_ms(value: float, precision: int = 11) -> str:
        """
        Форматирует время пика без лишних нулей.

        Parameters
        ----------
        value: float
            Время пика в миллисекундах.
        precision: int, default=11
            Количество знаков точности.

        Returns
        -------
        str
            Строковое представление времени пика.
        """

        return np.format_float_positional(
            float(value),
            precision=precision,
            unique=False,
            fractional=False,
            trim="-",
        )

    @staticmethod
    def save_soux_recx(
        path_out: str,
        headers: pd.DataFrame,
        pred_idx: np.ndarray,
        dt_ms: float,
        sou_col: str = "SOU_X",
        rec_col: str = "REC_X",
    ) -> None:
        """
        Сохраняет пики в формате SOU_X:REC_X.

        Parameters
        ----------
        path_out: str
            Путь для сохранения файла.
        headers: pd.DataFrame
            Таблица заголовков трасс.
        pred_idx: np.ndarray
            1D массив индексов пиков. Значения NaN не сохраняются.
        dt_ms: float
            Шаг дискретизации в миллисекундах.
        sou_col: str, default="SOU_X"
            Название колонки координаты источника.
        rec_col: str, default="REC_X"
            Название колонки координаты приемника.

        Returns
        -------
        None
            Метод сохраняет файл на диск.
        """

        pred_idx = np.asarray(pred_idx, dtype=float)

        assert pred_idx.ndim == 1, "pred_idx должен быть 1D массивом"
        assert len(headers) == len(pred_idx), (
            "Количество строк headers должно совпадать с количеством пиков"
        )
        assert dt_ms > 0, "dt_ms должен быть положительным"
        assert sou_col in headers.columns, f"headers не содержит колонку {sou_col}"
        assert rec_col in headers.columns, f"headers не содержит колонку {rec_col}"

        with open(path_out, "w", encoding="utf-8") as file:
            file.write("SOU_X:REC_X\n")

            for i in range(len(pred_idx)):
                idx = pred_idx[i]

                if not np.isfinite(idx):
                    continue

                sou_x = float(headers.iloc[i][sou_col])
                rec_x = float(headers.iloc[i][rec_col])
                pick_ms = float(idx) * float(dt_ms)

                pick_str = PicksWriter._format_pick_ms(pick_ms)

                line = f"{sou_x:12.5f}:{rec_x:12.5f} {pick_str}\n"
                file.write(line)

        print("saved picks file:", path_out)