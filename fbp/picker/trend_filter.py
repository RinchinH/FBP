import numpy as np
import pandas as pd
from scipy.optimize import minimize


class TrendFilter:
    """Класс для фильтрации предсказанных пиков по кусочно-линейному тренду."""

    @staticmethod
    def _fit_line_l1(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        """
        Аппроксимирует зависимость y = a*x + b с минимизацией L1-нормы.

        Parameters
        ----------
        x: np.ndarray
            1D массив значений по оси X.
        y: np.ndarray
            1D массив значений по оси Y.

        Returns
        -------
        tuple[float, float]
            Коэффициенты прямой a и b.
        """

        def loss(params: np.ndarray, x_arr: np.ndarray, y_arr: np.ndarray) -> float:
            a, b = params
            return float(np.sum(np.abs(y_arr - (a * x_arr + b))))

        result = minimize(loss, x0=np.array([0.0, 0.0]), args=(x, y))
        a, b = result.x

        return float(a), float(b)

    @staticmethod
    def build_piecewise_trend(
        offsets: np.ndarray,
        pick_ms: np.ndarray,
        n_segments: int = 7,
    ) -> list[tuple[float, float, float, float]]:
        """
        Строит непрерывную кусочно-линейную аппроксимацию годографа.

        Parameters
        ----------
        offsets: np.ndarray
            1D массив удалений OFFSET.
        pick_ms: np.ndarray
            1D массив времен пиков в миллисекундах.
        n_segments: int, default=7
            Количество сегментов кусочно-линейной аппроксимации.

        Returns
        -------
        list[tuple[float, float, float, float]]
            Список сегментов вида (a, b, left, right), где y = a*x + b.
        """

        offsets = np.asarray(offsets, dtype=float)
        pick_ms = np.asarray(pick_ms, dtype=float)

        assert offsets.ndim == 1, "offsets: Ожидался 1D массив"
        assert pick_ms.ndim == 1, "pick_ms: Ожидался 1D массив"
        assert offsets.shape[0] == pick_ms.shape[0], (
            "offsets и pick_ms должны иметь одинаковую длину"
        )
        assert n_segments > 0, "n_segments должен быть положительным"

        mask = np.isfinite(offsets) & np.isfinite(pick_ms)

        if mask.sum() < 2:
            raise ValueError("Недостаточно валидных точек для построения тренда")

        offsets = offsets[mask]
        pick_ms = pick_ms[mask]

        segment_bounds = np.linspace(offsets.min(), offsets.max(), n_segments + 1)

        segments = []
        prev_a = None
        prev_b = None

        for i in range(n_segments):
            left = float(segment_bounds[i])
            right = float(segment_bounds[i + 1])

            if i < n_segments - 1:
                seg_mask = (offsets >= left) & (offsets < right)
            else:
                seg_mask = (offsets >= left) & (offsets <= right)

            if np.sum(seg_mask) < 2:
                continue

            x_seg = offsets[seg_mask]
            y_seg = pick_ms[seg_mask]

            if len(segments) == 0:
                a, b = TrendFilter._fit_line_l1(x_seg, y_seg)
            else:
                y_join = prev_a * left + prev_b

                def loss_slope_only(
                    a_arr: np.ndarray,
                    x_arr: np.ndarray,
                    y_arr: np.ndarray,
                    x0: float,
                    y0: float,
                ) -> float:
                    a_current = float(a_arr[0])
                    b_current = y0 - a_current * x0
                    return float(np.sum(np.abs(y_arr - (a_current * x_arr + b_current))))

                result = minimize(
                    loss_slope_only,
                    x0=np.array([prev_a]),
                    args=(x_seg, y_seg, left, y_join),
                )

                a = float(result.x[0])
                b = float(y_join - a * left)

            segments.append((float(a), float(b), left, right))

            prev_a = a
            prev_b = b

        if len(segments) == 0:
            raise ValueError("Не удалось построить ни одного сегмента тренда")

        return segments

    @staticmethod
    def predict_trend_ms(
        offsets: np.ndarray,
        segments: list[tuple[float, float, float, float]],
    ) -> np.ndarray:
        """
        Вычисляет значения тренда для заданных OFFSET.

        Parameters
        ----------
        offsets: np.ndarray
            1D массив OFFSET.
        segments: list[tuple[float, float, float, float]]
            Список сегментов вида (a, b, left, right).

        Returns
        -------
        np.ndarray
            1D массив значений тренда в миллисекундах.
        """

        offsets = np.asarray(offsets, dtype=float)
        trend_ms = np.full(offsets.shape[0], np.nan, dtype=float)

        for i, (a, b, left, right) in enumerate(segments):
            if i < len(segments) - 1:
                mask = (offsets >= left) & (offsets < right)
            else:
                mask = (offsets >= left) & (offsets <= right)

            trend_ms[mask] = a * offsets[mask] + b

        return trend_ms

    @staticmethod
    def filter_by_trend(
        offsets: np.ndarray,
        pred_idx: np.ndarray,
        dt_ms: float,
        n_segments: int = 7,
        radius_ms: float = 30.0,
    ) -> tuple[np.ndarray, pd.DataFrame, list[tuple[float, float, float, float]]]:
        """
        Фильтрует предсказанные пики по отклонению от кусочно-линейного тренда.

        Parameters
        ----------
        offsets: np.ndarray
            1D массив OFFSET для каждой трассы.
        pred_idx: np.ndarray
            1D массив индексов предсказанных пиков.
        dt_ms: float
            Шаг дискретизации по времени в миллисекундах.
        n_segments: int, default=7
            Количество сегментов для аппроксимации тренда.
        radius_ms: float, default=30.0
            Максимально допустимое отклонение пика от тренда в миллисекундах.

        Returns
        -------
        tuple[np.ndarray, pd.DataFrame, list[tuple[float, float, float, float]]]
            Массив pred_idx после фильтрации, где выбросы заменены на NaN.
            DataFrame с прошедшими фильтрацию пиками.
            Список сегментов тренда.
        """

        offsets = np.asarray(offsets, dtype=float)
        pred_idx = np.asarray(pred_idx, dtype=float)

        assert offsets.ndim == 1, "offsets: Ожидался 1D массив"
        assert pred_idx.ndim == 1, "pred_idx: Ожидался 1D массив"
        assert offsets.shape[0] == pred_idx.shape[0], (
            "offsets и pred_idx должны иметь одинаковую длину"
        )
        assert dt_ms > 0, "dt_ms должен быть положительным"
        assert radius_ms > 0, "radius_ms должен быть положительным"

        pred_ms = pred_idx * float(dt_ms)

        valid = np.isfinite(offsets) & np.isfinite(pred_ms)

        segments = TrendFilter.build_piecewise_trend(
            offsets=offsets[valid],
            pick_ms=pred_ms[valid],
            n_segments=n_segments,
        )

        trend_ms = TrendFilter.predict_trend_ms(
            offsets=offsets,
            segments=segments,
        )

        distance_ms = np.abs(pred_ms - trend_ms)
        keep_mask = valid & np.isfinite(trend_ms) & (distance_ms <= radius_ms)

        filtered_idx = np.full(pred_idx.shape[0], np.nan, dtype=float)
        filtered_idx[keep_mask] = pred_idx[keep_mask]

        filtered_df = pd.DataFrame(
            {
                "OFFSET": offsets[keep_mask],
                "PICK_IDX": filtered_idx[keep_mask],
                "PICK_MS": pred_ms[keep_mask],
                "TREND_MS": trend_ms[keep_mask],
                "DIFF_MS": distance_ms[keep_mask],
            }
        )

        print("passed:", int(keep_mask.sum()), "/", len(keep_mask))
        print("nan after filter:", int(np.isnan(filtered_idx).sum()))

        return filtered_idx, filtered_df, segments