import numpy as np
import matplotlib.pyplot as plt


class PickerEvaluator:
    """Класс для оценки качества автоматического определения первых вступлений."""

    @staticmethod
    def calculate_errors_ms(
        true_picks_ms: np.ndarray,
        pred_idx: np.ndarray,
        dt_ms: float,
    ) -> np.ndarray:
        """
        Считает абсолютные ошибки между ручными и предсказанными пиками.

        Parameters
        ----------
        true_picks_ms: np.ndarray
            1D массив ручных пиков в миллисекундах.
        pred_idx: np.ndarray
            1D массив индексов предсказанных пиков.
        dt_ms: float
            Шаг дискретизации в миллисекундах.

        Returns
        -------
        np.ndarray
            1D массив абсолютных ошибок в миллисекундах.
        """

        true_picks_ms = np.asarray(true_picks_ms, dtype=float)
        pred_idx = np.asarray(pred_idx, dtype=float)

        assert true_picks_ms.ndim == 1, "true_picks_ms должен быть 1D массивом"
        assert pred_idx.ndim == 1, "pred_idx должен быть 1D массивом"
        assert len(true_picks_ms) == len(pred_idx), (
            "true_picks_ms и pred_idx должны иметь одинаковую длину"
        )
        assert dt_ms > 0, "dt_ms должен быть положительным"

        pred_picks_ms = pred_idx * float(dt_ms)

        mask = np.isfinite(true_picks_ms) & np.isfinite(pred_picks_ms)

        if not mask.any():
            return np.array([], dtype=float)

        return np.abs(true_picks_ms[mask] - pred_picks_ms[mask])

    @staticmethod
    def calculate_report(
        true_picks_ms: np.ndarray,
        pred_idx: np.ndarray,
        dt_ms: float,
        thresholds_ms: tuple[float, ...] = (2.0, 5.0, 10.0),
    ) -> dict:
        """
        Формирует отчет по ошибкам автопикировки.

        Parameters
        ----------
        true_picks_ms: np.ndarray
            1D массив ручных пиков в миллисекундах.
        pred_idx: np.ndarray
            1D массив индексов предсказанных пиков.
        dt_ms: float
            Шаг дискретизации в миллисекундах.
        thresholds_ms: tuple[float, ...], default=(2.0, 5.0, 10.0)
            Пороговые значения ошибки в миллисекундах.

        Returns
        -------
        dict
            Словарь с количеством валидных трасс, mean, median, max и долями по порогам.
        """

        errors_ms = PickerEvaluator.calculate_errors_ms(
            true_picks_ms=true_picks_ms,
            pred_idx=pred_idx,
            dt_ms=dt_ms,
        )

        if errors_ms.size == 0:
            return {
                "n_valid": 0,
                "mean_ms": np.nan,
                "median_ms": np.nan,
                "max_ms": np.nan,
                "thresholds": {},
            }

        thresholds = {}
        for threshold in thresholds_ms:
            thresholds[float(threshold)] = float((errors_ms <= threshold).mean() * 100.0)

        return {
            "n_valid": int(errors_ms.size),
            "mean_ms": float(np.mean(errors_ms)),
            "median_ms": float(np.median(errors_ms)),
            "max_ms": float(np.max(errors_ms)),
            "thresholds": thresholds,
        }

    @staticmethod
    def print_report(report: dict) -> None:
        """
        Печатает отчет по ошибкам.

        Parameters
        ----------
        report: dict
            Словарь отчета из calculate_report.

        Returns
        -------
        None
            Метод печатает отчет.
        """

        print(f"валидных трасс: {report['n_valid']}")
        print(f"median |err|: {report['median_ms']:.2f} ms")
        print(f"mean   |err|: {report['mean_ms']:.2f} ms")
        print(f"max    |err|: {report['max_ms']:.2f} ms")

        for threshold, value in report["thresholds"].items():
            print(f"ошибка ≤ {threshold:g} мс: {value:.2f} % трасс")

    @staticmethod
    def plot_abs_error_hist(
        true_picks_ms: np.ndarray,
        pred_idx: np.ndarray,
        dt_ms: float,
        bin_ms: float = 2.0,
        thresholds_ms: tuple[float, ...] = (2.0, 5.0, 10.0),
        x_max_ms: float | None = 80.0,
        figsize: tuple[int, int] = (10, 6),
    ) -> dict:
        """
        Строит гистограмму абсолютных ошибок и возвращает отчет.

        Parameters
        ----------
        true_picks_ms: np.ndarray
            1D массив ручных пиков в миллисекундах.
        pred_idx: np.ndarray
            1D массив индексов предсказанных пиков.
        dt_ms: float
            Шаг дискретизации в миллисекундах.
        bin_ms: float, default=2.0
            Ширина столбца гистограммы в миллисекундах.
        thresholds_ms: tuple[float, ...], default=(2.0, 5.0, 10.0)
            Пороговые значения для вертикальных линий.
        x_max_ms: float | None, default=80.0
            Максимум по оси X.
        figsize: tuple[int, int], default=(10, 6)
            Размер рисунка.

        Returns
        -------
        dict
            Отчет по ошибкам.
        """

        errors_ms = PickerEvaluator.calculate_errors_ms(
            true_picks_ms=true_picks_ms,
            pred_idx=pred_idx,
            dt_ms=dt_ms,
        )

        report = PickerEvaluator.calculate_report(
            true_picks_ms=true_picks_ms,
            pred_idx=pred_idx,
            dt_ms=dt_ms,
            thresholds_ms=thresholds_ms,
        )

        if errors_ms.size == 0:
            print("Нет валидных пар true/pred.")
            return report

        max_error = float(np.max(errors_ms))
        span = np.ceil(max_error / bin_ms) * bin_ms

        if x_max_ms is not None:
            span = max(span, np.ceil(float(x_max_ms) / bin_ms) * bin_ms)

        edges_plot = np.arange(0.0, span + bin_ms, bin_ms)
        hist_edges = edges_plot.copy()
        hist_edges[1:] += 1e-9

        counts, _ = np.histogram(errors_ms, bins=hist_edges)
        perc = counts / counts.sum() * 100.0

        fig, ax = plt.subplots(figsize=figsize)

        ax.bar(
            edges_plot[:-1],
            perc,
            width=bin_ms,
            align="edge",
            edgecolor="black",
            linewidth=1.0,
            alpha=0.85,
        )

        ax.set_xlabel("|error|, ms", fontsize=16)
        ax.set_ylabel("% of traces", fontsize=16)
        ax.grid(True, axis="y", alpha=0.3)

        if x_max_ms is not None:
            ax.set_xlim(0, float(x_max_ms))

        added_label = False
        for threshold in thresholds_ms:
            ax.axvline(
                threshold,
                linestyle="--",
                linewidth=2,
                color="red",
                label="thresholds" if not added_label else None,
            )
            added_label = True

        if added_label:
            ax.legend(fontsize=14)

        plt.tight_layout()
        plt.show()

        PickerEvaluator.print_report(report)

        return report