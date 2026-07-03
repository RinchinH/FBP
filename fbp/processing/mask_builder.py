import numpy as np
import pandas as pd


class MaskBuilder:
    """Класс для построения обучающих масок первых вступлений."""

    @staticmethod
    def build_three_class_mask_by_traceno(
        picks: dict[int, float],
        headers: pd.DataFrame,
        trace_len: int,
        dt_ms: float,
        traceno_col: str = "TRACENO",
    ) -> np.ndarray:
        """
        Создает трехклассовую маску первых вступлений по номеру трассы.

        Для каждой трассы формируются три класса:
            class 0 - область до первого вступления;
            class 1 - точка первого вступления;
            class 2 - область после первого вступления.

        Parameters
        ----------
        picks: dict[int, float]
            Словарь вида TRACENO -> PICK_MS.
        headers: pd.DataFrame
            Таблица заголовков трасс.
        trace_len: int
            Длина трассы в отсчетах.
        dt_ms: float
            Шаг дискретизации по времени в миллисекундах.
        traceno_col: str, default="TRACENO"
            Название колонки с номером трассы в headers.

        Returns
        -------
        np.ndarray
            3D массив масок размера (N, T, 3).
        """

        assert traceno_col in headers.columns, (
            f"headers не содержит колонку {traceno_col}"
        )
        assert trace_len > 0, "trace_len должен быть положительным"
        assert dt_ms > 0, "dt_ms должен быть положительным"

        n_traces = len(headers)
        mask = np.zeros((n_traces, trace_len, 3), dtype=np.float32)

        traceno_to_index = {
            int(traceno): i
            for i, traceno in enumerate(headers[traceno_col].values)
        }

        missed = 0

        for traceno, pick_ms in picks.items():
            if pick_ms is None or not np.isfinite(pick_ms):
                missed += 1
                continue

            trace_index = traceno_to_index.get(int(traceno))

            if trace_index is None:
                missed += 1
                continue

            pick_index = int(round(float(pick_ms) / float(dt_ms)))

            if 0 <= pick_index < trace_len:
                mask[trace_index, :pick_index, 0] = 1.0
                mask[trace_index, pick_index, 1] = 1.0
                mask[trace_index, pick_index + 1:, 2] = 1.0
            else:
                missed += 1

        print("missed picks:", missed)
        return mask

    @staticmethod
    def build_three_class_mask_from_array(
        picks_ms: np.ndarray,
        trace_len: int,
        dt_ms: float,
    ) -> np.ndarray:
        """
        Создает трехклассовую маску из массива времен пиков.

        Parameters
        ----------
        picks_ms: np.ndarray
            1D массив времен пиков в миллисекундах. Для отсутствующих пиков используется NaN.
        trace_len: int
            Длина трассы в отсчетах.
        dt_ms: float
            Шаг дискретизации по времени в миллисекундах.

        Returns
        -------
        np.ndarray
            3D массив масок размера (N, T, 3).
        """

        picks_ms = np.asarray(picks_ms, dtype=float)

        assert picks_ms.ndim == 1, "picks_ms: Ожидался 1D массив"
        assert trace_len > 0, "trace_len должен быть положительным"
        assert dt_ms > 0, "dt_ms должен быть положительным"

        n_traces = len(picks_ms)
        mask = np.zeros((n_traces, trace_len, 3), dtype=np.float32)

        missed = 0

        for i, pick_ms in enumerate(picks_ms):
            if not np.isfinite(pick_ms):
                missed += 1
                continue

            pick_index = int(round(float(pick_ms) / float(dt_ms)))

            if 0 <= pick_index < trace_len:
                mask[i, :pick_index, 0] = 1.0
                mask[i, pick_index, 1] = 1.0
                mask[i, pick_index + 1:, 2] = 1.0
            else:
                missed += 1

        print("missed picks:", missed)
        return mask

    @staticmethod
    def make_gaussian_mask_from_three_class(
        three_class_mask: np.ndarray,
        dt_ms: float,
        sigma_ms: float = 18.0,
        radius_sigmas: int = 3,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Создает гауссову маску первого вступления из трехклассовой маски.

        Из канала class 1 берется импульс пика, после чего он сворачивается
        с гауссовым ядром. На выходе получается двухканальная маска:
            channel 0 - вероятность области первого вступления;
            channel 1 - дополнение 1 - channel 0.

        Parameters
        ----------
        three_class_mask: np.ndarray
            3D массив размера (N, T, 3).
        dt_ms: float
            Шаг дискретизации по времени в миллисекундах.
        sigma_ms: float, default=18.0
            Стандартное отклонение гауссовой маски в миллисекундах.
        radius_sigmas: int, default=3
            Радиус гауссова ядра в количествах sigma.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, float]
            Двухканальная гауссова маска размера (N, T, 2).
            Гауссово ядро.
            Sigma в отсчетах.
        """

        three_class_mask = np.asarray(three_class_mask, dtype=np.float32)

        assert three_class_mask.ndim == 3, (
            "three_class_mask: Ожидался 3D массив размера (N, T, 3)"
        )
        assert three_class_mask.shape[-1] == 3, (
            "Последняя размерность three_class_mask должна быть равна 3"
        )
        assert dt_ms > 0, "dt_ms должен быть положительным"
        assert sigma_ms > 0, "sigma_ms должен быть положительным"
        assert radius_sigmas > 0, "radius_sigmas должен быть положительным"

        n_traces, trace_len, _ = three_class_mask.shape

        sigma_samples = max(float(sigma_ms) / float(dt_ms), 1e-6)
        radius = int(np.ceil(radius_sigmas * sigma_samples))

        x = np.arange(-radius, radius + 1, dtype=np.float32)
        kernel = np.exp(-(x ** 2) / (2.0 * sigma_samples ** 2)).astype(np.float32)
        kernel /= max(kernel.max(), 1e-8)

        gaussian_mask = np.zeros((n_traces, trace_len, 2), dtype=np.float32)

        for i in range(n_traces):
            impulse = three_class_mask[i, :, 1].astype(np.float32)

            if impulse.any():
                conv = np.convolve(impulse, kernel, mode="same")
            else:
                conv = np.zeros(trace_len, dtype=np.float32)

            conv = np.clip(conv, 0.0, 1.0)

            gaussian_mask[i, :, 0] = conv
            gaussian_mask[i, :, 1] = 1.0 - conv

        return gaussian_mask, kernel, sigma_samples

    @staticmethod
    def get_pick_indices_from_mask(mask: np.ndarray, channel: int = 0) -> np.ndarray:
        """
        Возвращает индексы первых вступлений по максимуму маски.

        Parameters
        ----------
        mask: np.ndarray
            2D или 3D массив маски размера (N, T) или (N, T, C).
        channel: int, default=0
            Номер канала, по которому ищется максимум.

        Returns
        -------
        np.ndarray
            1D массив индексов первых вступлений.
        """

        mask = np.asarray(mask, dtype=np.float32)

        assert mask.ndim in (2, 3), "mask: Ожидался массив (N, T) или (N, T, C)"

        if mask.ndim == 3:
            assert 0 <= channel < mask.shape[-1], "channel выходит за пределы маски"
            mask_2d = mask[:, :, channel]
        else:
            mask_2d = mask

        return np.argmax(mask_2d, axis=1).astype(int)

    @staticmethod
    def l1_normalize(mask: np.ndarray, eps: float = 1e-12) -> np.ndarray:
        """
        Нормирует маску так, чтобы сумма по времени была равна 1.

        Parameters
        ----------
        mask: np.ndarray
            Массив масок размера (N, T) или (N, T, 1).
        eps: float, default=1e-12
            Малое число для защиты от деления на ноль.

        Returns
        -------
        np.ndarray
            L1-нормированная маска размера (N, T, 1).
        """

        mask = np.asarray(mask, dtype=np.float32)

        assert mask.ndim in (2, 3), "mask: Ожидался массив (N, T) или (N, T, 1)"

        if mask.ndim == 2:
            mask = mask[..., None]

        denom = np.sum(np.abs(mask), axis=1, keepdims=True)
        normalized = np.where(denom > eps, mask / (denom + eps), mask)

        return normalized.astype(np.float32)

    @staticmethod
    def build_l1_gaussian_target_from_picks_array(
        picks_ms: np.ndarray,
        trace_len: int,
        dt_ms: float,
        sigma_ms: float = 18.0,
        radius_sigmas: int = 3,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Строит итоговую L1-нормированную гауссову целевую маску из массива пиков.

        Parameters
        ----------
        picks_ms: np.ndarray
            1D массив времен пиков в миллисекундах.
        trace_len: int
            Длина трассы в отсчетах.
        dt_ms: float
            Шаг дискретизации по времени в миллисекундах.
        sigma_ms: float, default=18.0
            Стандартное отклонение гауссовой маски в миллисекундах.
        radius_sigmas: int, default=3
            Радиус гауссова ядра в количествах sigma.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            L1-нормированная маска размера (N, T, 1).
            Гауссово ядро.
        """

        three_class_mask = MaskBuilder.build_three_class_mask_from_array(
            picks_ms=picks_ms,
            trace_len=trace_len,
            dt_ms=dt_ms,
        )

        gaussian_mask, kernel, _ = MaskBuilder.make_gaussian_mask_from_three_class(
            three_class_mask=three_class_mask,
            dt_ms=dt_ms,
            sigma_ms=sigma_ms,
            radius_sigmas=radius_sigmas,
        )

        target = gaussian_mask[..., 0:1].astype(np.float32)
        target = MaskBuilder.l1_normalize(target)

        return target, kernel