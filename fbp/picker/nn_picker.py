import numpy as np

from fbp.model import CNNPickerModel


class NNPicker:
    """Класс для автоматического определения первых вступлений готовой CNN моделью."""

    def __init__(
        self,
        input_shape: tuple[int, int],
        weights_path: str | None = None,
        n_blocks: int = 5,
        filters: int = 32,
        kernel_size: int = 32,
        dilation: int = 1,
        dropout: float = 0.05,
        l2_reg: float = 1e-4,
        learning_rate: float = 1e-3,
    ) -> None:
        """
        Инициализирует нейросетевой picker.

        Parameters
        ----------
        input_shape: tuple[int, int]
            Форма входной трассы без batch-размерности, например (T, 1).
        weights_path: str | None, default=None
            Путь к сохраненным весам модели. Если None, модель создается без загрузки весов.
        n_blocks: int, default=5
            Количество сверточных блоков модели.
        filters: int, default=32
            Количество фильтров в Conv1D слоях.
        kernel_size: int, default=32
            Размер ядра свертки.
        dilation: int, default=1
            Dilation rate для Conv1D.
        dropout: float, default=0.05
            Вероятность Dropout.
        l2_reg: float, default=1e-4
            Коэффициент L2-регуляризации.
        learning_rate: float, default=1e-3
            Скорость обучения Adam.
        """

        self.input_shape = input_shape
        self.weights_path = weights_path

        self.model = CNNPickerModel(
            input_shape=input_shape,
            n_blocks=n_blocks,
            filters=filters,
            kernel_size=kernel_size,
            dilation=dilation,
            dropout=dropout,
            l2_reg=l2_reg,
            learning_rate=learning_rate,
        )

        if weights_path is not None:
            self.load_weights(weights_path)

    def load_weights(self, path: str) -> None:
        """
        Загружает веса модели.

        Parameters
        ----------
        path: str
            Путь к файлу весов.
        """

        self.model.load_weights(path)
        self.weights_path = path

    def predict_proba(
        self,
        X: np.ndarray,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """
        Предсказывает вероятностные маски первых вступлений.

        Parameters
        ----------
        X: np.ndarray
            Входные трассы размера (N, T, 1).
        batch_size: int | None, default=None
            Размер batch для предсказания.

        Returns
        -------
        np.ndarray
            Вероятностные маски размера (N, T, 1).
        """

        assert X.ndim == 3, "X должен иметь форму (N, T, 1)"
        assert X.shape[1:] == self.input_shape, (
            f"Ожидалась форма трассы {self.input_shape}, получено {X.shape[1:]}"
        )

        return self.model.predict(X, batch_size=batch_size)

    def predict_indices(
        self,
        X: np.ndarray,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """
        Возвращает индексы первых вступлений по максимуму вероятностной маски.

        Parameters
        ----------
        X: np.ndarray
            Входные трассы размера (N, T, 1).
        batch_size: int | None, default=None
            Размер batch для предсказания.

        Returns
        -------
        np.ndarray
            1D массив индексов первых вступлений.
        """

        probabilities = self.predict_proba(X, batch_size=batch_size)
        return np.argmax(probabilities[:, :, 0], axis=1).astype(int)

    def predict_ms(
        self,
        X: np.ndarray,
        dt_ms: float,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """
        Возвращает времена первых вступлений в миллисекундах.

        Parameters
        ----------
        X: np.ndarray
            Входные трассы размера (N, T, 1).
        dt_ms: float
            Шаг дискретизации по времени в миллисекундах.
        batch_size: int | None, default=None
            Размер batch для предсказания.

        Returns
        -------
        np.ndarray
            1D массив времен первых вступлений в миллисекундах.
        """

        assert dt_ms > 0, "dt_ms должен быть положительным"

        indices = self.predict_indices(X, batch_size=batch_size)
        return indices.astype(float) * float(dt_ms)

    def predict_all(
        self,
        X: np.ndarray,
        dt_ms: float,
        batch_size: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Возвращает вероятности, индексы и времена первых вступлений.

        Parameters
        ----------
        X: np.ndarray
            Входные трассы размера (N, T, 1).
        dt_ms: float
            Шаг дискретизации по времени в миллисекундах.
        batch_size: int | None, default=None
            Размер batch для предсказания.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray]
            Вероятностные маски размера (N, T, 1).
            Индексы первых вступлений размера N.
            Времена первых вступлений в миллисекундах размера N.
        """

        probabilities = self.predict_proba(X, batch_size=batch_size)
        indices = np.argmax(probabilities[:, :, 0], axis=1).astype(int)
        times_ms = indices.astype(float) * float(dt_ms)

        return probabilities, indices, times_ms