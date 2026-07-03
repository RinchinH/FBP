import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.optimizers import Adam

from fbp.model.losses import PickerLosses


class CNNPickerModel:
    """Класс для создания, обучения и загрузки CNN модели автопикировки."""

    def __init__(
        self,
        input_shape: tuple[int, int],
        n_blocks: int = 5,
        filters: int = 32,
        kernel_size: int = 32,
        dilation: int = 1,
        dropout: float = 0.05,
        l2_reg: float = 1e-4,
        learning_rate: float = 1e-3,
    ) -> None:
        """
        Инициализирует CNN модель для определения первых вступлений.

        Parameters
        ----------
        input_shape: tuple[int, int]
            Форма входной трассы без batch-размерности, например (T, 1).
        n_blocks: int, default=5
            Количество сверточных блоков.
        filters: int, default=32
            Количество фильтров в каждом Conv1D слое.
        kernel_size: int, default=32
            Размер ядра свертки.
        dilation: int, default=1
            Dilated rate для Conv1D.
        dropout: float, default=0.05
            Вероятность Dropout.
        l2_reg: float, default=1e-4
            Коэффициент L2-регуляризации.
        learning_rate: float, default=1e-3
            Скорость обучения Adam.
        """

        assert len(input_shape) == 2, "input_shape должен быть вида (T, C)"
        assert input_shape[0] > 0, "Длина трассы должна быть положительной"
        assert input_shape[1] > 0, "Количество каналов должно быть положительным"
        assert n_blocks > 0, "n_blocks должен быть положительным"
        assert filters > 0, "filters должен быть положительным"
        assert kernel_size > 0, "kernel_size должен быть положительным"

        self.input_shape = input_shape
        self.n_blocks = n_blocks
        self.filters = filters
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.dropout = dropout
        self.l2_reg = l2_reg
        self.learning_rate = learning_rate

        self.model = self._build_model()

    def _build_model(self) -> tf.keras.Model:
        """
        Создает архитектуру CNN модели.

        Returns
        -------
        tf.keras.Model
            Скомпилированная Keras модель.
        """

        model = models.Sequential(name="cnn_first_break_picker")

        for block_index in range(self.n_blocks):
            kwargs = {}

            if block_index == 0:
                kwargs["input_shape"] = self.input_shape

            model.add(
                layers.Conv1D(
                    filters=self.filters,
                    kernel_size=self.kernel_size,
                    padding="same",
                    dilation_rate=self.dilation,
                    kernel_initializer="he_normal",
                    kernel_regularizer=regularizers.l2(self.l2_reg),
                    **kwargs,
                )
            )
            model.add(layers.BatchNormalization())
            model.add(layers.Activation(tf.nn.silu))
            model.add(layers.Dropout(self.dropout))

        model.add(layers.Conv1D(1, 3, padding="same", activation=None))
        model.add(
            layers.Lambda(
                PickerLosses.sigmoid_then_l1,
                name="sigmoid_l1",
            )
        )

        model.compile(
            optimizer=Adam(self.learning_rate),
            loss=PickerLosses.kld_time_loss(),
            metrics=[],
        )

        return model

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        epochs: int = 55,
        batch_size: int = 64,
        validation_split: float = 0.2,
        verbose: int = 1,
    ) -> tf.keras.callbacks.History:
        """
        Обучает CNN модель.

        Parameters
        ----------
        X_train: np.ndarray
            Входные трассы размера (N, T, 1).
        y_train: np.ndarray
            Целевые маски размера (N, T, 1).
        epochs: int, default=55
            Количество эпох обучения.
        batch_size: int, default=64
            Размер batch.
        validation_split: float, default=0.2
            Доля обучающих данных для validation.
        verbose: int, default=1
            Уровень вывода Keras fit.

        Returns
        -------
        tf.keras.callbacks.History
            История обучения модели.
        """

        assert X_train.ndim == 3, "X_train должен иметь форму (N, T, 1)"
        assert y_train.ndim == 3, "y_train должен иметь форму (N, T, 1)"
        assert X_train.shape == y_train.shape, "X_train и y_train должны совпадать по форме"

        return self.model.fit(
            X_train,
            y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=verbose,
        )

    def predict(self, X: np.ndarray, batch_size: int | None = None) -> np.ndarray:
        """
        Выполняет предсказание вероятностной маски первого вступления.

        Parameters
        ----------
        X: np.ndarray
            Входные трассы размера (N, T, 1).
        batch_size: int | None, default=None
            Размер batch для предсказания.

        Returns
        -------
        np.ndarray
            Предсказанные вероятностные маски размера (N, T, 1).
        """

        assert X.ndim == 3, "X должен иметь форму (N, T, 1)"
        return self.model.predict(X, batch_size=batch_size)

    def predict_indices(self, X: np.ndarray, batch_size: int | None = None) -> np.ndarray:
        """
        Возвращает индексы первых вступлений по максимуму предсказанной маски.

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

        pred = self.predict(X, batch_size=batch_size)
        return np.argmax(pred[:, :, 0], axis=1).astype(int)

    def save_weights(self, path: str) -> None:
        """
        Сохраняет веса модели.

        Parameters
        ----------
        path: str
            Путь для сохранения весов.
        """

        import os

        directory = os.path.dirname(path)

        if directory:
            os.makedirs(directory, exist_ok=True)

        self.model.save_weights(path)

    def load_weights(self, path: str) -> None:
        """
        Загружает веса модели.

        Parameters
        ----------
        path: str
            Путь к сохраненным весам.
        """

        self.model.load_weights(path)

    def summary(self) -> None:
        """
        Печатает структуру модели.

        Returns
        -------
        None
            Метод выводит summary модели в stdout.
        """

        self.model.summary()