import numpy as np
from sklearn.model_selection import train_test_split

from fbp.model import CNNPickerModel
from fbp.processing import MaskBuilder, DataPreprocessor


class PickerTrainer:
    """Класс для подготовки train/test выборок и обучения модели автопикировки."""

    def __init__(
        self,
        max_len: int | None = None,
        test_size: float = 0.2,
        random_state: int | None = None,
    ) -> None:
        """
        Инициализирует trainer.

        Parameters
        ----------
        max_len: int | None, default=None
            Целевая длина трассы. Если None, используется текущая длина X.
        test_size: float, default=0.2
            Доля тестовой выборки.
        random_state: int | None, default=None
            Фиксация случайного разбиения train/test.
        """

        assert 0.0 < test_size < 1.0, "test_size должен быть в диапазоне (0, 1)"

        self.max_len = max_len
        self.test_size = test_size
        self.random_state = random_state

    def split_and_pad(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Делит данные на train/test и приводит их к общей длине.

        Parameters
        ----------
        X: np.ndarray
            Входные трассы размера (N, T, 1).
        y: np.ndarray
            Целевые маски размера (N, T) или (N, T, 1).

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
            X_train, X_test, y_train, y_test.
        """

        assert X.ndim == 3, "X должен иметь форму (N, T, 1)"
        assert y.ndim in (2, 3), "y должен иметь форму (N, T) или (N, T, 1)"
        assert X.shape[0] == y.shape[0], "X и y должны иметь одинаковое число трасс"

        if y.ndim == 2:
            y = y[..., None]
        elif y.ndim == 3:
            y = y[..., :1]

        y = MaskBuilder.l1_normalize(y)

        target_len = self.max_len
        if target_len is None:
            target_len = X.shape[1]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
        )

        X_train = DataPreprocessor.pad_or_crop_traces(X_train, target_len)
        X_test = DataPreprocessor.pad_or_crop_traces(X_test, target_len)
        y_train = DataPreprocessor.pad_or_crop_traces(y_train, target_len)
        y_test = DataPreprocessor.pad_or_crop_traces(y_test, target_len)

        y_train = MaskBuilder.l1_normalize(y_train)
        y_test = MaskBuilder.l1_normalize(y_test)

        return X_train, X_test, y_train, y_test

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 55,
        batch_size: int = 64,
        validation_split: float = 0.2,
        n_blocks: int = 5,
        filters: int = 32,
        kernel_size: int = 32,
        dilation: int = 1,
        dropout: float = 0.05,
        l2_reg: float = 1e-4,
        learning_rate: float = 1e-3,
    ) -> tuple[CNNPickerModel, object, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Создает модель, делит данные на train/test и обучает модель.

        Parameters
        ----------
        X: np.ndarray
            Входные трассы размера (N, T, 1).
        y: np.ndarray
            Целевые маски размера (N, T, 1).
        epochs: int, default=55
            Количество эпох обучения.
        batch_size: int, default=64
            Размер batch.
        validation_split: float, default=0.2
            Доля train-данных для validation.
        n_blocks: int, default=5
            Количество сверточных блоков.
        filters: int, default=32
            Количество фильтров.
        kernel_size: int, default=32
            Размер ядра свертки.
        dilation: int, default=1
            Dilation rate.
        dropout: float, default=0.05
            Dropout.
        l2_reg: float, default=1e-4
            L2-регуляризация.
        learning_rate: float, default=1e-3
            Скорость обучения.

        Returns
        -------
        tuple[CNNPickerModel, object, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
            Модель, история обучения, X_train, X_test, y_train, y_test.
        """

        X_train, X_test, y_train, y_test = self.split_and_pad(X, y)

        model = CNNPickerModel(
            input_shape=(X_train.shape[1], X_train.shape[2]),
            n_blocks=n_blocks,
            filters=filters,
            kernel_size=kernel_size,
            dilation=dilation,
            dropout=dropout,
            l2_reg=l2_reg,
            learning_rate=learning_rate,
        )

        history = model.fit(
            X_train=X_train,
            y_train=y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
        )

        return model, history, X_train, X_test, y_train, y_test