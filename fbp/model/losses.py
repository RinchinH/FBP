import tensorflow as tf


class PickerLosses:
    """Класс с функциями выхода модели и функцией потерь."""

    @staticmethod
    def sigmoid_then_l1(x: tf.Tensor, eps: float = 1e-12) -> tf.Tensor:
        """
        Преобразует логиты модели в вероятностное распределение по времени.

        Parameters
        ----------
        x: tf.Tensor
            Тензор логитов размера (B, T, 1).
        eps: float, default=1e-12
            Малое число для защиты от деления на ноль.

        Returns
        -------
        tf.Tensor
            Тензор вероятностей размера (B, T, 1), где сумма по времени равна 1.
        """

        s = tf.nn.sigmoid(x)
        z = tf.reduce_sum(s, axis=1, keepdims=True)
        return s / (z + eps)

    @staticmethod
    def kld_time_loss(eps: float = 1e-12):
        """
        Создает функцию потерь KL-divergence для распределения вероятности по времени.

        Parameters
        ----------
        eps: float, default=1e-12
            Малое число для защиты от log(0).

        Returns
        -------
        callable
            Функция потерь для Keras.
        """

        def loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
            yt = tf.squeeze(y_true, axis=-1)
            yp = tf.squeeze(y_pred, axis=-1)

            yt = tf.clip_by_value(yt, eps, 1.0)
            yp = tf.clip_by_value(yp, eps, 1.0)

            return tf.reduce_mean(
                tf.reduce_sum(yt * tf.math.log(yt / yp), axis=1)
            )

        return loss