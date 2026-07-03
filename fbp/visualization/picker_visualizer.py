import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from fbp.picker import TrendFilter


class PickerVisualizer:
    """Класс для визуализации трасс, вероятностей, пиков и фильтрации по тренду."""

    @staticmethod
    def plot_trace_and_probability(
        X: np.ndarray,
        probabilities: np.ndarray,
        dt_ms: float,
        trace_index: int = 0,
        true_pick_ms: float | None = None,
        figsize: tuple[int, int] = (9, 5),
    ) -> None:
        """
        Строит одну трассу и предсказанную вероятность первого вступления.

        Parameters
        ----------
        X: np.ndarray
            Массив трасс размера (N, T, 1).
        probabilities: np.ndarray
            Массив вероятностей размера (N, T, 1) или (N, T).
        dt_ms: float
            Шаг дискретизации в миллисекундах.
        trace_index: int, default=0
            Индекс трассы для отображения.
        true_pick_ms: float | None, default=None
            Ручной пик в миллисекундах.
        figsize: tuple[int, int], default=(9, 5)
            Размер рисунка.

        Returns
        -------
        None
            Метод строит график.
        """

        assert X.ndim == 3 and X.shape[-1] == 1, "X должен иметь форму (N, T, 1)"
        assert probabilities.ndim in (2, 3), (
            "probabilities должен иметь форму (N, T) или (N, T, 1)"
        )
        assert 0 <= trace_index < X.shape[0], "trace_index выходит за пределы X"

        trace = X[trace_index, :, 0].astype(float)
        trace = trace / (np.max(np.abs(trace)) + 1e-12)

        if probabilities.ndim == 3:
            prob = probabilities[trace_index, :, 0].astype(float)
        else:
            prob = probabilities[trace_index].astype(float)

        time = np.arange(X.shape[1]) * float(dt_ms)

        pred_idx = int(np.argmax(prob))
        pred_pick_ms = pred_idx * float(dt_ms)

        fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True)

        axes[0].plot(time, trace, color="black", linewidth=1.0)
        axes[0].axvline(pred_pick_ms, color="red", linestyle="--", linewidth=1.4, label="pred")

        if true_pick_ms is not None and np.isfinite(true_pick_ms):
            axes[0].axvline(true_pick_ms, color="green", linestyle="--", linewidth=1.2, label="true")

        axes[0].set_ylabel("amplitude")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].plot(time, prob, color="black", linewidth=2.0)
        axes[1].axvline(pred_pick_ms, color="red", linestyle="--", linewidth=1.4, label="pred")

        if true_pick_ms is not None and np.isfinite(true_pick_ms):
            axes[1].axvline(true_pick_ms, color="green", linestyle="--", linewidth=1.2, label="true")

        axes[1].set_xlabel("time, ms")
        axes[1].set_ylabel("probability")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_traces_with_picks(
        X: np.ndarray,
        dt_ms: float,
        true_picks_ms: np.ndarray | None = None,
        pred_picks_idx: np.ndarray | None = None,
        start: int = 0,
        n_show: int = 50,
        pred_is_ms: bool = False,
        figsize: tuple[int, int] = (6, 10),
    ) -> None:
        """
        Строит блок трасс с ручными и/или предсказанными пиками.

        Parameters
        ----------
        X: np.ndarray
            Массив трасс размера (N, T, 1).
        dt_ms: float
            Шаг дискретизации в миллисекундах.
        true_picks_ms: np.ndarray | None, default=None
            Массив ручных пиков в миллисекундах.
        pred_picks_idx: np.ndarray | None, default=None
            Массив предсказанных пиков в индексах или миллисекундах.
        start: int, default=0
            Индекс первой трассы для отображения.
        n_show: int, default=50
            Количество отображаемых трасс.
        pred_is_ms: bool, default=False
            Если True, pred_picks_idx интерпретируется как миллисекунды.
        figsize: tuple[int, int], default=(6, 10)
            Размер рисунка.

        Returns
        -------
        None
            Метод строит график.
        """

        assert X.ndim == 3 and X.shape[-1] == 1, "X должен иметь форму (N, T, 1)"
        assert dt_ms > 0, "dt_ms должен быть положительным"

        n_traces, trace_len, _ = X.shape
        stop = min(start + n_show, n_traces)
        time = np.arange(trace_len) * float(dt_ms)

        if true_picks_ms is not None:
            true_picks_ms = np.asarray(true_picks_ms, dtype=float)
            assert len(true_picks_ms) == n_traces, (
                "true_picks_ms должен иметь длину N"
            )

        if pred_picks_idx is not None:
            pred_picks_idx = np.asarray(pred_picks_idx, dtype=float)
            assert len(pred_picks_idx) == n_traces, (
                "pred_picks_idx должен иметь длину N"
            )

        plt.figure(figsize=figsize)

        added_true = False
        added_pred = False

        for local_i, global_i in enumerate(range(start, stop)):
            trace = X[global_i, :, 0].astype(float)
            trace = trace / (np.max(np.abs(trace)) + 1e-12)

            plt.plot(local_i + trace, time, color="black", linewidth=0.7)

            if true_picks_ms is not None and np.isfinite(true_picks_ms[global_i]):
                plt.scatter(
                    local_i,
                    true_picks_ms[global_i],
                    color="green",
                    s=35,
                    marker="o",
                    edgecolors="black",
                    linewidths=0.5,
                    label="true" if not added_true else None,
                    zorder=5,
                )
                added_true = True

            if pred_picks_idx is not None and np.isfinite(pred_picks_idx[global_i]):
                if pred_is_ms:
                    pred_ms = float(pred_picks_idx[global_i])
                else:
                    pred_ms = float(pred_picks_idx[global_i]) * float(dt_ms)

                plt.scatter(
                    local_i,
                    pred_ms,
                    color="red",
                    s=35,
                    marker="x",
                    label="pred" if not added_pred else None,
                    zorder=6,
                )
                added_pred = True

        plt.xlabel("trace")
        plt.ylabel("time, ms")
        plt.gca().invert_yaxis()

        if added_true or added_pred:
            plt.legend()

        plt.grid(alpha=0.2)
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_probability_map(
        X: np.ndarray,
        probabilities: np.ndarray,
        dt_ms: float,
        start: int = 0,
        n_show: int = 50,
        figsize: tuple[int, int] = (13, 9),
    ) -> None:
        """
        Строит рядом сейсмограмму и карту вероятностей.

        Parameters
        ----------
        X: np.ndarray
            Массив трасс размера (N, T, 1).
        probabilities: np.ndarray
            Массив вероятностей размера (N, T, 1) или (N, T).
        dt_ms: float
            Шаг дискретизации в миллисекундах.
        start: int, default=0
            Индекс первой трассы.
        n_show: int, default=50
            Количество трасс для отображения.
        figsize: tuple[int, int], default=(13, 9)
            Размер рисунка.

        Returns
        -------
        None
            Метод строит график.
        """

        assert X.ndim == 3 and X.shape[-1] == 1, "X должен иметь форму (N, T, 1)"
        assert probabilities.ndim in (2, 3), (
            "probabilities должен иметь форму (N, T) или (N, T, 1)"
        )

        n_traces = X.shape[0]
        stop = min(start + n_show, n_traces)

        block = X[start:stop, :, 0].astype(float)
        block = block / (np.max(np.abs(block)) + 1e-12)

        if probabilities.ndim == 3:
            prob_block = probabilities[start:stop, :, 0].astype(float)
        else:
            prob_block = probabilities[start:stop, :].astype(float)

        time_axis = np.arange(X.shape[1]) * float(dt_ms)

        fig, axes = plt.subplots(1, 2, figsize=figsize)

        axes[0].imshow(
            block.T,
            cmap="seismic",
            aspect="auto",
            origin="upper",
            extent=[start + 1, stop, time_axis[-1], time_axis[0]],
        )
        axes[0].set_title("seismic")
        axes[0].set_xlabel("trace")
        axes[0].set_ylabel("time, ms")

        im = axes[1].imshow(
            prob_block.T,
            cmap="inferno",
            aspect="auto",
            origin="upper",
            extent=[start + 1, stop, time_axis[-1], time_axis[0]],
        )
        axes[1].set_title("probability")
        axes[1].set_xlabel("trace")
        axes[1].set_ylabel("time, ms")

        cbar = plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
        cbar.set_label("P")

        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_trend_filter(
        offsets: np.ndarray,
        pred_idx: np.ndarray,
        filtered_idx: np.ndarray,
        segments: list[tuple[float, float, float, float]],
        dt_ms: float,
        radius_ms: float = 30.0,
        figsize: tuple[int, int] = (10, 6),
    ) -> None:
        """
        Визуализирует фильтрацию пиков по кусочно-линейному тренду.

        Parameters
        ----------
        offsets: np.ndarray
            Массив OFFSET для каждой трассы.
        pred_idx: np.ndarray
            Исходные предсказанные пики в индексах.
        filtered_idx: np.ndarray
            Отфильтрованные пики в индексах, выбросы должны быть NaN.
        segments: list[tuple[float, float, float, float]]
            Список сегментов тренда.
        dt_ms: float
            Шаг дискретизации в миллисекундах.
        radius_ms: float, default=30.0
            Радиус допустимой области вокруг тренда.
        figsize: tuple[int, int], default=(10, 6)
            Размер рисунка.

        Returns
        -------
        None
            Метод строит график.
        """

        offsets = np.asarray(offsets, dtype=float)
        pred_idx = np.asarray(pred_idx, dtype=float)
        filtered_idx = np.asarray(filtered_idx, dtype=float)

        pred_ms = pred_idx * float(dt_ms)
        filtered_ms = filtered_idx * float(dt_ms)

        trend_ms = TrendFilter.predict_trend_ms(
            offsets=offsets,
            segments=segments,
        )

        order = np.argsort(offsets)

        plt.figure(figsize=figsize)

        scatter = plt.scatter(
            offsets,
            pred_ms,
            s=45,
            color="black",
            alpha=0.9,
            edgecolors="none",
            label="predicted picks",
        )

        valid_filtered = np.isfinite(filtered_idx)

        plt.scatter(
            offsets[valid_filtered],
            filtered_ms[valid_filtered],
            s=25,
            color="lime",
            edgecolors="black",
            linewidths=0.5,
            label="filtered picks",
            zorder=5,
        )

        plt.plot(
            offsets[order],
            trend_ms[order],
            color="red",
            linewidth=2.0,
            label="trend",
        )

        plt.fill_between(
            offsets[order],
            trend_ms[order] - radius_ms,
            trend_ms[order] + radius_ms,
            color="red",
            alpha=0.18,
        )

        allowed_patch = Patch(
            facecolor="red",
            alpha=0.18,
            edgecolor="red",
            label=f"±{radius_ms:g} ms zone",
        )

        plt.xlabel("OFFSET, m")
        plt.ylabel("time, ms")
        plt.legend(handles=[scatter, allowed_patch])
        plt.grid(alpha=0.2)
        plt.tight_layout()
        plt.show()


    @staticmethod
    def plot_seismic_with_picks_slider(
        seismic,
        picks: dict[int, float] | np.ndarray | None = None,
        start: int = 0,
        n_show: int = 50,
        normalize: bool = True,
        figsize: tuple[int, int] = (7, 10),
    ) -> None:
        """
        Интерактивно визуализирует трассы из объекта SeismicData с пиками.

        Parameters
        ----------
        seismic
            Объект SeismicData с трассами, dt_ms и headers.
        picks: dict[int, float] | np.ndarray | None, default=None
            Пики в миллисекундах. Можно передать dict TRACENO -> PICK_MS
            или массив длины N.
        start: int, default=0
            Начальная трасса.
        n_show: int, default=50
            Количество трасс в одном окне.
        normalize: bool, default=True
            Если True, каждая трасса нормируется на максимум.
        figsize: tuple[int, int], default=(7, 10)
            Размер рисунка.

        Returns
        -------
        None
            Метод отображает интерактивный график со слайдером.
        """

        import ipywidgets as widgets
        from IPython.display import display, clear_output

        traces = seismic.traces
        headers = seismic.headers
        dt_ms = seismic.dt_ms

        assert traces.ndim == 2, "seismic.traces должен иметь форму (N, T)"
        assert dt_ms > 0, "dt_ms должен быть положительным"

        n_traces, trace_len = traces.shape
        time = np.arange(trace_len) * float(dt_ms)

        slider = widgets.IntSlider(
            min=0,
            max=max(0, n_traces - n_show),
            step=n_show,
            value=start,
            description="start",
            continuous_update=False,
        )

        out = widgets.Output()

        def get_pick_ms(global_i: int) -> float:
            if picks is None:
                return np.nan

            if isinstance(picks, dict):
                traceno = int(headers.iloc[global_i]["TRACENO"])
                return float(picks.get(traceno, np.nan))

            picks_arr = np.asarray(picks, dtype=float)
            return float(picks_arr[global_i])

        def draw(current_start: int) -> None:
            stop = min(current_start + n_show, n_traces)

            plt.figure(figsize=figsize)

            for local_i, global_i in enumerate(range(current_start, stop)):
                trace = traces[global_i].astype(float)

                if normalize:
                    trace = trace / (np.max(np.abs(trace)) + 1e-12)

                plt.plot(
                    local_i + trace,
                    time,
                    color="black",
                    linewidth=0.7,
                )

                pick_ms = get_pick_ms(global_i)

                if np.isfinite(pick_ms):
                    plt.scatter(
                        local_i,
                        pick_ms,
                        color="red",
                        marker="o",
                        s=28,
                        zorder=5,
                    )

            plt.xlabel("trace")
            plt.ylabel("time, ms")
            plt.gca().invert_yaxis()
            plt.grid(alpha=0.2)
            plt.tight_layout()
            plt.show()

        def update(change=None) -> None:
            with out:
                clear_output(wait=True)
                draw(slider.value)

        slider.observe(update, names="value")

        display(widgets.VBox([slider, out]))
        update()

    @staticmethod
    def plot_masks_slider(
        seismic,
        y3: np.ndarray,
        y1: np.ndarray,
        picks: dict[int, float] | np.ndarray | None = None,
        start_trace: int = 0,
        figsize: tuple[int, int] = (10, 9),
    ) -> None:
        """
        Интерактивно визуализирует трассу, трехклассовую маску и гауссову маску.

        Parameters
        ----------
        seismic
            Объект SeismicData с трассами, dt_ms и headers.
        y3: np.ndarray
            Трехклассовая маска размера (N, T, 3).
        y1: np.ndarray
            L1-нормированная гауссова маска размера (N, T, 1).
        picks: dict[int, float] | np.ndarray | None, default=None
            Пики в миллисекундах. Можно передать dict TRACENO -> PICK_MS
            или массив длины N.
        start_trace: int, default=0
            Индекс трассы, который будет выбран по умолчанию.
        figsize: tuple[int, int], default=(10, 9)
            Размер рисунка.

        Returns
        -------
        None
            Метод отображает интерактивный график со слайдером.
        """

        import ipywidgets as widgets
        from IPython.display import display, clear_output

        traces = seismic.traces
        headers = seismic.headers
        dt_ms = seismic.dt_ms

        assert traces.ndim == 2, "seismic.traces должен иметь форму (N, T)"
        assert y3.ndim == 3 and y3.shape[-1] == 3, "y3 должен иметь форму (N, T, 3)"
        assert y1.ndim == 3 and y1.shape[-1] == 1, "y1 должен иметь форму (N, T, 1)"
        assert traces.shape[0] == y3.shape[0] == y1.shape[0], "N не совпадает"
        assert traces.shape[1] == y3.shape[1] == y1.shape[1], "T не совпадает"

        n_traces, trace_len = traces.shape
        time = np.arange(trace_len) * float(dt_ms)

        slider = widgets.IntSlider(
            min=0,
            max=n_traces - 1,
            step=1,
            value=start_trace,
            description="trace",
            continuous_update=False,
        )

        out = widgets.Output()

        def get_pick_ms(global_i: int) -> float:
            if picks is None:
                return np.nan

            if isinstance(picks, dict):
                traceno = int(headers.iloc[global_i]["TRACENO"])
                return float(picks.get(traceno, np.nan))

            picks_arr = np.asarray(picks, dtype=float)
            return float(picks_arr[global_i])

        def draw(idx: int) -> None:
            trace = traces[idx].astype(float)
            trace = trace / (np.max(np.abs(trace)) + 1e-12)

            pick_ms = get_pick_ms(idx)

            fig, axes = plt.subplots(
                5,
                1,
                figsize=figsize,
                sharex=True,
                gridspec_kw={"height_ratios": [2, 1, 1, 1, 1]},
            )

            axes[0].plot(time, trace, color="black", linewidth=1.0)
            axes[0].set_ylabel("trace")

            axes[1].plot(time, y3[idx, :, 0], color="black", linewidth=1.5)
            axes[1].set_ylabel("before")

            axes[2].plot(time, y3[idx, :, 1], color="black", linewidth=1.5)
            axes[2].set_ylabel("pick")

            axes[3].plot(time, y3[idx, :, 2], color="black", linewidth=1.5)
            axes[3].set_ylabel("after")

            axes[4].plot(time, y1[idx, :, 0], color="red", linewidth=2.0)
            axes[4].set_ylabel("gauss")
            axes[4].set_xlabel("time, ms")

            if np.isfinite(pick_ms):
                for ax in axes:
                    ax.axvline(pick_ms, color="red", linestyle="--", alpha=0.5)

            plt.tight_layout()
            plt.show()

        def update(change=None) -> None:
            with out:
                clear_output(wait=True)
                draw(slider.value)

        slider.observe(update, names="value")

        display(widgets.VBox([slider, out]))
        update()

    @staticmethod
    def plot_augmented_slider(
        X_aug: np.ndarray,
        y_aug: np.ndarray,
        dt_ms: float,
        meta_aug=None,
        start_trace: int = 0,
        mask_scale: float = 50.0,
        figsize: tuple[int, int] = (10, 4),
    ) -> None:
        """
        Интерактивно визуализирует аугментированные трассы и соответствующие маски.

        Parameters
        ----------
        X_aug: np.ndarray
            Аугментированные трассы размера (N, T, 1).
        y_aug: np.ndarray
            Аугментированные маски размера (N, T, 1).
        dt_ms: float
            Шаг дискретизации в миллисекундах.
        meta_aug
            Таблица метаданных аугментаций. Обычно pd.DataFrame.
        start_trace: int, default=0
            Индекс трассы, который будет выбран по умолчанию.
        mask_scale: float, default=50.0
            Коэффициент масштабирования маски для отображения поверх трассы.
        figsize: tuple[int, int], default=(10, 4)
            Размер рисунка.

        Returns
        -------
        None
            Метод отображает интерактивный график со слайдером.
        """

        import ipywidgets as widgets
        from IPython.display import display, clear_output

        assert X_aug.ndim == 3 and X_aug.shape[-1] == 1, (
            "X_aug должен иметь форму (N, T, 1)"
        )
        assert y_aug.ndim == 3 and y_aug.shape[-1] == 1, (
            "y_aug должен иметь форму (N, T, 1)"
        )
        assert X_aug.shape == y_aug.shape, "X_aug и y_aug должны совпадать по форме"
        assert dt_ms > 0, "dt_ms должен быть положительным"

        n_traces, trace_len, _ = X_aug.shape
        time = np.arange(trace_len) * float(dt_ms)

        slider = widgets.IntSlider(
            min=0,
            max=n_traces - 1,
            step=1,
            value=start_trace,
            description="aug",
            continuous_update=False,
        )

        out = widgets.Output()

        def get_title(idx: int) -> str:
            if meta_aug is None:
                return f"augmented trace {idx}"

            try:
                return str(meta_aug.iloc[idx].to_dict())
            except Exception:
                return f"augmented trace {idx}"

        def draw(idx: int) -> None:
            trace = X_aug[idx, :, 0].astype(float)
            trace = trace / (np.max(np.abs(trace)) + 1e-12)

            mask = y_aug[idx, :, 0].astype(float)

            pick_idx = int(np.argmax(mask))
            pick_ms = pick_idx * float(dt_ms)

            plt.figure(figsize=figsize)

            plt.plot(
                time,
                trace,
                color="black",
                linewidth=1.0,
                label="aug trace",
            )

            plt.plot(
                time,
                mask * float(mask_scale),
                color="red",
                linewidth=2.0,
                label=f"mask x{mask_scale:g}",
            )

            plt.axvline(
                pick_ms,
                color="blue",
                linestyle="--",
                linewidth=1.2,
                label="pick",
            )

            plt.title(get_title(idx))
            plt.xlabel("time, ms")
            plt.legend()
            plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.show()

        def update(change=None) -> None:
            with out:
                clear_output(wait=True)
                draw(slider.value)

        slider.observe(update, names="value")

        display(widgets.VBox([slider, out]))
        update()


    @staticmethod
    def plot_training_history(
        history,
        figsize: tuple[int, int] = (8, 4),
    ) -> None:
        """
        Визуализирует историю обучения модели.

        Parameters
        ----------
        history
            Объект истории обучения Keras, который возвращается после model.fit().
        figsize: tuple[int, int], default=(8, 4)
            Размер рисунка.

        Returns
        -------
        None
            Метод строит график loss и val_loss.
        """

        assert hasattr(history, "history"), "history должен быть объектом Keras History"
        assert "loss" in history.history, "В history нет ключа 'loss'"

        plt.figure(figsize=figsize)

        plt.plot(
            history.history["loss"],
            label="loss",
            linewidth=2.0,
        )

        if "val_loss" in history.history:
            plt.plot(
                history.history["val_loss"],
                label="val_loss",
                linewidth=2.0,
            )

        plt.xlabel("epoch")
        plt.ylabel("loss")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_traces_with_picks_slider(
            X: np.ndarray,
            dt_ms: float,
            true_picks_ms: np.ndarray | None = None,
            pred_picks_idx: np.ndarray | None = None,
            n_show: int = 51,
            pred_is_ms: bool = False,
            figsize: tuple[int, int] = (6, 10),
    ) -> None:
        """
        Интерактивно строит блок трасс с ручными и/или предсказанными пиками.

        Parameters
        ----------
        X: np.ndarray
            Массив трасс размера (N, T, 1).
        dt_ms: float
            Шаг дискретизации в миллисекундах.
        true_picks_ms: np.ndarray | None, default=None
            Массив ручных пиков в миллисекундах.
        pred_picks_idx: np.ndarray | None, default=None
            Массив предсказанных пиков в индексах или миллисекундах.
        n_show: int, default=51
            Количество отображаемых трасс.
        pred_is_ms: bool, default=False
            Если True, pred_picks_idx интерпретируется как миллисекунды.
        figsize: tuple[int, int], default=(6, 10)
            Размер рисунка.

        Returns
        -------
        None
            Метод отображает интерактивный график со слайдером.
        """

        import ipywidgets as widgets
        from IPython.display import display, clear_output

        assert X.ndim == 3 and X.shape[-1] == 1, "X должен иметь форму (N, T, 1)"

        n_traces, trace_len, _ = X.shape
        time = np.arange(trace_len) * float(dt_ms)

        slider = widgets.IntSlider(
            min=0,
            max=max(0, n_traces - n_show),
            step=n_show,
            value=0,
            description="start",
            continuous_update=False,
        )

        out = widgets.Output()

        def draw(start):
            stop = min(start + n_show, n_traces)

            plt.figure(figsize=figsize)

            for local_i, global_i in enumerate(range(start, stop)):
                trace = X[global_i, :, 0].astype(float)
                trace = trace / (np.max(np.abs(trace)) + 1e-12)

                plt.plot(local_i + trace, time, color="black", linewidth=0.7)

                if true_picks_ms is not None and np.isfinite(true_picks_ms[global_i]):
                    plt.scatter(
                        local_i,
                        true_picks_ms[global_i],
                        color="green",
                        s=35,
                        marker="o",
                        edgecolors="black",
                        linewidths=0.5,
                        zorder=5,
                    )

                if pred_picks_idx is not None and np.isfinite(pred_picks_idx[global_i]):
                    if pred_is_ms:
                        pred_ms = float(pred_picks_idx[global_i])
                    else:
                        pred_ms = float(pred_picks_idx[global_i]) * float(dt_ms)

                    plt.scatter(
                        local_i,
                        pred_ms,
                        color="red",
                        s=35,
                        marker="x",
                        zorder=6,
                    )

            plt.xlabel("trace")
            plt.ylabel("time, ms")
            plt.gca().invert_yaxis()
            plt.grid(alpha=0.2)
            plt.tight_layout()
            plt.show()

        def update(change=None):
            with out:
                clear_output(wait=True)
                draw(slider.value)

        slider.observe(update, names="value")

        display(widgets.VBox([slider, out]))
        update()


    @staticmethod
    def plot_probability_map_slider(
        X: np.ndarray,
        probabilities: np.ndarray,
        dt_ms: float,
        n_show: int = 51,
        figsize: tuple[int, int] = (13, 9),
    ) -> None:
        """
        Интерактивно строит сейсмограмму и карту вероятностей с выбором начальной трассы.

        Parameters
        ----------
        X: np.ndarray
            Массив трасс размера (N, T, 1).
        probabilities: np.ndarray
            Массив вероятностей размера (N, T, 1) или (N, T).
        dt_ms: float
            Шаг дискретизации в миллисекундах.
        n_show: int, default=51
            Количество трасс в одном окне.
        figsize: tuple[int, int], default=(13, 9)
            Размер рисунка.

        Returns
        -------
        None
            Метод отображает интерактивный график со слайдером.
        """

        import ipywidgets as widgets
        from IPython.display import display, clear_output

        assert X.ndim == 3 and X.shape[-1] == 1, "X должен иметь форму (N, T, 1)"
        assert probabilities.ndim in (2, 3), (
            "probabilities должен иметь форму (N, T) или (N, T, 1)"
        )

        n_traces = X.shape[0]

        slider = widgets.IntSlider(
            min=0,
            max=max(0, n_traces - n_show),
            step=n_show,
            value=0,
            description="start",
            continuous_update=False,
        )

        out = widgets.Output()

        def draw(start: int) -> None:
            stop = min(start + n_show, n_traces)

            block = X[start:stop, :, 0].astype(float)
            block = block / (np.max(np.abs(block)) + 1e-12)

            if probabilities.ndim == 3:
                prob_block = probabilities[start:stop, :, 0].astype(float)
            else:
                prob_block = probabilities[start:stop, :].astype(float)

            time_axis = np.arange(X.shape[1]) * float(dt_ms)

            fig, axes = plt.subplots(1, 2, figsize=figsize)

            axes[0].imshow(
                block.T,
                cmap="seismic",
                aspect="auto",
                origin="upper",
                extent=[start + 1, stop, time_axis[-1], time_axis[0]],
            )
            axes[0].set_title(f"seismic {start + 1}-{stop}")
            axes[0].set_xlabel("trace")
            axes[0].set_ylabel("time, ms")

            im = axes[1].imshow(
                prob_block.T,
                cmap="inferno",
                aspect="auto",
                origin="upper",
                extent=[start + 1, stop, time_axis[-1], time_axis[0]],
            )
            axes[1].set_title(f"probability {start + 1}-{stop}")
            axes[1].set_xlabel("trace")
            axes[1].set_ylabel("time, ms")

            cbar = plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
            cbar.set_label("P")

            plt.tight_layout()
            plt.show()

        def update(change=None):
            with out:
                clear_output(wait=True)
                draw(slider.value)

        slider.observe(update, names="value")

        display(widgets.VBox([slider, out]))
        update()



    @staticmethod
    def plot_trace_and_probability_slider(
        X: np.ndarray,
        probabilities: np.ndarray,
        dt_ms: float,
        true_picks_ms: np.ndarray | None = None,
        start_trace: int = 0,
        figsize: tuple[int, int] = (9, 5),
    ) -> None:
        """
        Интерактивно строит одну трассу и вероятность первого вступления.

        Parameters
        ----------
        X: np.ndarray
            Массив трасс размера (N, T, 1).
        probabilities: np.ndarray
            Массив вероятностей размера (N, T, 1) или (N, T).
        dt_ms: float
            Шаг дискретизации в миллисекундах.
        true_picks_ms: np.ndarray | None, default=None
            Массив ручных пиков в миллисекундах.
        start_trace: int, default=0
            Номер трассы для начального отображения.
        figsize: tuple[int, int], default=(9, 5)
            Размер рисунка.

        Returns
        -------
        None
            Метод отображает интерактивный график со слайдером.
        """

        import ipywidgets as widgets
        from IPython.display import display, clear_output

        assert X.ndim == 3 and X.shape[-1] == 1, "X должен иметь форму (N, T, 1)"
        assert probabilities.ndim in (2, 3), (
            "probabilities должен иметь форму (N, T) или (N, T, 1)"
        )

        n_traces, trace_len, _ = X.shape
        time = np.arange(trace_len) * float(dt_ms)

        if true_picks_ms is not None:
            true_picks_ms = np.asarray(true_picks_ms, dtype=float)
            assert len(true_picks_ms) == n_traces, (
                "true_picks_ms должен иметь длину N"
            )

        slider = widgets.IntSlider(
            min=0,
            max=n_traces - 1,
            step=1,
            value=start_trace,
            description="trace",
            continuous_update=False,
        )

        out = widgets.Output()

        def draw(idx: int) -> None:
            trace = X[idx, :, 0].astype(float)
            trace = trace / (np.max(np.abs(trace)) + 1e-12)

            if probabilities.ndim == 3:
                prob = probabilities[idx, :, 0].astype(float)
            else:
                prob = probabilities[idx].astype(float)

            pred_idx = int(np.argmax(prob))
            pred_ms = pred_idx * float(dt_ms)

            true_ms = None
            if true_picks_ms is not None and np.isfinite(true_picks_ms[idx]):
                true_ms = float(true_picks_ms[idx])

            fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True)

            axes[0].plot(time, trace, color="black", linewidth=1.0)
            axes[0].axvline(pred_ms, color="red", linestyle="--", linewidth=1.4, label="pred")

            if true_ms is not None:
                axes[0].axvline(true_ms, color="green", linestyle="--", linewidth=1.2, label="true")

            axes[0].set_ylabel("amplitude")
            axes[0].legend()
            axes[0].grid(alpha=0.3)

            axes[1].plot(time, prob, color="black", linewidth=2.0)
            axes[1].axvline(pred_ms, color="red", linestyle="--", linewidth=1.4, label="pred")

            if true_ms is not None:
                axes[1].axvline(true_ms, color="green", linestyle="--", linewidth=1.2, label="true")

            axes[1].set_xlabel("time, ms")
            axes[1].set_ylabel("probability")
            axes[1].legend()
            axes[1].grid(alpha=0.3)

            plt.tight_layout()
            plt.show()

        def update(change=None):
            with out:
                clear_output(wait=True)
                draw(slider.value)

        slider.observe(update, names="value")

        display(widgets.VBox([slider, out]))
        update()


    @staticmethod
    def plot_prediction_slider(
        seismic,
        true_picks_ms: np.ndarray | None = None,
        pred_picks_idx: np.ndarray | None = None,
        n_show: int = 51,
        pred_is_ms: bool = False,
        normalize: bool = True,
        figsize: tuple[int, int] = (6, 10),
    ) -> None:
        """
        Интерактивно визуализирует трассы из SeismicData с ручными и предсказанными пиками.

        Parameters
        ----------
        seismic
            Объект SeismicData с трассами, dt_ms и headers.
        true_picks_ms: np.ndarray | None, default=None
            Массив ручных пиков в миллисекундах.
        pred_picks_idx: np.ndarray | None, default=None
            Массив предсказанных пиков в индексах или миллисекундах.
        n_show: int, default=51
            Количество трасс в одном окне.
        pred_is_ms: bool, default=False
            Если True, pred_picks_idx интерпретируется как миллисекунды.
        normalize: bool, default=True
            Если True, каждая трасса нормируется на максимум.
        figsize: tuple[int, int], default=(6, 10)
            Размер рисунка.

        Returns
        -------
        None
            Метод отображает интерактивный график со слайдером.
        """

        import ipywidgets as widgets
        from IPython.display import display, clear_output

        traces = seismic.traces
        dt_ms = seismic.dt_ms

        assert traces.ndim == 2, "seismic.traces должен иметь форму (N, T)"
        assert dt_ms > 0, "dt_ms должен быть положительным"

        n_traces, trace_len = traces.shape
        time = np.arange(trace_len) * float(dt_ms)

        if true_picks_ms is not None:
            true_picks_ms = np.asarray(true_picks_ms, dtype=float)
            assert len(true_picks_ms) == n_traces, (
                "true_picks_ms должен иметь длину N"
            )

        if pred_picks_idx is not None:
            pred_picks_idx = np.asarray(pred_picks_idx, dtype=float)
            assert len(pred_picks_idx) == n_traces, (
                "pred_picks_idx должен иметь длину N"
            )

        slider = widgets.IntSlider(
            min=0,
            max=max(0, n_traces - n_show),
            step=n_show,
            value=0,
            description="start",
            continuous_update=False,
        )

        out = widgets.Output()

        def draw(start: int) -> None:
            stop = min(start + n_show, n_traces)

            plt.figure(figsize=figsize)

            added_true = False
            added_pred = False

            for local_i, global_i in enumerate(range(start, stop)):
                trace = traces[global_i].astype(float)

                if normalize:
                    trace = trace / (np.max(np.abs(trace)) + 1e-12)

                plt.plot(
                    local_i + trace,
                    time,
                    color="black",
                    linewidth=0.7,
                )

                if true_picks_ms is not None and np.isfinite(true_picks_ms[global_i]):
                    plt.scatter(
                        local_i,
                        true_picks_ms[global_i],
                        color="green",
                        s=35,
                        marker="o",
                        edgecolors="black",
                        linewidths=0.5,
                        label="true" if not added_true else None,
                        zorder=5,
                    )
                    added_true = True

                if pred_picks_idx is not None and np.isfinite(pred_picks_idx[global_i]):
                    if pred_is_ms:
                        pred_ms = float(pred_picks_idx[global_i])
                    else:
                        pred_ms = float(pred_picks_idx[global_i]) * float(dt_ms)

                    plt.scatter(
                        local_i,
                        pred_ms,
                        color="red",
                        s=35,
                        marker="x",
                        label="pred" if not added_pred else None,
                        zorder=6,
                    )
                    added_pred = True

            plt.xlabel("trace")
            plt.ylabel("time, ms")
            plt.gca().invert_yaxis()

            if added_true or added_pred:
                plt.legend()

            plt.grid(alpha=0.2)
            plt.tight_layout()
            plt.show()

        def update(change=None) -> None:
            with out:
                clear_output(wait=True)
                draw(slider.value)

        slider.observe(update, names="value")
        display(widgets.VBox([slider, out]))
        update()