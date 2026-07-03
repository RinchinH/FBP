from pathlib import Path


class ProjectPaths:
    """Класс с основными путями проекта First Break Picking."""

    FBP_DIR = Path(__file__).resolve().parents[1]
    PROJECT_DIR = FBP_DIR.parent

    WEIGHTS_DIR = FBP_DIR / "weights"
    NOTEBOOKS_DIR = FBP_DIR / "notebooks"
    OUTPUTS_DIR = FBP_DIR / "outputs"

    @staticmethod
    def create_dirs() -> None:
        """
        Создает основные рабочие папки проекта.

        Returns
        -------
        None
            Метод создает папки weights и outputs, если они отсутствуют.
        """

        ProjectPaths.WEIGHTS_DIR.mkdir(exist_ok=True)
        ProjectPaths.OUTPUTS_DIR.mkdir(exist_ok=True)

    @staticmethod
    def get_weights_path(filename: str) -> Path:
        """
        Возвращает путь к файлу весов.

        Parameters
        ----------
        filename: str
            Имя файла весов.

        Returns
        -------
        Path
            Полный путь к файлу весов внутри fbp/weights.
        """

        ProjectPaths.create_dirs()
        return ProjectPaths.WEIGHTS_DIR / filename

    @staticmethod
    def get_output_path(filename: str) -> Path:
        """
        Возвращает путь к выходному файлу.

        Parameters
        ----------
        filename: str
            Имя выходного файла.

        Returns
        -------
        Path
            Полный путь к файлу внутри fbp/outputs.
        """

        ProjectPaths.create_dirs()
        return ProjectPaths.OUTPUTS_DIR / filename