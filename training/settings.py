import yaml
from pathlib import Path

class Settings:
    def __init__(self):
        current_path = Path(__file__).resolve().parent
        with open(f"{current_path}/config.yaml", "r", encoding="utf-8") as f:
            self.__config = yaml.safe_load(f)
        self.__raw_data_folder = self.__config.get('RAW_DATA_FOLDER', 'data')
        self.__labeled_data_folder = self.__config.get('LABELED_DATA_FOLDER', 'labeled')
        self.__epochs = self.__config.get('EPOCHS', 100)

    @property
    def raw_data_folder(self):
        return self.__raw_data_folder

    @property
    def labeled_data_folder(self):
        return self.__labeled_data_folder

    @property
    def epochs(self):
        return self.__epochs

settings = Settings()