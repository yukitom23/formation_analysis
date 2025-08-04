import os
import sys
import pathlib

sys.path.append(str(pathlib.Path().resolve()) + "/pose_estimation/")

from logger_generator import make_logger_instance

logger = make_logger_instance(__name__)


class UseFilePath:
    def __init__(self, movie_path):
        os.makedirs("./temp_movie/", exist_ok=True)
        os.makedirs("./after_movie/", exist_ok=True)
        os.makedirs("./temp_json/", exist_ok=True)
        os.makedirs(".././yolo_image/", exist_ok=True)
        os.makedirs("./temp_json/", exist_ok=True)
        os.makedirs("./temp_csv/", exist_ok=True)

        self._settings_file_path(movie_path)
        self.movie_path = movie_path

    def _settings_file_path(self, movie_path):
        self.LOCAL_TEMP_VIDEO = (
            "./temp_movie/" + movie_path[:-4].replace("/", "-") + "_temp.mp4"
        )
        self.LOCAL_TEMP_VIDEO_AFTER = (
            "./after_movie/" + movie_path[:-4].replace("/", "-") + "_after.mp4"
        )
        self.LOCAL_TEMP_VIDEO_AFTER2 = (
            "./after_movie/" + movie_path[:-4].replace("/", "-") + "_after2.mp4"
        )
        self.LOCAL_POSE_JSON_FILE = (
            "./temp_json/" + movie_path[:-4].replace("/", "-") + "_point_data.json"
        )
        self.OUTPUT_VIDEO_NAME = movie_path[:-4] + "_after.mp4"
        

    def file_delete(self):
        for key, local_file in self.__dict__.items():
            if "LOCAL_" in key and os.path.isfile(local_file):
                logger.debug(f"delete file: {key}")
                os.remove(local_file)

