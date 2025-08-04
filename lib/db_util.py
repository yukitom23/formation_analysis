import sys
import boto3
import pathlib
import subprocess
sys.path.append(str(pathlib.Path().resolve()) + "/pose_estimation/")

from logger_generator import make_logger_instance

logger = make_logger_instance(__name__)


class EditS3:

    def __init__(
        self,
        use_file_class,
        bucket_name: str,
    ) -> None:
        self.bucket_name = bucket_name
        self.bucket = self._get_s3_instance()
        self.use_files = use_file_class

    def _get_s3_instance(self):
        s3 = boto3.resource("s3")
        s3_bucket = s3.Bucket(self.bucket_name)
        return s3_bucket

    def get_input_video(self, movie_path: str):
        self.bucket.download_file(movie_path, self.use_files.LOCAL_TEMP_VIDEO)

    def upload_output_video(self, output_video):
        cmd = (
            "ffmpeg -i "
            + self.use_files.LOCAL_TEMP_VIDEO_AFTER
            + " -movflags faststart"
            + " -vcodec libx264"
            + " -acodec libfaac"
            + " -loglevel quiet "
            + self.use_files.LOCAL_TEMP_VIDEO_AFTER2
        )
        _ = subprocess.call(cmd.split())
        self.bucket.upload_file(
            self.use_files.LOCAL_TEMP_VIDEO_AFTER2, self.use_files.OUTPUT_VIDEO_NAME
        )

    def upload_skelton_data(self, movie_path: str):
        name = movie_path.split("/")[-1]
        self.s3_pickle_key = movie_path.replace(name, "point_data.json")
        self.bucket.upload_file(self.use_files.LOCAL_POSE_JSON_FILE, self.s3_pickle_key)
