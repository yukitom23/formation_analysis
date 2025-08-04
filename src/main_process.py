import click
import cv2
import sys
import torch
import time
import numpy as np
sys.path.append("./lib/")
from db_util import EditS3
from exception_class import poseException
from person_detect import PersonDetect
from track_ball import TrackBall
from person_tracking import TrackPerson
from output_operation import OutputOperation
from file_operator import UseFilePath
from logger_generator import make_logger_instance

logger = make_logger_instance(__name__)

@click.command()
@click.option(
    "--movie_full_path",
    "-v",
    type=str,
    default="stg-tennislabo/6/14/user_movies/0006-01-0007/auto/pre/left_gopro10.mp4",
    help="Process an image. Read all standard formats (jpg, png, bmp, etc.).",
)
@click.option("--gpu_id", "-g", type=int, default=0, help="Please input gpu_id")

def StartAnalysis(
    movie_full_path: str,
    gpu_id: int,
):
    movie_full_path_split = movie_full_path.split("/")
    s3_bucket = movie_full_path_split[0]
    movie_path = '/'.join(movie_full_path_split[1:])
    try:
        torch.cuda.synchronize()
        start_time = time.time()
        # 使用するGPUデバイスの選択
        cuda_device = (
            torch.device("cuda", index=gpu_id)
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        # 1. ローカルのファイルの準備
        try:
            use_files = UseFilePath(movie_path)
            logger.debug(use_files.__dict__)
        except Exception:
            raise poseException(
                {
                    'error_message': 'local_file_load_error',
                    'file_name': __file__,
                    'function_name': sys._getframe().f_code.co_name,
                    'line_no': sys._getframe().f_lineno
                }
            )

        # 2. 動画のDL
        logger.info("====== start to download movie ======")

        try:
            s3_instance = EditS3(
                use_file_class=use_files,
                bucket_name=s3_bucket,
            )
            s3_instance.get_input_video(movie_path=movie_path)
        except Exception as e:
            print(e)
            raise poseException(
                {
                    'error_message': 'movie_dl_error',
                    'file_name': __file__,
                    'function_name': sys._getframe().f_code.co_name,
                    'line_no': sys._getframe().f_lineno
                }
            )
        
        # 3. 動画とメタデータの読み込み
        input_video = cv2.VideoCapture(use_files.LOCAL_TEMP_VIDEO)
        fps = input_video.get(cv2.CAP_PROP_FPS)
        input_video_width = int(input_video.get(cv2.CAP_PROP_FRAME_WIDTH))
        input_video_height = int(input_video.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # 4. 人物検知処理
        logger.info("====== start to analyze movie ======")
        person_detect_instance = PersonDetect(
            movie_path,
            input_video,
            use_files,
            cuda_device,
            gpu_id,
        )
        person_detect_instance.process_video()

        # 人物追跡
        track_person_instance = TrackPerson()
        track_person_instance.process_all_frames(person_detect_instance.pred_boxes)

        # ボール追跡
        track_ball_instance = TrackBall(
            person_detect_instance.image_tracknets,
            cuda_device,
            gpu_id,
            input_video_width,
            input_video_height,
        )
        track_ball_instance.main_process()
        track_ball_instance.modify_ball_point()

        output_instance = OutputOperation(track_person_instance.boxes, track_ball_instance.ball_points)      
        output_instance.make_points_list()
        output_instance.output_json(use_files.LOCAL_POSE_JSON_FILE)
        s3_instance.upload_skelton_data(movie_path)

        finish_code = 0


    except poseException as pose_error:
        is_analysis_success = "false"
        logger.error(pose_error)
        finish_code = pose_error.finish_code
    except Exception as error:
        import traceback
        is_analysis_success = "false"
        logger.error(error)
        logger.error(traceback.format_exc())
        finish_code = 100  # unexpected_error
    finally:
        use_files.file_delete()
        torch.cuda.synchronize()
        elapsed_time = time.time() - start_time
        logger.info(f"====== 全体実行時間: {elapsed_time} ======")
        logger.info("====== END all processing ======")
    return finish_code

if __name__ == "__main__":
    returncode = StartAnalysis(standalone_mode=False)
    sys.exit(returncode)