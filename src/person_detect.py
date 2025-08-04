import sys
import numpy as np
import cv2
import pickle
import collections as cl

#
sys.path.append("./lib/")

from yolo_class import EditYolo
from exception_class import poseException
from logger_generator import make_logger_instance

logger = make_logger_instance(__name__)


class PersonDetect:

    noperson_threshold: float = 0.2

    def __init__(
        self,
        movie_path: str,
        input_video: cv2.VideoCapture,
        use_file_class,
        cuda_device,
        gpu_id,
    ):
        self.movie_path: str = movie_path
        self.input_video: cv2.VideoCapture = input_video
        self.use_files = use_file_class
        self.cuda_device = cuda_device
        self.gpu_id = gpu_id

        # yolo・HRNet インスタンスの作成
        self.yolo_instance = self._get_yolo_instance()

        #
        self.no_recognition_count: int = 0
        

    def _get_yolo_instance(self):
        yolo_instance = EditYolo(self.cuda_device, self.gpu_id)
        return yolo_instance

    def _video_to_image_array(self):
        now_frame_num = 0
        image_pers = []
        image_tracknets = []
        import time
        a = time.time()
        while self.input_video.isOpened():
            hasframe, image_bgr = self.input_video.read()
            if hasframe is not True:
                break
            else:
                now_frame_num += 1
                # 入力bgrフレームをrgbフレームへ変換
                image_tracknet = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
                
                # 人物検知用の配列と骨格推定用と画像出力用の配列に画像を格納
                image_pers.append(image_bgr)
                image_tracknets.append(image_tracknet)
                
        self.input_video.release()
        self.video_frame_num = now_frame_num
        print(time.time()-a)
        return image_pers, image_tracknets

    def process_of_person_detect(self, image_pers):
        # yoloによる人物検知処理
        try:
            self.yolo_instance.set_box_model()
            self.pred_boxes = self.yolo_instance.get_person_detection_boxes(image_pers)
            
        except Exception:
            import traceback
            print(traceback.print_exc())
            raise poseException(
                {
                    'error_message': 'yolo_error',
                    'file_name': __file__,
                    'function_name': sys._getframe().f_code.co_name,
                    'line_no': sys._getframe().f_lineno
                }
            )

    def process_video(self):
        # 動画のフレームを配列に格納
        try:
            image_pers, image_tracknets = self._video_to_image_array()
        except Exception:
            import traceback
            print(traceback.print_exc())
            raise poseException(
                {
                    'error_message': 'image_to_array_error',
                    'file_name': __file__,
                    'function_name': sys._getframe().f_code.co_name,
                    'line_no': sys._getframe().f_lineno
                }
            )
        self.process_of_person_detect(image_pers)
        self.image_tracknets = image_tracknets