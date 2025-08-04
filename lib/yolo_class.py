import six
from ultralytics import YOLO
import torch

from logger_generator import make_logger_instance

logger = make_logger_instance(__name__)

class EditYolo:
    def __init__(self, cuda_device, gpu_num) -> None:
        self.batch_size: int = 8
        self.weights: str = "yolov10s.pt"
        self.cuda_device: str = cuda_device
        self.gpu_num: int = gpu_num
        self._delete_yolo_print()

    def _delete_yolo_print(self):
        # yoloの標準出力を無理やりログの警告レベルに変更して、表示させないようにする
        from logging import getLogger,WARNING
        getLogger('ultralytics').setLevel(WARNING)

    def set_box_model(self):
        box_model = YOLO(self.weights)
        self.box_model = box_model

    def get_person_detection_boxes(self, imgs):
        person_boxes = []  # 動画中の人物領域全ての座標を格納(人物領域数=フレーム数)
        for i in six.moves.range(0, len(imgs), self.batch_size):
            preds = self.box_model.predict(imgs[i: i + self.batch_size], classes=[0], half=True)
            for j in range(0, len(preds)):
                pred_boxes = [
                    (int((g[0]+g[2])/2), int((g[1]+g[2])/2))
                    for g in list(preds[j].boxes.data[:, :4].cpu().detach().numpy())
                ]
                person_boxes.append(pred_boxes)
        return person_boxes