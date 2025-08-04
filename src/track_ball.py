import torch
import torchvision
import sys
import cv2
import numpy as np
import six
import pandas as pd

sys.path.append("./lib/")
from tracknet import TrackNet

class TrackBall:
    def __init__(
        self,
        image_tracknets,
        cuda_device,
        gpu_id,
        input_video_width,
        input_video_height,
    ):
        self.image_tracknets = image_tracknets
        self.cuda_device = cuda_device
        self.gpu_id = gpu_id
        self.model_path = "./model/track.pt"
        self.imgsz = [288, 512]
        self.input_video_width = input_video_width
        self.input_video_height = input_video_height
        self.ball_points = []
    
    def _load_model(self):
        self.track_model = TrackNet().to(self.cuda_device)
        self.track_model.load_state_dict(torch.load(self.model_path))
        self.track_model.eval()

    def _get_shuttle_position(self,img):
        if np.amax(img) <= 0:
            # (visible, cx, cy)
            return (0, 0, 0)

        else:
            (cnts, _) = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            assert (len(cnts) != 0)

            rects = [cv2.boundingRect(ctr) for ctr in cnts]
            max_area_idx = 0
            max_area = rects[max_area_idx][2] * rects[max_area_idx][3]

            for ii in range(len(rects)):
                area = rects[ii][2] * rects[ii][3]
                if area > max_area:
                    max_area_idx = ii
                    max_area = area
            target = rects[max_area_idx]
            (cx, cy) = (int(target[0] + target[2] / 2), int(target[1] + target[3] / 2))

            # (visible, cx, cy)
            return (1, cx, cy)
    
    def modify_ball_point(self):
        distance_threshold = 50
        max_gap=5
        # ステップ1: リストを DataFrame に変換
        df = pd.DataFrame(self.ball_points, columns=['x', 'y'])

       # ステップ2: 0 → NaN に変換（欠損とみなす）
        df.replace(0, np.nan, inplace=True)

        # ステップ3: 外れ値を検出（距離で判定）
        outlier_mask = pd.Series(False, index=df.index)
        for i in range(1, len(df)):
            if df.iloc[i].isnull().any() or df.iloc[i - 1].isnull().any():
                continue
            dist = np.linalg.norm(df.iloc[i] - df.iloc[i - 1])
            if dist > distance_threshold:
                outlier_mask[i] = True

        # ステップ4: 外れ値を NaN に
        df[outlier_mask] = np.nan

        # ステップ5: 長すぎる連続欠損をそのまま0に戻す
        for col in ['x', 'y']:
            is_nan = df[col].isna()
            start = None
            for i in range(len(is_nan)):
                if is_nan[i]:
                    if start is None:
                        start = i
                else:
                    if start is not None:
                        gap_len = i - start
                        if gap_len > max_gap:
                            df.loc[start:i, col] = 0  # 6連続以上なら0に戻す
                        start = None
            # 最後までNaNが続いた場合の処理
            if start is not None:
                gap_len = len(is_nan) - start
                if gap_len > max_gap:
                    df.loc[start:, col] = 0

        # ステップ6: 線形補完
        df.interpolate(method='linear', inplace=True)

        # ステップ7: 両端補完
        df.fillna(method='bfill', inplace=True)
        df.fillna(method='ffill', inplace=True)

        # ステップ8: 補完対象外だったものを再び0に変換（残ったNaN）
        df.fillna(0, inplace=True)

        # ステップ9: 四捨五入してintに
        df = df.round().astype(int)

        # ステップ6: リスト形式に戻して返す
        for frame in self.ball_points:
            print(frame)
        print("--------------------------------------------")
        for frame in df.values.tolist():
            print(frame)
        return df.values.tolist()
      

    def main_process(self):
        self._load_model()
        for i in six.moves.range(0, len(self.image_tracknets), 3):
            if i > len(self.image_tracknets) -3:
                images = self.image_tracknets[-4:-1]
            else:
                images = self.image_tracknets[i:i+3]
            imgs_torch = []
            for img in images:
                img_torch = torchvision.transforms.ToTensor()(img).to(self.cuda_device)   # already [0, 1]
                img_torch = torchvision.transforms.functional.resize(img_torch, self.imgsz, antialias=True)
                imgs_torch.append(img_torch)
            imgs_torch = torch.cat(imgs_torch, dim=0).unsqueeze(0)
            preds = self.track_model(imgs_torch)
            preds = preds[0].detach().cpu().numpy()
            y_preds = preds > 0.5
            y_preds = y_preds.astype('float32')
            y_preds = y_preds*255
            y_preds = y_preds.astype('uint8')
            if i > len(self.image_tracknets) -3:
                for j in range(3+i-len(self.image_tracknets), 3):
                    (visible, cx_pred, cy_pred) = self._get_shuttle_position(y_preds[j])
                    (cx, cy) = (int(cx_pred*self.input_video_width/self.imgsz[1]), int(cy_pred*self.input_video_height/self.imgsz[0]))
                    self.ball_points.append([cx, cy])
                    #print(f"{[cx, cy]}")
            else:
                for j in range(3):
                    (visible, cx_pred, cy_pred) = self._get_shuttle_position(y_preds[j])
                    (cx, cy) = (int(cx_pred*self.input_video_width/self.imgsz[1]), int(cy_pred*self.input_video_height/self.imgsz[0]))
                    self.ball_points.append([cx, cy])
                    #print(f"{[cx, cy]}")



    