import numpy as np
from itertools import chain, count
from collections import defaultdict
from sklearn.neighbors import NearestNeighbors


class TrackPerson:
    def __init__(self):
        # 初期化
        self.is_first_frame: bool = True  # 一フレーム目を検知するフラグ
        self.dammy_dist: int = 100000  # 0と置き換える偽の距離
        self.boxes: list = []  # すべてのフレームの骨格データを保存する

    def push(self, box_center: list):
        self.traces = defaultdict(list)
        if len(box_center) > 0:
            self.curr = np.asarray(box_center)
        else:
            self.curr = np.asarray([(0,0)])
        

        # 前後のフレームで距離と最近傍点を求める
        if self.is_first_frame:  # 最初のフレームはもともとの骨格検知順に並ぶ
            self.prev = self.curr
            self.boxes.append(self.prev)
            for i in range(len(self.curr)):
                self.traces[i] = [self.prev[i]]
            self.is_first_frame = False
        else:
            self._delete_duplicate_array()
            self._adjust_array_length()
            prev_point = self.prev  
            curr_point = self.curr
            self.dists, self.neighbors = self._nearest_neighbors(prev_point, curr_point)
            # 一フレーム前の人物番号をもとに、現在のフレームの人物番号を決定する
            self._decide_person_num()

            # 現フレームの人物番号を次回のprevとして格納
            prev_list = []
            for i in range(len(self.traces)):
                prev_list.append(self.traces[i][0])
            if len(box_center) > 0:
                self.prev = np.asarray(prev_list)
            self.boxes.append(np.asarray(prev_list))
        return self.traces

    def _decide_person_num(self):
        """概要

        一フレーム前の人物番号をもとに、現在のフレームの人物番号を決定する

        Args:
            selfで引っ張って来る必要のある変数(これより前に決定していないといけない変数)
            self.dists (np.array): 現フレームの人物が最も距離が近かった前フレームの人物との距離
            self.neighbors (np.array): 現フレームの人物が最も距離が近かった前フレームの人物番号
            self.boxes(list): すべてのフレームのすべての人物の骨格

        Returns:
            self.traces(defaultdict(list)): 追跡が完了した人物骨格を格納する辞書

        Note:
            骨格追跡アルゴリズムについて

            与えられた距離をソートする(昇順だが例外的に0距離のみ後ろに回す)
            ソートされた距離順に正しく追跡できたものは人物番号をkeyとしてtracesへ骨格を格納
            すべての現フレームの人物番号が格納されたunseenからtracesに格納した番号を削除、unseenには正しく追跡できなかった番号が残る
            正しく追跡できなかった場合はunslottedにその骨格が格納される
            unseenとunslottedを紐づけ、remain_slotsとする

            正しく追跡できなかったもののうち前のフレームの骨格が0埋めされているものに関してはもう一度追跡をする
            それらの人物の過去の骨格情報をそれぞれ平均し、その平均座標と現フレームの残りの人物で距離をとる
            その距離順に人物番号をkeyとしてtracesへ骨格を格納する
            残りのものは上記と同様にunseenとunslottedが決まり、それらを使用して残りの人物番号のところに残りの骨格を適当に格納する


        """
        unslotted = []  # 人物追跡できなかった骨格がここに一時的に格納される
        unseen = set(tuple(np.arange(len(self.neighbors))))  # まだ埋まっていないスロットの番号

        self.dists[
            np.where(self.dists == 0)
        ] = self.dammy_dist  # 距離が0の値の場合、それらを大きな値(100000)に置換
        d_sort = (
            self.dists.argsort()
        )  # 距離の近い順にソートし、その並べ替えの結果を変数に代入(ただし、0(100000になってる)は後ろに並ぶ)

        d_sort_new = self._split_sort_list(d_sort)
        unslotted, unseen = self._decide_slot(unslotted, unseen, d_sort_new)

        availible_slots = chain(sorted(unseen), count(len(self.traces)))
        remain_slots = []
        for slot, skel in zip(availible_slots, unslotted):
            remain_slots.append(slot)
        if remain_slots != []:
            self._decide_remain_person_num_of_current_frame(
                remain_slots, unseen, unslotted
            )

    def _adjust_array_length(self):
        # 前フレームと現在のフレームでの人物数を比較する。
        list_keys = []
        if len(self.prev) > len(self.curr):
            list_c = np.zeros(
                (len(self.prev) - len(self.curr), 2), dtype="float32"
            )
            for i in range(0, len(self.curr)):
                list_keys.append(self.curr[i])
            for i in range(len(self.curr), len(self.prev)):
                list_keys.append(list_c[i - len(self.curr)])
            self.curr = np.asarray(list_keys)

        elif len(self.prev) < len(self.curr):
            list_c = np.zeros(
                (len(self.curr) - len(self.prev), 2), dtype="float32"
            )
            for i in range(0, len(self.prev)):
                list_keys.append(self.prev[i])
            for i in range(len(self.prev), len(self.curr)):
                list_keys.append(list_c[i - len(self.prev)])
            self.prev = np.asarray(list_keys)
        

    def _nearest_neighbors(self, prev_point: np.array, curr_point: np.array):
        nn_model = NearestNeighbors(n_neighbors=1, algorithm="brute")
        nn_model.fit(prev_point)
        dist, nn = nn_model.kneighbors(curr_point, return_distance=True)
        return dist.flatten(), nn.flatten()

    def _delete_duplicate_array(self):
        """概要
        
        同一人物に対して骨格が複数付与される場合に
        重複する骨格を削除する処理
        （全く同様の骨格ではなく、若干ずれた位置の座標となっている）
        
        Note:
            アルゴリズムについて
            現在のフレームの座標を取得し、含まれる骨格同士の距離を測定する
            その後、距離が閾値以下であれば、
        """
        # targets = self.curr
        # max_loop = len(targets)
        # delete_num = 0
        # threshold = 5
        # for i in range(max_loop):
        #     norm = np.linalg.norm(targets-targets[i-delete_num],axis=1)
        #     targets = np.delete(targets, np.where((0 <= norm) & (norm <= threshold)), axis=0)
        #     self.curr = np.delete(self.curr, np.where((0 <= norm) & (norm <= threshold)), axis=0)
        #     delete_num = max_loop - len(targets)
        from sklearn.cluster import DBSCAN

        db = DBSCAN(eps=5, min_samples=1).fit(self.curr)
        _, unique_indices = np.unique(db.labels_, return_index=True)
        self.curr = self.curr[unique_indices]

    def _decide_slot(
        self, unslotted: list, unseen: set, sort: np.array
    ):  # 追跡できる骨格を格納し、残りは後回しにする
        if len(sort) > 0:
            lock_slots = [
                i
                for i in range(len(self.boxes[-1]))
                if self.boxes[-1][i][0] == 0
            ]  # 一フレーム前のフレームが0埋めである人物のslotを確定しリストで返す
            for skel, dist, neighbor in zip(
                self.curr[sort], self.dists[sort], self.neighbors[sort]
            ):
                if neighbor in self.traces or neighbor in lock_slots:
                    unslotted.append(skel)
                else:
                    self.traces[neighbor].append(skel)
                    unseen.discard(neighbor)
        return unslotted, unseen

    def _split_sort_list(self, d_sort: np.array):  # ソートをした結果を四つのリストに場合分けする
        # パターンを3つに分けて再結合
        a = []
        b = []
        c = []
        for dist_num in d_sort:
            if self.dists[dist_num] != 0:
                a.append(dist_num)
            else:
                if self.curr[dist_num][0] != 0:
                    b.append(dist_num)
                else:
                    c.append(dist_num)
        return np.asarray(b + a + c)

    def _decide_remain_person_num_of_current_frame(
        self, remain_slots: list, unseen: set, unslotted: list
    ):
        # 平均骨格座標の決定
        mean_xy = []
        for i in remain_slots:
            frame_num = 0  # 平均するフレームの数
            sum_x = 0
            sum_y = 0
            for pose_data in self.boxes:
                try:
                    sum_x += pose_data[i][0]
                    sum_y += pose_data[i][1]
                    if pose_data[i][0] != 0:  # 0埋めしているものは平均する数に加えない
                        frame_num += 1
                except Exception:  # 可変配列のためself.boxes[j][i][1]の中身がないときがあるその時は何もしない
                    pass
            if frame_num == 0:
                mean_xy.append([0, 0])
            else:
                mean_xy.append([sum_x / frame_num, sum_y / frame_num])
        mean_xy = np.asarray(mean_xy)

        # 平均骨格座標と現フレームの残りの人物骨格で最近傍距離を測定
        unslotted = np.asarray(unslotted)
        dists, neighbors = self._nearest_neighbors(mean_xy, unslotted)

        # 正しく追跡できたものはtracesに格納、それ以外はunslottedへ
        d_sort = dists.argsort()
        unslotted2 = []
        for skel, dist, neighbor in zip(
            unslotted[d_sort], dists[d_sort], neighbors[d_sort]
        ):
            if remain_slots[neighbor] in self.traces:
                unslotted2.append(skel)
            else:
                self.traces[remain_slots[neighbor]].append(skel)
                unseen.discard(remain_slots[neighbor])

        # 空いているスロットへ骨格を格納
        availible_slots2 = chain(sorted(unseen), count(len(self.traces)))
        for slot, skel in zip(availible_slots2, unslotted2):
            self.traces[slot].append(skel)
        
    def append_zero_arr(self):
        # 一フレーム目かどうか確認
        if self.boxes != [] and hasattr(self, "prev"):
            self.boxes.append(np.zeros(self.prev.shape))
        else :
            self.boxes.append(np.zeros((1, 17, 2)))
    
    def process_all_frames(self, pred_boxes):
        for box_center in pred_boxes:
            self.push(box_center)

