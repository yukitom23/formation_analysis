import json

class OutputOperation:
    def __init__(
        self,
        person_points,
        ball_points
    ):
        self.person_points = person_points
        self.ball_points = ball_points
    
    def make_points_list(self):
        frame_num = len(self.person_points)
        all_frame_list = []
        for i in range(frame_num):
            frame_data_dict = {}
            frame_data_dict["frame_num"] = i
            person_point_dict = {}
            # 最後のフレームの人物数に合わせて各フレームの人数を増やす。足りない人物情報はゼロ埋めする
            for j in range(len(self.person_points[i])):
                point_dict = {}
                point_dict["x"] = int(self.person_points[i][j][0])
                point_dict["y"] = int(self.person_points[i][j][1])
                person_point_dict["data_"+str(j)] = point_dict
            for j in range(len(self.person_points[i]), len(self.person_points[-1])):
                point_dict = {}
                point_dict["x"] = 0
                point_dict["y"] = 0
                person_point_dict["data_"+str(j)] = point_dict
            frame_data_dict["person_points"] = person_point_dict
            ball_point_dict = {}
            ball_point_dict["x"] = int(self.ball_points[i][0])
            ball_point_dict["y"] = int(self.ball_points[i][1])
            frame_data_dict["ball_point"] = ball_point_dict
            all_frame_list.append(frame_data_dict)
        self.all_frame_list = all_frame_list
    
    def output_json(self,filename):
        with open(filename, "w") as f:
            json.dump(self.all_frame_list, f, indent=4)
