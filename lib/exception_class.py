class poseException(Exception):
    """try-exceptでくくっている処理毎のエラー"""

    _finish_code = 0
    _finish_message_dict = {
        "success": 0,
        "local_file_load_error": 1,
        "movie_dl_error": 2,
        "image_to_array_error": 3,
        "yolov5_error": 4,
        "hrnet_error": 5,
        "process_frames_error": 6,
        "too_many_no-person_frame_error": 7,
        "movie_upload_error": 8,
        "json_upload_error": 10,
        "post_request_error": 11,
        "slack_notification_error": 12,
        "can_not_get_person_pose_error": 13,
        "unexpected_error": 100,
    }

    def __init__(self, *arg):
        self.finish_code = arg[0].get('error_message')

    @property
    def finish_code(self):
        return self._finish_code

    @finish_code.setter
    def finish_code(self, message: str):
        self._finish_code = self._finish_message_dict.get(message, 500)
