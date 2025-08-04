
import logging
from logging import Logger
from logging import getLogger, StreamHandler, Formatter
from datetime import datetime
from pytz import timezone


def custome_time(*arg):
    return datetime.now(timezone("Asia/Tokyo")).timetuple()


_Logger: Logger = getLogger('PoseEstimation')
stream_handler = StreamHandler()
stream_handler.setLevel(logging.DEBUG)
handler_format = Formatter(fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
handler_format.converter = custome_time
stream_handler.setFormatter(handler_format)
_Logger.setLevel(logging.INFO)  # TODO: dev の時は debug になるように調整したほうがいいのでは？
_Logger.addHandler(stream_handler)


def make_logger_instance(child_name: str):
    return _Logger.getChild(child_name)
