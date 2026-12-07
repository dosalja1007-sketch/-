# -*- coding: utf-8 -*-
"""GG Island AI - 6종 미니게임 자동화 (노란빛 스킬키 1회 입력 + 고속 정밀 과녁 클릭)"""

import ctypes
import math
import queue
import threading
import time
import traceback
import tkinter as tk
from tkinter import ttk

import cv2
import mss
import numpy as np

APP_TITLE = "GG Island AI - 6종 미니게임 자동화"

# 1920x1080 기준 상대 좌표 [x_ratio, y_ratio, w_ratio, h_ratio]
REGIONS = {
    "play_area": (0.255, 0.365, 0.490, 0.425),
    "skill_area": (0.295, 0.455, 0.410, 0.235),
    "word_area": (0.370, 0.415, 0.260, 0.145),
    "choice_area": (0.365, 0.655, 0.270, 0.105),
    "progress_area": (0.415, 0.355, 0.170, 0.035),
}

ALLOWED_SKILL_KEYS = ("Q", "W", "E", "R", "A", "S", "D", "F")

KEY_TEMPLATES = {
    "Q": ["001111100", "011000110", "110000011", "110000011", "110000011", "110011011", "011001110", "001111011", "000000011"],
    "W": ["110000011", "110000011", "110010011", "110111011", "110111011", "111101111", "011000110", "011000110", "010000010"],
    "E": ["111111111", "111111111", "110000000", "110000000", "111111100", "110000000", "110000000", "111111111", "111111111"],
    "R": ["111111100", "111111110", "110000111", "110000111", "111111110", "111111000", "110011100", "110001110", "110000111"],
    "A": ["000111000", "001111100", "011000110", "110000011", "111111111", "111111111", "110000011", "110000011", "110000011"],
    "S": ["011111110", "111000111", "110000000", "011111000", "001111110", "000000111", "000000111", "111000111", "011111110"],
    "D": ["111111000", "111111100", "110001110", "110000111", "110000111", "110000111", "110001110", "111111100", "111111000"],
    "F": ["111111111", "111111111", "110000000", "110000000", "111111100", "111111100", "110000000", "110000000", "110000000"],
}

COLOR_RANGES_HSV = {
    "red": [((0, 95, 85), (9, 255, 255)), ((163, 95, 85), (180, 255, 255))],
    "orange": [((8, 120, 120), (22, 255, 255))],
    "yellow": [((15, 95, 135), (38, 255, 255))],
    "green": [((45, 95, 90), (85, 255, 255))],
    "blue": [((95, 110, 90), (132, 255, 255))],
}

CONFUSION_SLOT_INDEX = {"red": 0, "blue": 1, "green": 2, "yellow": 3}
CONFUSION_LABELS_KR = {"red": "빨강(1)", "blue": "파랑(2)", "green": "초록(3)", "yellow": "노랑(4)"}

VK_SCANCODES = {
    "Q": (0x51, 0x10), "W": (0x57, 0x11), "E": (0x45, 0x12), "R": (0x52, 0x13),
    "A": (0x41, 0x1E), "S": (0x53, 0x1F), "D": (0x44, 0x20), "F": (0x46, 0x21),
}

VK_F7 = 0x76
VK_F8 = 0x77


def crop_rel(frame, rel_box):
    h, w = frame.shape[:2]
    rx, ry, rw, rh = rel_box
    x1, y1 = max(0, int(w * rx)), max(0, int(h * ry))
    x2, y2 = min(w, int(w * (rx + rw))), min(h, int(h * (ry + rh)))
    return frame[y1:y2, x1:x2], (x1, y1, x2 - x1, y2 - y1)


def color_mask(hsv_img, color_name):
    mask_total = np.zeros(hsv_img.shape[:2], dtype=np.uint8)
    for lower, upper in COLOR_RANGES_HSV[color_name]:
        m = cv2.inRange(hsv_img, np.array(lower, dtype=np.uint8), np.array(upper, dtype=np.uint8))
        mask_total = cv2.bitwise_or(mask_total, m)
    return mask_total


class GameAnalyzer:
    def __init__(self):
        self.templates = {}
        for ch in ALLOWED_SKILL_KEYS:
            arr = np.array([[255 if c == "1" else 0 for c in row] for row in KEY_TEMPLATES[ch]], dtype=np.uint8)
            self.templates[ch] = cv2.resize(arr, (27, 27
        
