# -*- coding: utf-8 -*-
"""GG Island AI - 6종 반응속도 테스트 미니게임 자동화 최종 완성본"""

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
from pynput import keyboard, mouse

# Windows 고DPI 배율 보정 (클릭 및 마우스 이동 좌표 밀림 방지)
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

APP_TITLE = "GG Island AI - 6종 미니게임 자동화"

# 1920x1080 전체 화면 기준 상대 좌표 [x_ratio, y_ratio, w_ratio, h_ratio]
REGIONS = {
    "play_area": (0.260, 0.370, 0.480, 0.410),     # 과녁 / 트래킹 / 초록불 / 연타 영역
    "skill_area": (0.310, 0.470, 0.380, 0.210),    # 스킬키 박스 영역
    "word_area": (0.370, 0.415, 0.260, 0.145),     # 색 헷갈림 중앙 보드 내부 글자 영역
    "choice_area": (0.365, 0.655, 0.270, 0.105),   # 색 헷갈림 하단 4개 버튼 영역
    "progress_area": (0.415, 0.355, 0.170, 0.035), # 색 헷갈림 상단 진행도 점 영역
}

ALLOWED_SKILL_KEYS = ("Q", "W", "E", "R", "A", "S", "D", "F")

# 9x9 픽셀 비트맵 폰트 (Q, W, E, R, A, S, D, F)
KEY_TEMPLATES = {
    "Q": [
        "001111100",
        "011000110",
        "110000011",
        "110000011",
        "110000011",
        "110011011",
        "011001110",
        "001111011",
        "000000011",
    ],
    "W": [
        "110000011",
        "110000011",
        "110010011",
        "110111011",
        "110111011",
        "111101111",
        "011000110",
        "011000110",
        "010000010",
    ],
    "E": [
        "111111111",
        "111111111",
        "110000000",
        "110000000",
        "111111100",
        "110000000",
        "110000000",
        "111111111",
        "111111111",
    ],
    "R": [
        "111111100",
        "111111110",
        "110000111",
        "110000111",
        "111111110",
        "111111000",
        "110011100",
        "110001110",
        "110000111",
    ],
    "A": [
        "000111000",
        "001111100",
        "011000110",
        "110000011",
        "111111111",
        "111111111",
        "110000011",
        "110000011",
        "110000011",
    ],
    "S": [
        "011111110",
        "111000111",
        "110000000",
        "011111000",
        "001111110",
        "000000111",
        "000000111",
        "111000111",
        "011111110",
    ],
    "D": [
        "111111000",
        "111111100",
        "110001110",
        "110000111",
        "110000111",
        "110000111",
        "110001110",
        "111111100",
        "111111000",
    ],
    "F": [
        "111111111",
        "111111111",
        "110000000",
        "110000000",
        "111111100",
        "111111100",
        "110000000",
        "110000000",
        "110000000",
    ],
}

# 색상별 HSV 범위 (과녁 붉은색, 트래킹 주황색, 색 헷갈림 4색 분리)
COLOR_RANGES_HSV = {
    "red": [((0, 120, 90), (7, 255, 255)), ((165, 110, 90), (180, 255, 255))],
    "orange": [((8, 120, 120), (22, 255, 255))],
    "yellow": [((23, 120, 140), (36, 255, 255))],
    "green": [((45, 95, 90), (85, 255, 255))],
    "blue": [((95, 110, 90), (132, 255, 255))],
}

# 색 헷갈림 하단 4개 버튼 고정 순서 (1: 빨강, 2: 파랑, 3: 초록, 4: 노랑)
CONFUSION_SLOT_INDEX = {
    "red": 0,
    "blue": 1,
    "green": 2,
    "yellow": 3,
}

CONFUSION_LABELS_KR = {
    "red": "빨강(1)",
    "blue": "파랑(2)",
    "green": "초록(3)",
    "yellow": "노랑(4)",
}

VK_SCANCODES = {
    "Q": (0x51, 0x10),
    "W": (0x57, 0x11),
    "E": (0x45, 0x12),
    "R": (0x52, 0x13),
    "A": (0x41, 0x1E),
    "S": (0x53, 0x1F),
    "D": (0x44, 0x20),
    "F": (0x46, 0x21),
}


def crop_rel(frame, rel_box):
    h, w = frame.shape[:2]
    rx, ry, rw, rh = rel_box
    x1 = max(0, int(w * rx))
    y1 = max(0, int(h * ry))
    x2 = min(w, int(w * (rx + rw)))
    y2 = min(h, int(h * (ry + rh)))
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
            rows = KEY_TEMPLATES[ch]
            arr = np.array([[255 if c == "1" else 0 for c in row] for row in rows], dtype=np.uint8)
            self.templates[ch] = cv2.resize(arr, (27, 27), interpolation=cv2.INTER_NEAREST)

    def _match_glyph(self, bin_patch):
        ys, xs = np.where(bin_patch > 0)
        if len(xs) < 12:
            return None, -1.0
        cropped = bin_patch[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        if cropped.shape[0] < 6 or cropped.shape[1] < 4:
            return None, -1.0
        glyph = cv2.resize(cropped, (27, 27), interpolation=cv2.INTER_AREA)

        best_ch, best_score = None, -1.0
        for ch, tmpl in self.templates.items():
            res = cv2.matchTemplate(glyph, tmpl, cv2.TM_CCOEFF_NORMED)
            score = float(res[0][0])
            if score > best_score:
                best_score = score
                best_ch = ch
        return best_ch, best_score

    def recognize_skill_keys(self, frame):
        roi, _ = crop_rel(frame, REGIONS["skill_area"])
        if roi.size == 0:
            return []

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        rh, rw = gray.shape[:2]

        best_sequence = []
        best_avg_score = 0.0

        for mode_flag in (cv2.THRESH_BINARY_INV, cv2.THRESH_BINARY):
            _, thresh = cv2.threshold(gray, 115, 255, mode_flag)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            boxes = []
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                aspect = w / float(max(1, h))
                if (
                    9 <= w <= rw * 0.22
                    and 11 <= h <= rh * 0.55
                    and 0.35 <= aspect <= 1.35
                ):
                    boxes.append((x, y, w, h))

            if not (2 <= len(boxes) <= 6):
                continue

            boxes.sort(key=lambda b: b[0])
            mid_ys = [b[1] + b[3] * 0.5 for b in boxes]
            median_y = float(np.median(mid_ys))
            aligned = [b for b in boxes if abs((b[1] + b[3] * 0.5) - median_y) <= 18.0]

            if not (2 <= len(aligned) <= 5):
                continue

            seq = []
            scores = []
            for x, y, w, h in aligned:
                ch, sc = self._match_glyph(thresh[y:y + h, x:x + w])
                if ch and sc >= 0.42:
                    seq.append(ch)
                    scores.append(sc)

            if len(seq) == len(aligned) and 2 <= len(seq) <= 5:
                avg_sc = sum(scores) / len(scores)
                if avg_sc > best_avg_score:
                    best_avg_score = avg_sc
                    best_sequence = seq

        return best_sequence

    def detect_color_confusion(self, frame):
        word_roi, _ = crop_rel(frame, REGIONS["word_area"])
        choice_roi, (cx0, cy0, cw, ch) = crop_rel(frame, REGIONS["choice_area"])
        prog_roi, _ = crop_rel(frame, REGIONS["progress_area"])
        if word_roi.size == 0 or choice_roi.size == 0:
            return None

        hsv_word = cv2.cvtColor(word_roi, cv2.COLOR_BGR2HSV)
        best_color = None
        best_pixels = 60
        for cname in ("red", "blue", "green", "yellow"):
            cnt = int(np.count_nonzero(color_mask(hsv_word, cname)))
            if cnt > best_pixels:
                best_pixels = cnt
                best_color = cname

        if not best_color:
            return None

        active_mask = color_mask(hsv_word, best_color)
        ys, xs = np.where(active_mask > 0)
        word_geom = (int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())) if len(xs) else (0, 0, 0, 0)
        prog_sum = int(np.sum(prog_roi)) // 1000 if prog_roi.size else 0
        problem_sig = f"{best_color}:{word_geom}:{prog_sum}"

        hsv_choice = cv2.cvtColor(choice_roi, cv2.COLOR_BGR2HSV)
        target_mask = color_mask(hsv_choice, best_color)
        contours, _ = cv2.findContours(target_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        click_pt = None
        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) >= 50:
                x, y, w, h = cv2.boundingRect(largest)
                click_pt = (cx0 + x + w // 2, cy0 + y + h // 2)

        if click_pt is None:
            slot = CONFUSION_SLOT_INDEX[best_color]
            slot_w = cw / 4.0
            click_pt = (int(cx0 + slot_w * (slot + 0.5)), int(cy0 + ch * 0.45))

        return best_color, click_pt, problem_sig

    def
