import ast
import zipfile
from pathlib import Path

main_py = '''# -*- coding: utf-8 -*-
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
    "play_area": (0.255, 0.365, 0.490, 0.425),     # 과녁 / 트래킹 / 초록불 / 연타 영역
    "skill_area": (0.295, 0.455, 0.410, 0.235),    # 스킬키 박스 영역 (넓게 스캔)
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

# 색상별 HSV 범위
COLOR_RANGES_HSV = {
    "red": [((0, 95, 85), (9, 255, 255)), ((163, 95, 85), (180, 255, 255))],
    "orange": [((8, 120, 120), (22, 255, 255))],
    "yellow": [((16, 100, 130), (36, 255, 255))],
    "green": [((45, 95, 90), (85, 255, 255))],
    "blue": [((95, 110, 90), (132, 255, 255))],
}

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

# Windows 가상 키코드 + 스캔코드 (브라우저/Canvas 키 입력 누락 방지)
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

# SendInput 구조체 정의 (pynput/keybd_event가 막히는 웹 게임용 저수준 키보드 입력)
PUL = ctypes.POINTER(ctypes.c_ulong)


class KeyBdInput(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_ushort),
        ("wScan", ctypes.c_ushort),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", PUL),
    ]


class HardwareInput(ctypes.Structure):
    _fields_ = [
        ("uMsg", ctypes.c_ulong),
        ("wParamL", ctypes.c_short),
        ("wParamH", ctypes.c_ushort),
    ]


class MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", PUL),
    ]


class InputI(ctypes.Union):
    _fields_ = [
        ("ki", KeyBdInput),
        ("mi", MouseInput),
        ("hi", HardwareInput),
    ]


class Input(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_ulong),
        ("ii", InputI),
    ]


def send_scancode_key(key_char):
    k = key_char.upper()
    if k not in VK_SCANCODES:
        return
    vk, scan = VK_SCANCODES[k]
    extra = ctypes.c_ulong(0)

    # Key Down (VK + ScanCode 동시 전달)
    ii_down = InputI()
    ii_down.ki = KeyBdInput(vk, scan, 0x0008, 0, ctypes.pointer(extra))
    inp_down = Input(ctypes.c_ulong(1), ii_down)
    ctypes.windll.user32.SendInput(1, ctypes.pointer(inp_down), ctypes.sizeof(inp_down))

    time.sleep(0.014)

    # Key Up
    ii_up = InputI()
    ii_up.ki = KeyBdInput(vk, scan, 0x0008 | 0x0002, 0, ctypes.pointer(extra))
    inp_up = Input(ctypes.c_ulong(1), ii_up)
    ctypes.windll.user32.SendInput(1, ctypes.pointer(inp_up), ctypes.sizeof(inp_up))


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
        if len(xs) < 10:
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
        """스킬키 미니게임 전용: 키캡 내부 글자(Q, W, E, R, A, S, D, F)만 정밀 추출"""
        roi, _ = crop_rel(frame, REGIONS["skill_area"])
        if roi.size == 0:
            return []

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        rh, rw = gray.shape[:2]

        # 1단계: 키캡 사각형 박스(테두리)를 먼저 찾아 내부 글자만 분리
        _, dark_mask = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(dark_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        keycap_boxes = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            aspect = w / float(max(1, h))
            # 키캡 하나 크기 (정사각형에 가까운 박스)
            if 26 <= w <= rw * 0.22 and 26 <= h <= rh * 0.65 and 0.72 <= aspect <= 1.35:
                keycap_boxes.append((x, y, w, h))

        # 중복/중첩 박스 제거
        keycap_boxes.sort(key=lambda b: (b[0], -b[2] * b[3]))
        filtered_caps = []
        for box in keycap_boxes:
            if not any(abs(box[0] - prev[0]) < 18 and abs(box[1] - prev[1]) < 18 for prev in filtered_caps):
                filtered_caps.append(box)

        if 2 <= len(filtered_caps) <= 6:
            mid_ys = [b[1] + b[3] * 0.5 for b in filtered_caps]
            median_y = float(np.median(mid_ys))
            aligned_caps = [b for b in filtered_caps if abs((b[1] + b[3] * 0.5) - median_y) <= 20.0]

            if 2 <= len(aligned_caps) <= 5:
                seq = []
                for x, y, w, h in aligned_caps:
                    # 키캡 외곽 테두리(상하좌우 22%)를 잘라내고 순수 알파벳 영역만 추출
                    pad_x = max(4, int(w * 0.22))
                    pad_y = max(4, int(h * 0.22))
                    inner = gray[y + pad_y:y + h - pad_y, x + pad_x:x + w - pad_x]
                    if inner.size == 0:
                        continue
                    _, inner_bin = cv2.threshold(inner, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
                    ch, sc = self._match_glyph(inner_bin)
                    if ch and sc >= 0.38:
                        seq.append(ch)
                if len(seq) == len(aligned_caps) and 2 <= len(seq) <= 5:
                    return seq

        # 2단계(보조): 키캡 외곽선 없이 글자 컨투어만 직접 잡히는 경우
        best_sequence = []
        best_avg_score = 0.0
        for mode_flag in (cv2.THRESH_BINARY_INV, cv2.THRESH_BINARY):
            _, thresh = cv2.threshold(gray, 115, 255, mode_flag)
            cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            boxes = []
            for cnt in cnts:
                x, y, w, h = cv2.boundingRect(cnt)
                aspect = w / float(max(1, h))
                if 8 <= w <= rw * 0.16 and 10 <= h <= rh * 0.45 and 0.35 <= aspect <= 1.30:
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

    def detect_bullseye_target(self, hsv_play, px0, py0, total_px):
        """작아지고 움직이는 에임 과녁도 놓치지 않고 정밀 검출"""
        red_m = color_mask(hsv_play, "red")
        yellow_m = color_mask(hsv_play, "yellow")

        # 붉은 외곽 링과 노란 중심부를 하나의 과녁 원으로 결합 (작은 과녁 대응)
        combined = cv2.bitwise_or(red_m, yellow_m)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        closed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_center = None
        best_score = -1.0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            # 매우 작아진 과녁(24px 이상)부터 큰 과녁까지 모두 허용
            if not (24 <= area <= total_px * 0.22):
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            aspect = w / float(max(1, h))
            if not (0.65 <= aspect <= 1.45):
                continue

            sub_r = red_m[y:y + h, x:x + w]
            sub_y = yellow_m[y:y + h, x:x + w]
            r_px = int(np.count_nonzero(sub_r))
            y_px = int(np.count_nonzero(sub_y))

            # 붉은 테두리가 확실히 존재하는 원형 객체인지 확인 (작아졌을 때 노란 십자 픽셀이 1~2px로 줄어도 검출)
            if r_px >= 12:
                if y_px >= 2:
                    ys, xs = np.where(sub_y > 0)
                    cx = px0 + x + int(np.mean(xs))
                    cy = py0 + y + int(np.mean(ys))
                else:
                    cx = px0 + x + w // 2
                    cy = py0 + y + h // 2

                score = r_px + y_px * 3.0
                if score > best_score:
                    best_score = score
                    best_center = (cx, cy)

        return best_center

    def detect_tracking_bot(self, hsv_play, px0, py0, total_px):
        orange_m = color_mask(hsv_play, "orange")
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 15))
        merged = cv2.morphologyEx(orange_m, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_center = None
        best_area = 0.0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (120 <= area <= total_px * 0.25):
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            aspect = w / float(max(1, h))
            if not (0.55 <= aspect <= 1.55):
                continue

            sub_o = orange_m[y:y + h, x:x + w]
            if int(np.count_nonzero(sub_o)) < 60:
                continue

            if area > best_area:
                best_area = area
                best_center = (px0 + x + w // 2, py0 + y + h // 2)

        return best_center

    def analyze(self, frame, selected_mode="auto"):
        play_roi, (px0, py0, pw, ph) = crop_rel(frame, REGIONS["play_area"])
        hsv_play = cv2.cvtColor(play_roi, cv2.COLOR_BGR2HSV)
        total_px = max(1, play_roi.shape[0] * play_roi.shape[1])

        green_px = int(np.count_nonzero(color_mask(hsv_play, "green")))
        red_px = int(np.count_nonzero(color_mask(hsv_play, "red")))
        green_ratio = green_px / total_px
        red_ratio = red_px / total_px

        # 1) 10초 연타
        if selected_mode == "cps_spam":
            return "cps_spam", 0.99, (px0 + pw // 2, py0 + ph // 2), "10초 연타 모드"

        # 2) 초록불 반응
        if selected_mode in ("auto", "green_light"):
            if green_ratio >= 0.35:
                return "green_light", 0.98, (px0 + pw // 2, py0 + ph // 2), f"초록불 감지 ({green_ratio:.0%})"
            if selected_mode == "green_light":
                return "wait", 0.50, None, f"초록불 대기 중 (빨강 {red_ratio:.0%})"

        # 3) 스킬키 콤보 (마우스 클릭 없이 키보드 Q/W/E/R/A/S/D/F 입력 전용)
        if selected_mode in ("auto", "skill_combo"):
            keys = self.recognize_skill_keys(frame)
            if keys:
                return "skill_combo", 0.94, keys, f"스킬키 키보드 입력: {' -> '.join(keys)}"
            if selected_mode == "skill_combo":
                return "wait", 0.50, None, "스킬키(Q W E R A S D F) 대기 중"

        # 4) 색 헷갈림
        if selected_mode in ("auto", "color_confusion"):
            cc = self.detect_color_confusion(frame)
            if cc:
                cname, pt, sig = cc
                label_kr = CONFUSION_LABELS_KR.get(cname, cname)
                return "color_confusion", 0.95, (pt, sig), f"색 헷갈림 -> {label_kr} 클릭"
            if selected_mode == "color_confusion":
                return "wait", 0.50, None, "색 헷갈림 제시어 대기 중"

        # 5) 에임 과녁 (움직이고 작아지는 과녁 고속 1회 클릭)
        if selected_mode in ("auto", "target"):
            center = self.detect_bullseye_target(hsv_play, px0, py0, total_px)
            if center:
                return "target", 0.95, center, f"과녁 중심 ({center[0]}, {center[1]})"
            if selected_mode == "target":
                return "wait", 0.50, None, "에임 과녁 탐색 중"

        # 6) 트래킹
        if selected_mode in ("auto", "tracking"):
            t_center = self.detect_tracking_bot(hsv_play, px0, py0, total_px)
            if t_center:
                return "tracking", 0.94, t_center, f"트래킹 물체 추적 ({t_center[0]}, {t_center[1]})"
            if selected_mode == "tracking":
                return "wait", 0.50, None, "트래킹 물체 탐색 중"

        return "idle", 0.0, None, "활성 미니게임 대기 중"


class AutoController:
    def __init__(self):
        self.mouse = mouse.Controller()
        self.kb = keyboard.Controller()
        self.last_action_time = 0.0
        self.last_skill_sig = ""
        self.last_skill_time = 0.0
        self.last_target_pos = None
        self.last_target_time = 0.0
        self.last_confusion_sig = ""
        self.last_confusion_time = 0.0

    def reset(self):
        self.last_action_time = 0.0
        self.last_skill_sig = ""
        self.last_skill_time = 0.0
        self.last_target_pos = None
        self.last_target_time = 0.0
        self.last_confusion_sig = ""
        self.last_confusion_time = 0.0

    def clear_target_lock(self):
        self.last_target_pos = None

    def clear_skill_lock(self):
        self.last_skill_sig = ""

    def clear_confusion_lock(self):
        self.last_confusion_sig = ""

    def _move_cursor(self, abs_x, abs_y):
        try:
            ctypes.windll.user32.SetCursorPos(int(abs_x), int(abs_y))
        except Exception:
            self.mouse.position = (int(abs_x), int(abs_y))

    def _fast_left_click(self, abs_x, abs_y):
        """커서 이동 직후 Windows 저수준 마우스 이벤트로 즉시 좌클릭"""
        self._move_cursor(abs_x, abs_y)
        try:
            ctypes.windll.user32.mouse_event(0x0002, 0, 0, 0, 0)  # LEFTDOWN
            time.sleep(0.004)
            ctypes.windll.user32.mouse_event(0x0004, 0, 0, 0, 0)  # LEFTUP
        except Exception:
            self.mouse.click(mouse.Button.left, 1)

    def _tap_key(self, key_char):
        """마우스 조작 없이 키보드만 순서대로 입력"""
        k = key_char.upper()
        if k not in VK_SCANCODES:
            return
        try:
            send_scancode_key(k)
        except Exception:
            ch = k.lower()
            self.kb.press(ch)
            time.sleep(0.014)
            self.kb.release(ch)

    def execute(self, game_type, payload, mon_offset):
        now = time.monotonic()
        ox, oy = mon_offset

        if game_type == "green_light":
            if now - self.last_action_time >= 0.35:
                self._fast_left_click(ox + payload[0], oy + payload[1])
                self.last_action_time = now

        elif game_type == "target":
            tx, ty = payload
            # 움직이는 과녁 추적 지원: 같은 위치(14px 이내)에 머물러 있을 때만 짧은 중복 클릭 방지(0.14초)
            if self.last_target_pos is not None:
                dist = math.hypot(tx - self.last_target_pos[0], ty - self.last_target_pos[1])
                if dist < 14.0 and (now - self.last_target_time) < 0.14:
                    return

            self._fast_left_click(ox + tx, oy + ty)
            self.last_target_pos = (tx, ty)
            self.last_target_time = now

        elif game_type == "tracking":
            # 클릭 없이 목표 물체를 60FPS로 실시간 추종
            self._move_cursor(ox + payload[0], oy + payload[1])

        elif game_type == "skill_combo":
            # 스킬키는 절대 마우스를 클릭하지 않고 키보드 키(Q/W/E/R/A/S/D/F)만 순서대로 입력
            sig = "".join(payload)
            if sig == self.last_skill_sig and (now - self.last_skill_time) < 0.55:
                return
            for k in payload:
                self._tap_key(k)
                time.sleep(0.020)
            self.last_skill_sig = sig
            self.last_skill_time = now

        elif game_type == "color_confusion":
            (cx, cy), sig = payload
            if sig == self.last_confusion_sig and (now - self.last_confusion_time) < 0.45:
                return
            self._fast_left_click(ox + cx, oy + cy)
            self.last_confusion_sig = sig
            self.last_confusion_time = now

        elif game_type == "cps_spam":
            if now - self.last_action_time >= 0.012:
                self._fast_left_click(ox + payload[0], oy + payload[1])
                self.last_action_time = now


class App:
    MODES = [
        ("자동 판별 (전체 6종)", "auto"),
        ("1. 초록불 반응", "green_light"),
        ("2. 에임 과녁", "target"),
        ("3. 트래킹", "tracking"),
        ("4. 스킬키", "skill_combo"),
        ("5. 색 헷갈림", "color_confusion"),
        ("6. 10초 연타", "cps_spam"),
    ]

    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("760x560")

        self.analyzer = GameAnalyzer()
        self.controller = AutoController()
        self.running = False
        self.auto_enabled = False
        self.stop_event = threading.Event()
        self.ui_queue = queue.Queue()
        self.mode_var = tk.StringVar(value="auto")
        self.last_f7_time = 0.0

        self._build_ui()
        self._start_hotkey()
        self._pump_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def _build_ui(self):
        main = ttk.Frame(self.root, padding=14)
        main.pack(fill="both", expand=True)

        ttk.Label(main, text=APP_TITLE, font=("맑은 고딕", 16, "bold")).pack(anchor="w")
        ttk.Label(main, text="F7: 자동 플레이 켜기 / 끄기   |   F8: 즉시 긴급 정지", font=("맑은 고딕", 9)).pack(anchor="w", pady=(2, 10))

        mode_frame = ttk.LabelFrame(main, text="실행 모드 선택 (자동 판별 또는 개별 게임 고정)", padding=8)
        mode_frame.pack(fill="x", pady=(0, 10))
        for idx, (label, val) in enumerate(self.MODES):
            rb = ttk.Radiobutton(mode_frame, text=label, value=val, variable=self.mode_var)
            rb.grid(row=idx // 4, column=idx % 4, sticky="w", padx=8, pady=3)

        btn_row = ttk.Frame(main)
        btn_row.pack(fill="x", pady=(0, 10))
        self.start_btn = ttk.Button(btn_row, text="화면 분석 시작", command=self.start_capture)
        self.start_btn.pack(side="left", padx=(0, 6))
        self.stop_btn = ttk.Button(btn_row, text="분석 중지", command=self.stop_capture, state="disabled")
        self.stop_btn.pack(side="left", padx=6)
        self.auto_btn = ttk.Button(btn_row, text="자동 플레이 켜기 (F7)", command=self.toggle_auto)
        self.auto_btn.pack(side="left", padx=6)
        ttk.Button(btn_row, text="긴급 정지 (F8)", command=self.emergency_stop).pack(side="left", padx=6)

        self.status_var = tk.StringVar(value="상태: 대기 중 (게임 창에서 F7을 누르면 바로 시작)")
        ttk.Label(main, textvariable=self.status_var, font=("맑은 고딕", 10, "bold")).pack(anchor="w", pady=2)
        self.detect_var = tk.StringVar(value="감지 결과: 대기 중")
        ttk.Label(main, textvariable=self.detect_var, font=("맑은 고딕", 11, "bold"), foreground="#0b57d0").pack(anchor="w", pady=(2, 8))

        self.logbox = tk.Text(main, height=16, state="disabled", font=("Consolas", 9))
        self.logbox.pack(fill="both", expand=True)
        self.log("준비 완료. 게임 창에서 F7 키를 누르면 자동 플레이가 켜지고, 다시 누르면 꺼집니다.")

    def log(self, msg):
        self.ui_queue.put(("log", f"[{time.strftime('%H:%M:%S')}] {msg}"))

    def _pump_ui(self):
        try:
            while True:
                kind, val = self.ui_queue.get_nowait()
                if kind == "log":
                    self.logbox.configure(state="normal")
                    self.logbox.insert("end", val + "\\n")
                    self.logbox.see("end")
                    self.logbox.configure(state="disabled")
                elif kind == "status":
                    self.status_var.set(val)
                elif kind == "detect":
                    self.detect_var.set(val)
        except queue.Empty:
            pass
        if self.root.winfo_exists():
            self.root.after(60, self._pump_ui)

    def _start_hotkey(self):
        def on_press(key):
            if key == keyboard.Key.f7:
                now = time.monotonic()
                if now - self.last_f7_time >= 0.25:
                    self.last_f7_time = now
                    self.root.after(0, self.toggle_auto)
            elif key == keyboard.Key.f8:
                self.root.after(0, self.emergency_stop)

        listener = keyboard.Listener(on_press=on_press)
        listener.daemon = True
        listener.start()

    def start_capture(self):
        if self.running:
            return
        self.running = True
        self.stop_event.clear()
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.status_var.set("상태: 화면 분석 실행 중")
        self.log("화면 캡처 및 실시간 분석 시작")
        threading.Thread(target=self._loop, daemon=True).start()

    def stop_capture(self):
        self.running = False
        self.auto_enabled = False
        self.stop_event.set()
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.auto_btn.configure(text="자동 플레이 켜기 (F7)")
        self.status_var.set("상태: 중지됨")
        self.log("화면 분석 중지")

    def toggle_auto(self):
        if not self.auto_enabled:
            if not self.running:
                self.start_capture()
            self.auto_enabled = True
            self.controller.reset()
            self.auto_btn.configure(text="자동 플레이 끄기 (F7)")
            self.status_var.set("상태: 실행 중 · 자동 플레이 ON (F7로 끄기)")
            self.log("[F7] 자동 플레이 켜짐")
        else:
            self.auto_enabled = False
            self.controller.reset()
            self.auto_btn.configure(text="자동 플레이 켜기 (F7)")
            self.status_var.set("상태: 실행 중 · 자동 플레이 OFF (F7로 켜기)")
            self.log("[F7] 자동 플레이 꺼짐")

    def emergency_stop(self):
        self.auto_enabled = False
        self.controller.reset()
        self.auto_btn.configure(text="자동 플레이 켜기 (F7)")
        self.status_var.set("상태: F8 긴급 정지됨")
        self.log("[F8] 긴급 정지 발동!")

    def _loop(self):
        try:
            with mss.mss() as sct:
                mon = sct.monitors[1]
                offset = (mon["left"], mon["top"])
                while self.running and not self.stop_event.is_set():
                    t0 = time.monotonic()
                    raw = np.array(sct.grab(mon))
                    frame = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)

                    mode = self.mode_var.get()
                    game_type, conf, payload, detail = self.analyzer.analyze(frame, mode)
                    self.ui_queue.put(("detect", f"감지: {game_type} ({conf:.2f}) | {detail}"))

                    if game_type != "target":
                        self.controller.clear_target_lock()
                    if game_type != "skill_combo":
                        self.controller.clear_skill_lock()
                    if game_type != "color_confusion":
                        self.controller.clear_confusion_lock()

                    if self.auto_enabled and payload is not None:
                        self.controller.execute(game_type, payload, offset)

                    elapsed = time.monotonic() - t0
                    wait = max(0.0, (1.0 / 60.0) - elapsed)
                    if wait > 0:
                        self.stop_event.wait(wait)
        except Exception as exc:
            self.log(f"오류 발생: {exc}\\n{traceback.format_exc()}")
            self.root.after(0, self.stop_capture)

    def on_close(self):
        self.running = False
        self.stop_event.set()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
'''

# 파이썬 문법 오류 0% 검증
ast.parse(main_py)

out_dir = Path("/mnt/data/gg_island_final")
out_dir.mkdir(parents=True, exist_ok=True)
wf_dir = out_dir / ".github" / "workflows"
wf_dir.mkdir(parents=True, exist_ok=True)

(out_dir / "main.py").write_text(main_py, encoding="utf-8")
(out_dir / "requirements.txt").write_text(
    "opencv-python-headless\nnumpy\nmss\npynput\npyinstaller\n", encoding="utf-8"
)
(wf_dir / "build-windows-exe.yml").write_text(
    """name: Build GG Island AI EXE

on:
  push:
    branches: [ "main" ]
  workflow_dispatch:

jobs:
  build:
    runs-on: windows-latest

    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'

      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt

      - name: Build EXE
        run: |
          pyinstaller --noconfirm --onefile --windowed --name "GGIslandAI" main.py

      - name: Upload EXE artifact
        uses: actions/upload-artifact@v4
        with:
          name: GGIslandAI-Windows
          path: dist/GGIslandAI.exe
""",
    encoding="utf-8",
)

zip_path = Path("/mnt/data/GG-Island-AI-6Games-Final.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in out_dir.rglob("*"):
        if p.is_file():
            zf.write(p, p.relative_to(out_dir))

print("Syntax OK & ZIP created:", zip_path)
