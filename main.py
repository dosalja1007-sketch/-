# -*- coding: utf-8 -*-
"""GG Island AI - 6종 미니게임 자동화 (Q/A/D 구멍 구조 정밀 판독 포함 완성본)"""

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

# 픽셀 아트 대문자 9x9 템플릿 (Q, A, D 특징 강조)
KEY_TEMPLATES = {
    "Q": [
        "011111100",
        "110000110",
        "110000110",
        "110000110",
        "110011110",
        "110001110",
        "011111110",
        "000000111",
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
        "001101100",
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
        "110001110",
        "110000111",
        "110000111",
        "110000111",
        "110000111",
        "110000111",
        "110001110",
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

COLOR_RANGES_HSV = {
    "red": [((0, 95, 85), (9, 255, 255)), ((163, 95, 85), (180, 255, 255))],
    "orange": [((8, 120, 120), (22, 255, 255))],
    "yellow": [((14, 70, 120), (40, 255, 255))],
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
            self.templates[ch] = cv2.resize(arr, (27, 27), interpolation=cv2.INTER_NEAREST)

    def _classify_glyph(self, bin_patch):
        """템플릿 매칭 + Q/A/D/R 닫힌 구멍 구조 보정"""
        ys, xs = np.where(bin_patch > 0)
        if len(xs) < 8:
            return None, -1.0
        cropped = bin_patch[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        if cropped.shape[0] < 5 or cropped.shape[1] < 3:
            return None, -1.0

        glyph = cv2.resize(cropped, (27, 27), interpolation=cv2.INTER_AREA)
        _, glyph_bin = cv2.threshold(glyph, 127, 255, cv2.THRESH_BINARY)

        # 닫힌 구멍(hole) 검출 (Q, A, D, R은 내부에 닫힌 구멍이 있음)
        padded = cv2.copyMakeBorder(glyph_bin, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
        contours, hierarchy = cv2.findContours(padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        holes = []
        if hierarchy is not None:
            for idx, h_info in enumerate(hierarchy[0]):
                if h_info[3] != -1 and cv2.contourArea(contours[idx]) >= 6:
                    hx, hy, hw, hh = cv2.boundingRect(contours[idx])
                    holes.append((hx + hw * 0.5, hy + hh * 0.5, hw, hh))

        scores = {}
        for ch, tmpl in self.templates.items():
            sc = float(cv2.matchTemplate(glyph_bin, tmpl, cv2.TM_CCOEFF_NORMED)[0][0])
            scores[ch] = sc

        # 구멍이 1개 감지되면 Q / A / D / R 후보에 가산점 부여 및 기하학적 구분
        if len(holes) >= 1:
            # 가장 큰 구멍 기준
            hx, hy, hw, hh = max(holes, key=lambda item: item[2] * item[3])
            # 왼쪽 세로 기둥 픽셀 밀도(D, R은 왼쪽 기둥이 꽉 참 / Q, A는 왼쪽 상하단이 깎임)
            left_col_ratio = float(np.count_nonzero(glyph_bin[:, :5])) / (27.0 * 5.0)
            # 우측 하단 꼬리(Q는 우측 하단 끝 (20:, 20:)에 꼬리 픽셀이 돌출)
            br_tail = float(np.count_nonzero(glyph_bin[21:, 21:])) / 36.0
            # 하단 중앙 개방 여부(A는 하단 중앙이 비어 다리 두 개로 갈라짐)
            bottom_mid_open = float(np.count_nonzero(glyph_bin[20:, 10:17])) / (7.0 * 7.0)

            if bottom_mid_open < 0.18 and hy < 17.5:
                scores["A"] += 0.28
            elif br_tail > 0.25 and left_col_ratio < 0.65:
                scores["Q"] += 0.28
            elif left_col_ratio >= 0.58 and hh >= 10:
                scores["D"] += 0.28
            elif left_col_ratio >= 0.58 and hy < 15.0:
                scores["R"] += 0.22

        best_ch = max(scores, key=scores.get)
        return best_ch, scores[best_ch]

    def detect_glowing_skill_key(self, frame):
        """현재 노란색으로 빛나는 스킬키 박스 1개를 찾아 알파벳과 위치 시그니처 반환"""
        roi, _ = crop_rel(frame, REGIONS["skill_area"])
        if roi.size == 0:
            return None

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        rh, rw = gray.shape[:2]

        yellow_m = color_mask(hsv, "yellow")
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        closed = cv2.morphologyEx(yellow_m, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_box = None
        best_yellow_px = 30

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            aspect = w / float(max(1, h))
            if 22 <= w <= rw * 0.25 and 22 <= h <= rh * 0.70 and 0.65 <= aspect <= 1.45:
                y_px = int(np.count_nonzero(yellow_m[y:y + h, x:x + w]))
                if y_px > best_yellow_px:
                    best_yellow_px = y_px
                    best_box = (x, y, w, h)

        if best_box is None:
            return None

        x, y, w, h = best_box
        pad_x, pad_y = max(3, int(w * 0.19)), max(3, int(h * 0.19))
        inner_gray = gray[y + pad_y:y + h - pad_y, x + pad_x:x + w - pad_x]
        if inner_gray.size == 0:
            return None

        best_ch, best_score = None, -1.0
        # Otsu + 고정 임계값(110, 140)을 함께 시도해 Q/A/D의 얇은 획도 끊기지 않게 추출
        candidates = [
            cv2.threshold(inner_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1],
            cv2.threshold(inner_gray, 115, 255, cv2.THRESH_BINARY_INV)[1],
            cv2.threshold(inner_gray, 145, 255, cv2.THRESH_BINARY_INV)[1],
        ]
        for bin_img in candidates:
            ch, sc = self._classify_glyph(bin_img)
            if ch and sc > best_score:
                best_score = sc
                best_ch = ch

        if not best_ch or best_score < 0.30:
            return None

        slot_bucket = (x + w // 2) // 14
        sig = f"{best_ch}@{slot_bucket}"
        return best_ch, sig, best_score

    def detect_color_confusion(self, frame):
        word_roi, _ = crop_rel(frame, REGIONS["word_area"])
        choice_roi, (cx0, cy0, cw, ch) = crop_rel(frame, REGIONS["choice_area"])
        prog_roi, _ = crop_rel(frame, REGIONS["progress_area"])
        if word_roi.size == 0 or choice_roi.size == 0:
            return None

        hsv_word = cv2.cvtColor(word_roi, cv2.COLOR_BGR2HSV)
        best_color, best_pixels = None, 60
        for cname in ("red", "blue", "green", "yellow"):
            cnt = int(np.count_nonzero(color_mask(hsv_word, cname)))
            if cnt > best_pixels:
                best_pixels, best_color = cnt, cname
        if not best_color:
            return None

        active_mask = color_mask(hsv_word, best_color)
        ys, xs = np.where(active_mask > 0)
        word_geom = (int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())) if len(xs) else (0, 0, 0, 0)
        prog_sum = int(np.sum(prog_roi)) // 1000 if prog_roi.size else 0
        problem_sig = f"{best_color}:{word_geom}:{prog_sum}"

        hsv_choice = cv2.cvtColor(choice_roi, cv2.COLOR_BGR2HSV)
        contours, _ = cv2.findContours(color_mask(hsv_choice, best_color), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        click_pt = None
        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) >= 50:
                x, y, w, h = cv2.boundingRect(largest)
                click_pt = (cx0 + x + w // 2, cy0 + y + h // 2)
        if click_pt is None:
            slot = CONFUSION_SLOT_INDEX[best_color]
            click_pt = (int(cx0 + (cw / 4.0) * (slot + 0.5)), int(cy0 + ch * 0.45))
        return best_color, click_pt, problem_sig

    def detect_bullseye_target(self, hsv_play, px0, py0, total_px):
        red_m = color_mask(hsv_play, "red")
        yellow_m = color_mask(hsv_play, "yellow")
        closed = cv2.morphologyEx(
            cv2.bitwise_or(red_m, yellow_m),
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        )
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_center, best_score = None, -1.0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (18 <= area <= total_px * 0.22):
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if not (0.65 <= (w / float(max(1, h))) <= 1.45):
                continue
            sub_r = red_m[y:y + h, x:x + w]
            sub_y = yellow_m[y:y + h, x:x + w]
            r_px = int(np.count_nonzero(sub_r))
            y_px = int(np.count_nonzero(sub_y))

            if r_px >= 10:
                if y_px >= 1:
                    ys, xs = np.where(sub_y > 0)
                    cx = px0 + x + int(round(float(np.mean(xs))))
                    cy = py0 + y + int(round(float(np.mean(ys))))
                else:
                    cx = px0 + x + w // 2
                    cy = py0 + y + h // 2
                score = r_px + y_px * 4.0
                if score > best_score:
                    best_score = score
                    best_center = (cx, cy)

        return best_center

    def detect_tracking_bot(self, hsv_play, px0, py0, total_px):
        orange_m = color_mask(hsv_play, "orange")
        merged = cv2.morphologyEx(
            orange_m,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 15)),
        )
        contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_center, best_area = None, 0.0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (120 <= area <= total_px * 0.25):
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if not (0.55 <= (w / float(max(1, h))) <= 1.55):
                continue
            if int(np.count_nonzero(orange_m[y:y + h, x:x + w])) >= 60 and area > best_area:
                best_area, best_center = area, (px0 + x + w // 2, py0 + y + h // 2)
        return best_center

    def analyze(self, frame, selected_mode="auto"):
        play_roi, (px0, py0, pw, ph) = crop_rel(frame, REGIONS["play_area"])
        hsv_play = cv2.cvtColor(play_roi, cv2.COLOR_BGR2HSV)
        total_px = max(1, play_roi.shape[0] * play_roi.shape[1])
        green_ratio = int(np.count_nonzero(color_mask(hsv_play, "green"))) / total_px
        red_ratio = int(np.count_nonzero(color_mask(hsv_play, "red"))) / total_px

        if selected_mode == "cps_spam":
            return "cps_spam", 0.99, (px0 + pw // 2, py0 + ph // 2), "10초 연타 모드"

        if selected_mode in ("auto", "green_light"):
            if green_ratio >= 0.35:
                return "green_light", 0.98, (px0 + pw // 2, py0 + ph // 2), f"초록불 감지 ({green_ratio:.0%})"
            if selected_mode == "green_light":
                return "wait", 0.50, None, f"초록불 대기 중 (빨강 {red_ratio:.0%})"

        if selected_mode in ("auto", "skill_combo"):
            glow = self.detect_glowing_skill_key(frame)
            if glow:
                ch, sig, sc = glow
                return "skill_combo", sc, (ch, sig), f"노란빛 스킬키 감지: [{ch}]"
            if selected_mode == "skill_combo":
                return "wait", 0.50, None, "노란색으로 빛나는 스킬키 대기 중"

        if selected_mode in ("auto", "color_confusion"):
            cc = self.detect_color_confusion(frame)
            if cc:
                cname, pt, sig = cc
                return "color_confusion", 0.95, (pt, sig), f"색 헷갈림 -> {CONFUSION_LABELS_KR.get(cname, cname)} 클릭"
            if selected_mode == "color_confusion":
                return "wait", 0.50, None, "색 헷갈림 제시어 대기 중"

        if selected_mode in ("auto", "target"):
            center = self.detect_bullseye_target(hsv_play, px0, py0, total_px)
            if center:
                return "target", 0.96, center, f"과녁 정중앙 ({center[0]}, {center[1]})"
            if selected_mode == "target":
                return "wait", 0.50, None, "에임 과녁 탐색 중"

        if selected_mode in ("auto", "tracking"):
            t_center = self.detect_tracking_bot(hsv_play, px0, py0, total_px)
            if t_center:
                return "tracking", 0.94, t_center, f"트래킹 물체 추적 ({t_center[0]}, {t_center[1]})"
            if selected_mode == "tracking":
                return "wait", 0.50, None, "트래킹 물체 탐색 중"

        return "idle", 0.0, None, "활성 미니게임 대기 중"


class AutoController:
    def __init__(self):
        self.reset()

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
        ctypes.windll.user32.SetCursorPos(int(abs_x), int(abs_y))

    def _fast_left_click(self, abs_x, abs_y):
        self._move_cursor(abs_x, abs_y)
        ctypes.windll.user32.mouse_event(0x0002, 0, 0, 0, 0)
        time.sleep(0.001)
        ctypes.windll.user32.mouse_event(0x0004, 0, 0, 0, 0)

    def _tap_key(self, key_char):
        k = key_char.upper()
        if k in VK_SCANCODES:
            vk, scan = VK_SCANCODES[k]
            ctypes.windll.user32.keybd_event(vk, scan, 0, 0)
            time.sleep(0.012)
            ctypes.windll.user32.keybd_event(vk, scan, 0x0002, 0)

    def execute(self, game_type, payload, mon_offset):
        now = time.monotonic()
        ox, oy = mon_offset

        if game_type == "green_light":
            if now - self.last_action_time >= 0.35:
                self._fast_left_click(ox + payload[0], oy + payload[1])
                self.last_action_time = now

        elif game_type == "target":
            tx, ty = payload
            if self.last_target_pos is not None:
                if math.hypot(tx - self.last_target_pos[0], ty - self.last_target_pos[1]) < 18.0 and (now - self.last_target_time) < 0.25:
                    return
            self._fast_left_click(ox + tx, oy + ty)
            self.last_target_pos = (tx, ty)
            self.last_target_time = now

        elif game_type == "tracking":
            self._move_cursor(ox + payload[0], oy + payload[1])

        elif game_type == "skill_combo":
            ch, sig = payload
            if sig == self.last_skill_sig and (now - self.last_skill_time) < 0.40:
                return
            self._tap_key(ch)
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
        self._poll_hotkeys()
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
                    self.logbox.insert("end", val + "\n")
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

    def _poll_hotkeys(self):
        try:
            if ctypes.windll.user32.GetAsyncKeyState(VK_F7) & 0x8000:
                now = time.monotonic()
                if now - self.last_f7_time >= 0.30:
                    self.last_f7_time = now
                    self.toggle_auto()
            if ctypes.windll.user32.GetAsyncKeyState(VK_F8) & 0x8000:
                self.emergency_stop()
        except Exception:
            pass
        if self.root.winfo_exists():
            self.root.after(30, self._poll_hotkeys)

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
        if self.auto_enabled:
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
                    wait = max(0.0, (1.0 / 120.0) - elapsed)
                    if wait > 0:
                        self.stop_event.wait(wait)
        except Exception as exc:
            self.log(f"오류 발생: {exc}\n{traceback.format_exc()}")
            self.root.after(0, self.stop_capture)

    def on_close(self):
        self.running = False
        self.stop_event.set()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
