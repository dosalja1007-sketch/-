# -*- coding: utf-8 -*-
"""GG Island AI - 6종 반응속도 테스트 미니게임 자동화 프로그램"""

import ctypes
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

# Windows 고DPI 배율 보정 (클릭 좌표 밀림 방지)
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

APP_TITLE = "GG Island AI - 6종 미니게임 자동화"

# 1920x1080 기준 상대 좌표 [x_ratio, y_ratio, w_ratio, h_ratio]
REGIONS = {
    "play_area": (0.260, 0.370, 0.480, 0.410),   # 과녁 / 트래킹 / 초록불 / 연타 영역
    "skill_area": (0.330, 0.500, 0.340, 0.160),  # 스킬키 박스 영역
    "word_area": (0.380, 0.400, 0.240, 0.120),   # 색 헷갈림 상단 제시어 영역
    "choice_area": (0.270, 0.550, 0.460, 0.180), # 색 헷갈림 하단 버튼 영역
}

# 7x7 픽셀 비트맵 폰트 (Q, W, E, R, A, S, D, F)
KEY_TEMPLATES = {
    "Q": [
        "0111110",
        "1100011",
        "1100011",
        "1100011",
        "1101011",
        "1100110",
        "0111101",
    ],
    "W": [
        "1100011",
        "1100011",
        "1101011",
        "1101011",
        "1111111",
        "1110111",
        "1100011",
    ],
    "E": [
        "1111111",
        "1100000",
        "1100000",
        "1111110",
        "1100000",
        "1100000",
        "1111111",
    ],
    "R": [
        "1111110",
        "1100011",
        "1100011",
        "1111110",
        "1101100",
        "1100110",
        "1100011",
    ],
    "A": [
        "0011100",
        "0110110",
        "1100011",
        "1111111",
        "1100011",
        "1100011",
        "1100011",
    ],
    "S": [
        "0111111",
        "1100000",
        "1100000",
        "0111110",
        "0000011",
        "0000011",
        "1111110",
    ],
    "D": [
        "1111100",
        "1100110",
        "1100011",
        "1100011",
        "1100011",
        "1100110",
        "1111100",
    ],
    "F": [
        "1111111",
        "1100000",
        "1100000",
        "1111110",
        "1100000",
        "1100000",
        "1100000",
    ],
}

COLOR_RANGES_HSV = {
    "red": [((0, 120, 100), (10, 255, 255)), ((165, 120, 100), (180, 255, 255))],
    "green": [((40, 100, 90), (85, 255, 255))],
    "blue": [((95, 110, 90), (135, 255, 255))],
    "yellow": [((18, 120, 120), (35, 255, 255))],
    "purple": [((136, 90, 90), (164, 255, 255))],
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
        for ch, rows in KEY_TEMPLATES.items():
            arr = np.array([[255 if c == "1" else 0 for c in row] for row in rows], dtype=np.uint8)
            self.templates[ch] = cv2.resize(arr, (21, 21), interpolation=cv2.INTER_NEAREST)

    def recognize_skill_keys(self, frame):
        roi, _ = crop_rel(frame, REGIONS["skill_area"])
        if roi.size == 0:
            return []
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 110, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        boxes = []
        rh, rw = roi.shape[:2]
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if 10 <= w <= rw * 0.25 and 12 <= h <= rh * 0.65 and 0.35 <= (w / float(h)) <= 1.45:
                boxes.append((x, y, w, h))

        if len(boxes) < 2 or len(boxes) > 6:
            return []

        boxes.sort(key=lambda b: b[0])
        detected = []
        for x, y, w, h in boxes:
            glyph = cv2.resize(thresh[y:y + h, x:x + w], (21, 21), interpolation=cv2.INTER_AREA)
            best_ch, best_score = None, -1.0
            for ch, tmpl in self.templates.items():
                res = cv2.matchTemplate(glyph, tmpl, cv2.TM_CCOEFF_NORMED)
                score = float(res[0][0])
                if score > best_score:
                    best_score = score
                    best_ch = ch
            if best_ch and best_score >= 0.45:
                detected.append(best_ch)
        return detected if 2 <= len(detected) <= 5 else []

    def detect_color_confusion(self, frame):
        word_roi, _ = crop_rel(frame, REGIONS["word_area"])
        choice_roi, (cx0, cy0, _, _) = crop_rel(frame, REGIONS["choice_area"])
        if word_roi.size == 0 or choice_roi.size == 0:
            return None

        hsv_word = cv2.cvtColor(word_roi, cv2.COLOR_BGR2HSV)
        best_color, best_pixels = None, 40
        for cname in COLOR_RANGES_HSV:
            cnt = int(np.count_nonzero(color_mask(hsv_word, cname)))
            if cnt > best_pixels:
                best_pixels = cnt
                best_color = cname

        if not best_color:
            return None

        hsv_choice = cv2.cvtColor(choice_roi, cv2.COLOR_BGR2HSV)
        target_mask = color_mask(hsv_choice, best_color)
        contours, _ = cv2.findContours(target_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < 80:
            return None
        x, y, w, h = cv2.boundingRect(largest)
        return best_color, (cx0 + x + w // 2, cy0 + y + h // 2)

    def analyze(self, frame, selected_mode="auto"):
        play_roi, (px0, py0, pw, ph) = crop_rel(frame, REGIONS["play_area"])
        hsv_play = cv2.cvtColor(play_roi, cv2.COLOR_BGR2HSV)
        total_px = max(1, play_roi.shape[0] * play_roi.shape[1])

        green_px = int(np.count_nonzero(color_mask(hsv_play, "green")))
        red_px = int(np.count_nonzero(color_mask(hsv_play, "red")))
        green_ratio = green_px / total_px
        red_ratio = red_px / total_px

        if selected_mode == "cps_spam":
            return "cps_spam", 0.99, (px0 + pw // 2, py0 + ph // 2), "10초 연타 모드"

        if selected_mode in ("auto", "green_light"):
            if green_ratio >= 0.35:
                return "green_light", 0.98, (px0 + pw // 2, py0 + ph // 2), f"초록불 감지 ({green_ratio:.0%})"
            if selected_mode == "green_light":
                return "wait", 0.50, None, f"초록불 대기 중 (빨강 {red_ratio:.0%})"

        if selected_mode in ("auto", "skill_combo"):
            keys = self.recognize_skill_keys(frame)
            if keys:
                return "skill_combo", 0.92, keys, f"스킬키: {' -> '.join(keys)}"

        if selected_mode in ("auto", "color_confusion"):
            cc = self.detect_color_confusion(frame)
            if cc:
                cname, pt = cc
                return "color_confusion", 0.90, pt, f"색 헷갈림({cname}) 클릭"

        if selected_mode in ("auto", "target", "tracking"):
            target_mask = cv2.bitwise_or(color_mask(hsv_play, "red"), color_mask(hsv_play, "yellow"))
            contours, _ = cv2.findContours(target_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            valid = [c for c in contours if 60 <= cv2.contourArea(c) <= total_px * 0.25]
            if valid:
                largest = max(valid, key=cv2.contourArea)
                x, y, w, h = cv2.boundingRect(largest)
                center = (px0 + x + w // 2, py0 + y + h // 2)
                mode_out = "tracking" if selected_mode == "tracking" else "target"
                return mode_out, 0.88, center, f"표적 좌표 ({center[0]}, {center[1]})"

        return "idle", 0.0, None, "활성 미니게임 대기 중"


class AutoController:
    def __init__(self):
        self.mouse = mouse.Controller()
        self.kb = keyboard.Controller()
        self.last_action_time = 0.0
        self.last_skill_sig = ""
        self.last_skill_time = 0.0

    def reset(self):
        self.last_action_time = 0.0
        self.last_skill_sig = ""
        self.last_skill_time = 0.0

    def execute(self, game_type, payload, mon_offset):
        now = time.monotonic()
        ox, oy = mon_offset

        if game_type == "green_light":
            if now - self.last_action_time >= 0.35:
                self.mouse.position = (ox + payload[0], oy + payload[1])
                self.mouse.click(mouse.Button.left, 1)
                self.last_action_time = now

        elif game_type == "target":
            if now - self.last_action_time >= 0.055:
                self.mouse.position = (ox + payload[0], oy + payload[1])
                self.mouse.click(mouse.Button.left, 1)
                self.last_action_time = now

        elif game_type == "tracking":
            self.mouse.position = (ox + payload[0], oy + payload[1])

        elif game_type == "skill_combo":
            sig = "".join(payload)
            if sig != self.last_skill_sig or (now - self.last_skill_time) >= 0.45:
                for k in payload:
                    ch = k.lower()
                    self.kb.press(ch)
                    time.sleep(0.015)
                    self.kb.release(ch)
                    time.sleep(0.020)
                self.last_skill_sig = sig
                self.last_skill_time = now

        elif game_type == "color_confusion":
            if now - self.last_action_time >= 0.28:
                self.mouse.position = (ox + payload[0], oy + payload[1])
                self.mouse.click(mouse.Button.left, 1)
                self.last_action_time = now

        elif game_type == "cps_spam":
            if now - self.last_action_time >= 0.012:
                self.mouse.position = (ox + payload[0], oy + payload[1])
                self.mouse.click(mouse.Button.left, 1)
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

        self._build_ui()
        self._start_hotkey()
        self._pump_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def _build_ui(self):
        main = ttk.Frame(self.root, padding=14)
        main.pack(fill="both", expand=True)

        ttk.Label(main, text=APP_TITLE, font=("맑은 고딕", 16, "bold")).pack(anchor="w")
        ttk.Label(main, text="F7: 자동 플레이 켜기/끄기   |   F8: 즉시 긴급 정지", font=("맑은 고딕", 9)).pack(anchor="w", pady=(2, 10))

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

        self.status_var = tk.StringVar(value="상태: 대기 중")
        ttk.Label(main, textvariable=self.status_var, font=("맑은 고딕", 10, "bold")).pack(anchor="w", pady=2)
        self.detect_var = tk.StringVar(value="감지 결과: 대기 중")
        ttk.Label(main, textvariable=self.detect_var, font=("맑은 고딕", 11, "bold"), foreground="#0b57d0").pack(anchor="w", pady=(2, 8))

        self.logbox = tk.Text(main, height=16, state="disabled", font=("Consolas", 9))
        self.logbox.pack(fill="both", expand=True)
        self.log("준비 완료. '화면 분석 시작'을 누른 뒤 게임을 실행하세요.")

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

    def _start_hotkey(self):
        def on_press(key):
            if key == keyboard.Key.f7:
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
        if not self.running:
            self.start_capture()
        self.auto_enabled = not self.auto_enabled
        self.controller.reset()
        if self.auto_enabled:
            self.auto_btn.configure(text="자동 플레이 끄기 (F7)")
            self.status_var.set("상태: 실행 중 · 자동 입력 ON")
            self.log("자동 입력 활성화 (F8 누르면 즉시 정지)")
        else:
            self.auto_btn.configure(text="자동 플레이 켜기 (F7)")
            self.status_var.set("상태: 실행 중 · 자동 입력 OFF")
            self.log("자동 입력 비활성화")

    def emergency_stop(self):
        self.auto_enabled = False
        self.auto_btn.configure(text="자동 플레이 켜기 (F7)")
        self.status_var.set("상태: F8 긴급 정지됨")
        self.log("긴급 정지 발동!")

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

                    if self.auto_enabled and payload is not None:
                        self.controller.execute(game_type, payload, offset)

                    elapsed = time.monotonic() - t0
                    wait = max(0.0, (1.0 / 60.0) - elapsed)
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
