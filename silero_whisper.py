#!/usr/bin/env python3

### install requirements
# python3 -m venv ~/silero_whisper/.silero_whisper
# source ~/silero_whisper/.silero_whisper/bin/activate
# pip install -r requirements.txt
# and ros2   

### run
# source /opt/ros/humble/setup.bash
# source ~/silero_whisper/.silero_whisper/bin/activate
# python3 silero_whisper.py

### check
# ros2 topic echo /voice_keyword

### explain
'''
Silero VAD + OpenAI Whisper 기반 실시간 키워드 감지 스크립트

-- 동작 개요
- Silero VAD + Whisper 조합으로 마이크 음성을 실시간 감지하고, 키워드(start, stop, pick, place, move, rotate)를 찾아 ROS 2 토픽에 퍼블리시합니다.
- VAD가 음성 구간만 잘라 Whisper에 넘겨 번역/전사를 한 뒤, 결과 텍스트에서 키워드를 추출합니다.
- 키워드가 감지되면 대문자로 변환해 /voice_keywords 토픽(std_msgs/String)으로 발행합니다.

-- 주요 구성
- 상수: KEYWORDS, SIMILARITY_THRESHOLD, CHUNK, BUFFER_SECONDS, MIN_SEGMENT_SECONDS, MAX_SEGMENT_SECONDS 등으로 감지 기준과 버퍼링 길이를 설정합니다.
- 함수: normalize_text, extract_keywords: Whisper 출력에서 문장 부호 제거 및 유사도(SequenceMatcher) 기반 키워드 매칭.
- init_models: Silero VAD 모델과 Whisper 모델(large-v3)을 로드하고 FP16 사용 여부를 결정합니다.
- transcribe_segment: 잘라낸 음성 구간을 Whisper에 넣어 문자열로 변환.
- iter_speech_segments: VAD로 얻은 타임스탬프에 따라 음성 구간을 추출하고, 최대 길이를 MAX_SEGMENT_SECONDS로 제한.

-- 메인 루프: 
- PyAudio로 마이크 스트림 열기 → ROS 2 초기화(keyword_detector 노드, /voice_keywords 퍼블리셔 생성).
- 일정 길이만큼 샘플을 누적해 VAD 실행 → 음성 구간마다 Whisper 전사 + 키워드 추출.
- 키워드 발견 시 콘솔 출력 + ROS 2 토픽 퍼블리시.
'''


from __future__ import annotations

import re
import threading
import time
from difflib import SequenceMatcher
from typing import Iterable, List, Optional, Set

import numpy as np
import pyaudio
import rclpy
import torch
import whisper
from rclpy.node import Node
from silero_vad import get_speech_timestamps
from std_msgs.msg import String

KEYWORDS: List[str] = ["start", "stop", "pick", "place", "move", "rotate", "cut"]
SIMILARITY_THRESHOLD = 0.5  # 0.78
RATE = 16_000
CHUNK = 1024  # 약 64ms
BUFFER_SECONDS = 1.2
MIN_SEGMENT_SECONDS = 0.3
MAX_SEGMENT_SECONDS = 2.0

PUBLISHER_TOPIC = "/voice_keyword"


def normalize_text(text: str) -> str:
    return re.sub(r"[^a-z\s]", " ", text.lower())


def extract_keywords(text: str) -> List[str]:
    normalized = normalize_text(text)
    tokens = [tok for tok in normalized.split() if tok]
    found: Set[str] = set()

    for keyword in KEYWORDS:
        if keyword in tokens:
            found.add(keyword)

    if found:
        return sorted(found)

    best_matches: Set[str] = set()
    for token in tokens:
        for keyword in KEYWORDS:
            score = SequenceMatcher(None, token, keyword).ratio()
            # print(f"Keyword: {keyword}, Token: {token}, Score: {score}")
            if score >= SIMILARITY_THRESHOLD:
                best_matches.add(keyword)

    return sorted(best_matches)


def init_models():
    print("Loading Silero VAD model...")
    vad_model, _ = torch.hub.load("snakers4/silero-vad", "silero_vad", onnx=False)
    vad_model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading Whisper model on {device}...")
    whisper_model = whisper.load_model("large-v3", device=device)
    fp16 = device != "cpu"
    print("Models ready.")
    return vad_model, whisper_model, fp16


def transcribe_segment(
    model: whisper.Whisper,
    audio_segment: np.ndarray,
    *,
    fp16: bool,
) -> Optional[str]:
    if audio_segment.size == 0:
        return None

    with torch.no_grad():
        result = model.transcribe(
            audio_segment,
            language="en",
            fp16=fp16,
            temperature=0.0,
            condition_on_previous_text=False,
            compression_ratio_threshold=1.9,
            no_speech_threshold=0.3,
            logprob_threshold=-1.0,
        )

    text = (result.get("text") or "").strip()
    return text if text else None


def iter_speech_segments(audio_buffer: np.ndarray, vad_model) -> Iterable[np.ndarray]:
    audio_float32 = audio_buffer.astype(np.float32) / 32768.0
    tensor = torch.from_numpy(audio_float32)
    timestamps = get_speech_timestamps(
        tensor,
        vad_model,
        sampling_rate=RATE,
        min_speech_duration_ms=int(MIN_SEGMENT_SECONDS * 1000),
    )

    for ts in timestamps:
        start, end = ts["start"], ts["end"]
        if end <= start:
            continue
        max_samples = int(MAX_SEGMENT_SECONDS * RATE)
        if end - start > max_samples:
            end = start + max_samples
        segment = audio_float32[start:end]
        if segment.size == 0:
            continue
        yield segment


class SileroWhisperNode(Node):
    """Silero VAD + Whisper 기반 ROS2 키워드 감지 노드"""

    def __init__(self) -> None:
        super().__init__("voice_detector")
        self.get_logger().info("모델을 초기화합니다...")
        self.vad_model, self.whisper_model, self.fp16 = init_models()
        self.publisher = self.create_publisher(String, PUBLISHER_TOPIC, 10)

        self.audio = pyaudio.PyAudio()
        self.stream = self.audio.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=RATE,
            input=True,
            frames_per_buffer=CHUNK,
        )

        self.buffer = np.zeros(0, dtype=np.int16)
        self._running = True
        self._audio_thread = threading.Thread(target=self._audio_loop, daemon=True)
        self._audio_thread.start()
        self.get_logger().info("키워드 감지를 시작했습니다.")

    def destroy_node(self) -> bool:
        self._running = False
        if hasattr(self, "_audio_thread") and self._audio_thread.is_alive():
            self._audio_thread.join(timeout=2.0)

        if hasattr(self, "stream"):
            try:
                self.stream.stop_stream()
                self.stream.close()
            except Exception as exc:  # noqa: BLE001
                self.get_logger().warning(f"스트림 종료 중 오류: {exc}")
        if hasattr(self, "audio"):
            try:
                self.audio.terminate()
            except Exception as exc:  # noqa: BLE001
                self.get_logger().warning(f"PyAudio 종료 중 오류: {exc}")
        return super().destroy_node()

    def _audio_loop(self) -> None:
        while self._running:
            try:
                data = np.frombuffer(
                    self.stream.read(CHUNK, exception_on_overflow=False),
                    dtype=np.int16,
                )
                self.buffer = np.concatenate((self.buffer, data))
            except Exception as exc:  # noqa: BLE001
                self.get_logger().error(f"오디오 읽기 실패: {exc}")
                time.sleep(0.05)
                continue

            if self.buffer.size < RATE * BUFFER_SECONDS:
                continue

            detected_any = False
            for segment in iter_speech_segments(self.buffer, self.vad_model):
                text = transcribe_segment(self.whisper_model, segment, fp16=self.fp16)
                if not text:
                    continue

                self.get_logger().info(f"Transcribed: {text}")
                keywords = extract_keywords(text)
                if not keywords:
                    continue

                detected_any = True
                for kw in keywords:
                    keyword_upper = kw.upper()
                    self.get_logger().info(f"Detected keyword: {keyword_upper}")
                    self.publisher.publish(String(data=keyword_upper))

            if not detected_any:
                self.get_logger().debug("키워드 미감지")

            self.buffer = np.zeros(0, dtype=np.int16)


if __name__ == "__main__":
    rclpy.init()
    node = SileroWhisperNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("키워드 감지 노드를 종료합니다.")
    finally:
        node.destroy_node()
        rclpy.shutdown()
