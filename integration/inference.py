import os
import sys
import cv2
import torch
import numpy as np
from torchvision import transforms
from convnext import convnext_base
from collections import deque
from datetime import datetime
import time
import json
import threading

EMOTION_FILE = "current_emotion.json"

EMOTION_LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

detection_service = None
service_lock = threading.Lock()


class EmotionStabilizer:

    def __init__(self,
                 window_size=5,
                 ema_alpha=0.3,
                 change_threshold=0.15,
                 min_interval=2.0,
                 stability_threshold=3):

        self.emotion_share_file = "current_emotion.txt"
        with open(self.emotion_share_file, 'w') as f:
            f.write("待检测")

        self.window_size = window_size
        self.emotion_history = deque(maxlen=window_size)

        self.ema_alpha = ema_alpha
        self.ema_emotion = None
        self.last_smoothed = None

        self.change_threshold = change_threshold
        self.last_stable_emotion = None
        self.last_update_time = None
        self.min_interval = min_interval

        self.stability_threshold = stability_threshold
        self.stability_counter = {}

        self.emotion_labels = EMOTION_LABELS

    def add_emotion(self, emotion_vector, timestamp=None):
        if timestamp is None:
            timestamp = datetime.now()

        emotion_vector = np.array(emotion_vector)

        if self.last_update_time is not None:
            elapsed = (timestamp - self.last_update_time).total_seconds()
            if elapsed < self.min_interval:
                return {
                    'raw': emotion_vector,
                    'smoothed': self.last_smoothed if self.last_smoothed is not None else emotion_vector,
                    'is_stable': False,
                    'dominant_emotion': self._get_dominant(
                        self.last_smoothed if self.last_smoothed is not None else emotion_vector),
                    'should_update': False,
                    'reason': f'检测间隔过短 ({elapsed:.1f}s < {self.min_interval}s)',
                    'stability_info': '检测间隔过短'
                }

        self.last_update_time = timestamp

        self.emotion_history.append({
            'vector': emotion_vector,
            'timestamp': timestamp
        })

        window_avg = self._window_average()

        if self.ema_emotion is None:
            self.ema_emotion = emotion_vector
        else:
            self.ema_emotion = (self.ema_alpha * emotion_vector +
                                (1 - self.ema_alpha) * self.ema_emotion)

        time_weighted = self._time_weighted_average()
        final_smoothed = (window_avg + self.ema_emotion + time_weighted) / 3
        self.last_smoothed = final_smoothed

        dominant = self._get_dominant(final_smoothed)
        is_stable, stability_info = self._check_stability(dominant)

        should_update = False
        reason = ""

        current_dominant = dominant

        if is_stable and (self.last_stable_emotion is None or (
                self.last_stable_emotion is not None and current_dominant != self.last_stable_emotion)):
            should_update = True
            reason = f"情绪达到稳定 ({stability_info})"
            self.last_stable_emotion = dominant

            try:
                with open(self.emotion_share_file, "w") as f:
                    f.write(current_dominant)
                print(f"更新主导情绪: {current_dominant}")
            except Exception as e:
                print(f"写入情绪文件失败: {e}")
        else:
            reason = f"情绪波动中 (稳定度: {stability_info})"

        return {
            'raw': emotion_vector,
            'smoothed': final_smoothed,
            'window_avg': window_avg,
            'ema': self.ema_emotion,
            'is_stable': is_stable,
            'dominant_emotion': dominant,
            'should_update': should_update,
            'reason': reason,
            'stability_info': stability_info,
        }

    def _window_average(self):
        if not self.emotion_history:
            return np.zeros(7)
        vectors = [item['vector'] for item in self.emotion_history]
        return np.mean(vectors, axis=0)

    def _time_weighted_average(self):
        if not self.emotion_history:
            return np.zeros(7)

        now = datetime.now()
        weighted_sum = np.zeros(7)
        weight_sum = 0

        for item in self.emotion_history:
            time_diff = (now - item['timestamp']).total_seconds()
            weight = np.exp(-time_diff / 10)
            weighted_sum += item['vector'] * weight
            weight_sum += weight

        return weighted_sum / weight_sum if weight_sum > 0 else np.zeros(7)

    def _get_dominant(self, emotion_vector):
        idx = np.argmax(emotion_vector)
        return self.emotion_labels[idx]

    def _check_stability(self, dominant_emotion):
        for emotion in self.emotion_labels:
            if emotion == dominant_emotion:
                self.stability_counter[emotion] = self.stability_counter.get(emotion, 0) + 1
            else:
                self.stability_counter[emotion] = 0

        count = self.stability_counter[dominant_emotion]
        is_stable = count >= self.stability_threshold

        info = f"{dominant_emotion}连续{count}次"
        return is_stable, info

    def reset(self):
        self.emotion_history.clear()
        self.ema_emotion = None
        self.last_stable_emotion = None
        self.last_update_time = None
        self.stability_counter.clear()


class EmotionAwareDialogueSystem:
    def __init__(self):
        self.stabilizer = EmotionStabilizer(
            window_size=5,
            ema_alpha=0.3,
            change_threshold=0.15,
            min_interval=2.0,
            stability_threshold=3
        )
        self.service_running = True

    def write_emotion_to_file(self, emotion_data):
        if not self.service_running:
            return

        try:
            with open(EMOTION_FILE, 'w') as f:
                json.dump(emotion_data, f)
        except Exception as e:
            print(f"写入情绪文件时出错: {e}")

    def stop_service(self):
        self.service_running = False


class EmotionDetectionService:

    def __init__(self):
        self.running = False
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.video_source = "/dev/video2"
        self.face_detection = True
        self.cap = None
        self.current_frame = None
        self.frame_lock = threading.Lock()
        self.detection_thread = None

        try:
            xml_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'frontalface', 'haarcascade_frontalface_default.xml')
            self.face_cascade = cv2.CascadeClassifier(xml_path)
        except Exception as e:
            print(f"人脸检测器加载失败: {str(e)}")
            self.face_detection = False

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        self.emotion_system = EmotionAwareDialogueSystem()

        self.init_model()

    def init_model(self):
        try:
            self.model = convnext_base(pretrained=False, num_classes=7)
            model_path = os.path.join(os.path.dirname(__file__), "BASE_MTL_RAFDB_model_best.pth")

            if not os.path.exists(model_path):
                raise FileNotFoundError(f"权重文件不存在: {model_path}")

            state_dict = torch.load(model_path, map_location=self.device)

            if 'state_dict' in state_dict:
                state_dict = state_dict['state_dict']

            new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}

            self.model.load_state_dict(new_state_dict)
            self.model.to(self.device)
            self.model.eval()

            return True
        except Exception as e:
            print(f"✗ 模型初始化失败: {str(e)}")
            return False

    def start(self):
        if self.running:
            return False

        if self.model is None:
            return False

        self.cap = cv2.VideoCapture(self.video_source)
        if not self.cap.isOpened():
            return False

        self.emotion_system.service_running = True
        self.running = True

        self.detection_thread = threading.Thread(target=self._detection_loop, daemon=True)
        self.detection_thread.start()

        return True

    def stop(self):

        self.emotion_system.stop_service()

        self.running = False

        if self.detection_thread and self.detection_thread.is_alive():
            self.detection_thread.join(timeout=3.0)
            if self.detection_thread.is_alive():
                print("⚠ 检测线程未在3秒内退出")
            else:
                print("✓ 检测线程已退出")

        if self.cap:
            self.cap.release()


        try:
            emotion_files = [EMOTION_FILE, self.emotion_system.stabilizer.emotion_share_file]
            for emotion_file in emotion_files:
                if os.path.exists(emotion_file):
                    os.remove(emotion_file)
        except Exception as e:
            print(f"⚠ 删除情绪文件失败: {str(e)}")

    def _detection_loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.1)
                continue

            frame = cv2.flip(frame, 1)
            processed_frame, emotion_vector = self._process_frame(frame)

            with self.frame_lock:
                self.current_frame = processed_frame.copy()

            if emotion_vector is not None:
                result = self.emotion_system.stabilizer.add_emotion(emotion_vector)

                if result['should_update']:
                    emotion_data = {
                        'dominant_emotion': result['dominant_emotion'],
                        'smoothed_values': result['smoothed'].tolist(),
                        'timestamp': time.time()
                    }
                    self.emotion_system.write_emotion_to_file(emotion_data)

            time.sleep(0.03)

    def _process_frame(self, frame):
        emotion_vector = None

        if self.face_detection and self.face_cascade:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100)
            )

            if len(faces) > 0:
                (x, y, w, h) = faces[0]
                face_roi = frame[y:y + h, x:x + w]

                input_tensor = self._preprocess_frame(face_roi)

                emotion_vector = self._get_emotion_vector(input_tensor)
                pred_label, pred_prob = self._inference(input_tensor)

                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                text = f"{pred_label}: {pred_prob:.1f}%"
                cv2.putText(frame, text, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            else:
                text = "No face detected"
                cv2.putText(frame, text, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        else:
            input_tensor = self._preprocess_frame(frame)
            emotion_vector = self._get_emotion_vector(input_tensor)
            pred_label, pred_prob = self._inference(input_tensor)

            text = f"{pred_label}: {pred_prob:.1f}%"
            cv2.putText(frame, text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        return frame, emotion_vector

    def _preprocess_frame(self, frame):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_tensor = self.transform(frame_rgb).unsqueeze(0)
        return frame_tensor.to(self.device)

    def _inference(self, input_tensor):
        with torch.no_grad():
            _, pred = self.model(input_tensor)
            prob = torch.softmax(pred, dim=1).cpu().numpy()[0]
            pred_class = np.argmax(prob)
            pred_label = EMOTION_LABELS[pred_class]
            pred_prob = prob[pred_class] * 100
        return pred_label, pred_prob

    def _get_emotion_vector(self, input_tensor):
        with torch.no_grad():
            _, pred = self.model(input_tensor)
            prob = torch.softmax(pred, dim=1).cpu().numpy()[0]
        return prob

    def get_frame(self):
        with self.frame_lock:
            if self.current_frame is not None:
                ret, jpeg = cv2.imencode('.jpg', self.current_frame)
                if ret:
                    return jpeg.tobytes()
        return None


def start_detection_service():
    global detection_service
    with service_lock:
        if detection_service is None:
            detection_service = EmotionDetectionService()
        return detection_service.start()


def stop_detection_service():
    global detection_service
    with service_lock:
        if detection_service:
            detection_service.stop()
            detection_service = None


def get_detection_service():
    global detection_service
    return detection_service


if __name__ == "__main__":
    service = EmotionDetectionService()

    if service.start():
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            service.stop()
    else:
        print("服务启动失败")
