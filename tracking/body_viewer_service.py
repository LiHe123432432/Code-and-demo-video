import rclpy
import cv2
import time
import os
import signal
import sys
import subprocess
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

SHARED_IMAGE_PATH =
IMAGE_LOCK_PATH =


class BodyTrackingImageService(Node):

    def __init__(self):
        super().__init__('body_tracking_image_service')
        self.bridge = CvBridge()

        self.current_frame = None
        self.last_image_time = time.time()
        self.frame_count = 0

        qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1
        )

        self.image_sub = self.create_subscription(
            Image,
            '/body/body_display',
            self.image_callback,
            qos_profile
        )

        self.get_logger().info('骨骼跟踪图像服务已启动（独立进程）')
        self.get_logger().info('订阅话题: /body/body_display')
        self.get_logger().info(f'共享图像文件: {SHARED_IMAGE_PATH}')

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

            ret, jpeg = cv2.imencode('.jpg', cv_image, [cv2.IMWRITE_JPEG_QUALITY, 85])

            if ret:
                temp_path = SHARED_IMAGE_PATH + ".tmp"
                with open(temp_path, 'wb') as f:
                    f.write(jpeg.tobytes())

                os.rename(temp_path, SHARED_IMAGE_PATH)

                self.frame_count += 1
                self.last_image_time = time.time()

                if self.frame_count % 100 == 0:
                    self.get_logger().info(f'已处理 {self.frame_count} 帧图像')

        except Exception as e:
            self.get_logger().error(f'图像处理错误: {str(e)}')


def cleanup(signum=None, frame=None):

    try:
        if os.path.exists(SHARED_IMAGE_PATH):
            os.remove(SHARED_IMAGE_PATH)
    except Exception as e:
        print(f"[服务] 删除共享文件失败: {e}")

    try:
        rclpy.shutdown()
    except:
        pass

    sys.exit(0)


def main():

    try:
        rclpy.init()
    except Exception as e:
        print(f"[错误] ROS2初始化失败: {e}")
        sys.exit(1)

    topic_found = False
    for i in range(30):
        try:
            result = subprocess.run(
                ['ros2', 'topic', 'list'],
                capture_output=True,
                text=True,
                timeout=2
            )
            if '/body/body_display' in result.stdout:
                topic_found = True
                break
        except:
            pass
        time.sleep(1)
        if (i + 1) % 5 == 0:
            print(f"[服务] 仍在等待话题... ({i+1}/30秒)")

    if not topic_found:
        print("[警告] 话题未出现，但继续启动服务（将在话题出现后自动订阅）")

    try:
        node = BodyTrackingImageService()
    except Exception as e:
        print(f"[错误] 节点创建失败: {e}")
        rclpy.shutdown()
        sys.exit(1)


    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("\n[服务] 用户中断")
    except Exception as e:
        print(f"\n[错误] 运行时错误: {e}")
    finally:
        cleanup()


if __name__ == '__main__':
    main()
