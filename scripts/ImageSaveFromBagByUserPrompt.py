import rosbag
import cv2
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
import os
import threading
import queue

bag_file = "/.bag"
image_topic = "/zed/zed_node/left_raw/image_raw_color"
output_dir = ""
prompt_interval = 0.4  # seconds of ROS bag time

os.makedirs(output_dir, exist_ok=True)
bridge = CvBridge()
last_prompt_time = None
image_count = 0

# Queue for passing images to the prompt thread
image_queue = queue.Queue()
stop_flag = threading.Event()

def prompt_worker():
    global image_count
    while not stop_flag.is_set():
        try:
            item = image_queue.get(timeout=1)
        except queue.Empty:
            continue

        t_sec, cv_image = item

        cv2.imshow("Image", cv_image)
        print(f"\n[Time: {t_sec:.2f}s] Press 's' to save, any other key to skip...")

        key = cv2.waitKey(0) & 0xFF  # Wait for key press (blocking)

        if key == ord('s'):
            filename = os.path.join(output_dir, f"image_{image_count:04d}.png")
            cv2.imwrite(filename, cv_image)
            print(f"Saved: {filename}")
            image_count += 1
        else:
            print("Skipped.")

        cv2.destroyAllWindows()
        image_queue.task_done()

# Start prompt thread
thread = threading.Thread(target=prompt_worker)
thread.start()

print(f"Reading bag file: {bag_file}")
print(f"Looking for topic: {image_topic}")

with rosbag.Bag(bag_file, 'r') as bag:
    for topic, msg, t in bag.read_messages(topics=[image_topic]):
        current_time = t.to_sec()
        if last_prompt_time is None or current_time - last_prompt_time >= prompt_interval:
            try:
                cv_image = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
                image_queue.put((current_time, cv_image))
                last_prompt_time = current_time
            except Exception as e:
                print(f"Failed to convert image: {e}")

# Wait for remaining images to be handled
image_queue.join()
stop_flag.set()
thread.join()
