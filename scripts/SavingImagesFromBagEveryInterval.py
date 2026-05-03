#!/usr/bin/env python3
import os
import cv2
import rosbag
from cv_bridge import CvBridge

# ---------------- CONFIGURATION ----------------
bag_path = ""
topic1 = "/zed/zed_node/right/image_rect_color"
topic2 = "/zed/zed_node/left/image_raw_color"
output_dir_topic1 = ""
output_dir_topic2 = ""
time_interval = 0.2  # in seconds
# ------------------------------------------------

def create_folder(folder):
    if not os.path.exists(folder):
        os.makedirs(folder)

def save_image(cv_img, folder, timestamp):
    filename = os.path.join(folder, f"{timestamp:.6f}.jpg")
    cv2.imwrite(filename, cv_img)

def extract_images():
    bridge = CvBridge()
    bag = rosbag.Bag(bag_path, 'r')

    create_folder(output_dir_topic1)
    create_folder(output_dir_topic2)

    last_saved_time_topic1 = None
    last_saved_time_topic2 = None

    for topic, msg, t in bag.read_messages(topics=[topic1, topic2]):
        try:
            timestamp = msg.header.stamp.to_sec()

            if topic == topic1:
                if last_saved_time_topic1 is None or (timestamp - last_saved_time_topic1) >= time_interval:
                    cv_img = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
                    save_image(cv_img, output_dir_topic1, timestamp)
                    last_saved_time_topic1 = timestamp

            elif topic == topic2:
                if last_saved_time_topic2 is None or (timestamp - last_saved_time_topic2) >= time_interval:
                    cv_img = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
                    save_image(cv_img, output_dir_topic2, timestamp)
                    last_saved_time_topic2 = timestamp

        except Exception as e:
            print(f"Error converting image: {e}")

    bag.close()
    print("Finished extracting images every 200ms.")

if __name__ == "__main__":
    extract_images()
