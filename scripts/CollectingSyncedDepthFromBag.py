#!/usr/bin/env python3
import rosbag
import numpy as np
from cv_bridge import CvBridge

# Input bag path and output file
bag_path = ""
output_txt = "depth_extraction.txt"

# Topics
sonar_topic = "/sonar/depth"
depth_img_topic = "/zed/zed_node/depth/depth_registered"

# Init
bridge = CvBridge()
sonar_data = {}
depth_data = {}

# Read bag
print("Reading bag...")
with rosbag.Bag(bag_path, 'r') as bag:
    for topic, msg, t in bag.read_messages(topics=[sonar_topic, depth_img_topic]):
        ts = t.to_sec()

        if topic == sonar_topic:
            sonar_data[ts] = msg.data

        elif topic == depth_img_topic:
            try:
                cv_image = bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
                if cv_image.ndim == 2:
                    centroid_depth = float(cv_image[180, 320])  
                else:
                    centroid_depth = float(cv_image[180, 320, 0])  
                depth_data[ts] = centroid_depth
            except Exception as e:
                print(f"Failed to convert image at time {ts}: {e}")

# Match closest timestamps
print("Writing to file...")
with open(output_txt, 'w') as f:
    f.write("timestamp ping_depth centroid_depth\n")
    for ts in sorted(sonar_data.keys()):
        closest_depth_ts = min(depth_data.keys(), key=lambda x: abs(x - ts))
        f.write(f"{ts:.6f} {sonar_data[ts]:.4f} {depth_data[closest_depth_ts]:.4f}\n")

print(f"Done. Saved to {output_txt}")
