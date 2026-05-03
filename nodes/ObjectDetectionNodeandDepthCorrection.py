#!/usr/bin/env python3
import rospy
import torch
import cv2
import numpy as np
from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs.msg import Image
from ultralytics import YOLO
from perception.msg import Landmark
import matplotlib.pyplot as plt
from collections import defaultdict

# === Polynomial Correction Model ===
def poly5_model(x):
    p = [-0.01021, 0.1487, -0.7616, 1.812, -0.3078, 0.5863]
    return np.polyval(p, x)

# === Filter Config ===
CUTOFF_FREQ = 0.2
DT_THRESHOLD = 1.0

# === Camera Intrinsics ===
fx = 349.815
fy = 349.815
cx = 337.6375
cy = 173.51825

# === Global State ===
bridge = CvBridge()
filtered_z = {}
filtering_active = {}
last_timestamps = {}
landmark_data = defaultdict(lambda: {'time': [], 'x': [], 'y': [], 'z': [], 'raw_z': [], 'filt_z': []})
seen_landmarks = set()

latest_rgb = None
latest_depth = None

# Load YOLOv8 model
torch.cuda.set_device(0)
device = torch.device("cuda")
model = YOLO("/home/amr/auv_archive/Jetson_september24/catkin_ws_v2/catkin_ws/src/pub_sub/scripts/best.pt").to(device)

labels = ['gate', 'path marker', 'badge', 'gun', 'box', 'hand', 'barrel', 'note',
          'phone', 'bottle', 'gman', 'bootlegger', 'axe', 'dollar', 'beer']

# === Filtering Helpers ===
def compute_alpha(dt):
    fs = 1.0 / dt
    return (2 * np.pi * CUTOFF_FREQ) / (2 * np.pi * CUTOFF_FREQ + fs)

def update_filter_state(ID, timestamp):
    if ID not in last_timestamps:
        # No previous timestamp — first data for this ID
        filtering_active[ID] = False
        return None, filtering_active[ID]  # No filtering, but accept data
    
    dt = timestamp - last_timestamps[ID]
    
    rospy.loginfo(f"[{ID}] dt = {dt:.4f} seconds")  # <-- print dt here
    if dt <= 0:
        rospy.logwarn(f"[{ID}] Non-increasing timestamp. Skipping.")
        return None, False  # Skip invalid timestamp
    
    if dt < DT_THRESHOLD:
        alpha = compute_alpha(dt)
        filtering_active[ID] = True
        return alpha, True  # Filter active, return alpha
    else:
        rospy.loginfo(f"[{ID}] dt too large ({dt:.2f}s), passing unfiltered")
        filtering_active[ID] = False
        return None, False  # Filter inactive, pass raw data



def apply_filter(ID, raw_z, alpha):
    if ID not in filtered_z:
        return raw_z
    return alpha * raw_z + (1 - alpha) * filtered_z[ID]

def store_landmark(ID, timestamp, x, y, raw_z, filt_z, rectified_z):
    landmark_data[ID]['time'].append(timestamp)
    landmark_data[ID]['raw_z'].append(raw_z)
    landmark_data[ID]['filt_z'].append(filt_z)  
    landmark_data[ID]['z'].append(rectified_z)
    landmark_data[ID]['x'].append(x)
    landmark_data[ID]['y'].append(y)


# === Callbacks ===
def rgb_callback(msg):
    global latest_rgb
    try:
        cv_image = bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        if cv_image.shape[2] == 4:
            # Assume RGBA and convert to BGR
            latest_rgb = cv2.cvtColor(cv_image, cv2.COLOR_RGBA2RGB)
        elif cv_image.shape[2] == 3:
            latest_rgb = cv_image
        else:
            rospy.logwarn(f"Unexpected channel count: {cv_image.shape[2]}")
            return
    except CvBridgeError as e:
        rospy.logerr(f"RGB Conversion Error: {e}")


def depth_callback(msg):
    global latest_depth
    try:
        latest_depth = bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        process_detections()
    except CvBridgeError as e:
        rospy.logerr(f"Depth Conversion Error: {e}")

# === Detection Processing ===


# === Callbacks ===
def rgb_callback(msg):
    global latest_rgb
    try:
        cv_image = bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        if cv_image.shape[2] == 4:
            # Convert RGBA to RGB
            latest_rgb = cv2.cvtColor(cv_image, cv2.COLOR_RGBA2RGB)
        elif cv_image.shape[2] == 3:
            # Already in RGB/BGR format
            latest_rgb = cv_image
        else:
            rospy.logwarn(f"Unexpected channel count: {cv_image.shape[2]}")
            return
    except CvBridgeError as e:
        rospy.logerr(f"RGB Conversion Error: {e}")

def depth_callback(msg):
    global latest_depth
    try:
        latest_depth = bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        process_detections()
    except CvBridgeError as e:
        rospy.logerr(f"Depth Conversion Error: {e}")

# === Detection Processing ===
def process_detections():
    if latest_rgb is None or latest_depth is None:
        return

    results = model.predict(source=latest_rgb, show=True, conf=0.6)
    boxes = results[0].boxes

    if boxes is None or boxes.data.size(0) == 0:
        return

    # Loop over all detected boxes
    for box in boxes.data:
        x1, y1, x2, y2 = map(int, box[:4].tolist())
        conf = float(box[4].item())
        cls_id = int(box[5].item())
        label = labels[cls_id]

        u = (x1 + x2) // 2
        v = (y1 + y2) // 2

        if u < 0 or v < 0 or v >= latest_depth.shape[0] or u >= latest_depth.shape[1]:
            continue

        raw_z = float(latest_depth[v, u])
        if np.isnan(raw_z) or raw_z <= 0:
            rospy.logwarn(f"Invalid depth at ({u},{v}) = {raw_z}")
            continue

        timestamp = rospy.Time.now().to_sec()
        alpha, active = update_filter_state(label, timestamp)
        last_timestamps[label] = timestamp

        if active and alpha is not None:
            filt_z = apply_filter(label, raw_z, alpha)
        else:
            filt_z = raw_z

        filtered_z[label] = filt_z

        rectified_val = poly5_model(filt_z)

        X = (u - cx) * rectified_val / fx
        Y = (v - cy) * rectified_val / fy

        store_landmark(label, timestamp, X, Y, raw_z, filt_z, rectified_val)

        landmark_msg = Landmark()
        landmark_msg.ID = label
        landmark_msg.x = rectified_val
        landmark_msg.y = Y
        landmark_msg.z = X
        landmark_pub.publish(landmark_msg)

# === Plotting on Shutdown ===
def plot_data():
    for ID, data in landmark_data.items():
        fig, axs = plt.subplots(3, 1, figsize=(10, 10))
        fig.suptitle(f"Landmark ID: {ID}")

        axs[0].plot(data['time'], data['x'], 'r.')
        axs[0].set_title("X over Time")

        axs[1].plot(data['time'], data['y'], 'g.')
        axs[1].set_title("Y over Time")

        axs[2].scatter(data['time'], data['raw_z'], color='b', label="Raw z", s=10)
        axs[2].scatter(data['time'], data['filt_z'], color='m', label="Filtered z", s=10)
        axs[2].scatter(data['time'], data['z'], color='k', label="Rectified z", s=10)

        axs[2].set_title("Z over Time")
        axs[2].legend()

        for ax in axs:
            ax.set_xlabel("Time [s]")
            ax.set_ylabel("Value")

        plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()

# === Main ===
if __name__ == "__main__":
    rospy.init_node("adaptive_yolo_depth_node", anonymous=True)
    rospy.Subscriber("/zed/zed_node/left/image_rect_color", Image, rgb_callback)
    rospy.Subscriber("/zed/zed_node/depth/depth_registered", Image, depth_callback)
    landmark_pub = rospy.Publisher("/landmark", Landmark, queue_size=10)
    rospy.on_shutdown(plot_data)
    rospy.loginfo("Adaptive Filtering YOLO + Depth Node Started.")
    rospy.spin()
