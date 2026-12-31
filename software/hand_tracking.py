import cv2
import mediapipe as mp
import mediapipe.python.solutions.hands as mp_hands
import mediapipe.python.solutions.drawing_utils as drawing
import mediapipe.python.solutions.drawing_styles as drawing_styles
import numpy as np
from joint_angle_calc import calculate_angle

def calculate_finger_curl(joint_angles):
    if None in joint_angles.values():
        return None

    total_flexion = 0
    for angle in joint_angles.values():
        total_flexion += 180 - angle

    return round(total_flexion, 1)

#Initialize Hands model
hands = mp_hands.Hands(
    static_image_mode=False,    #Set to False for processing video frames 
    max_num_hands=1,    #Max number of hands to detect
    min_detection_confidence=0.5,   #Minimum confidence threshold for hand detection 
    min_tracking_confidence=0.5    #Minimum confidence threshold for hand tracking
)

#Open camera
camera = cv2.VideoCapture(0)

finger_joints = {
    "Index":{
        "MCP": [0, 5, 6],
        "PIP": [5, 6, 7],
        "DIP": [6, 7, 8]
    },
    "Middle":{
        "MCP": [0, 9, 10],
        "PIP": [9, 10, 11],
        "DIP": [10, 11, 12]
    }, 
    "Ring":{
        "MCP": [0, 13, 14],
        "PIP": [13, 14, 15],
        "DIP": [14, 15, 16]
    },
    "Pinky":{
        "MCP": [0, 17, 18],
        "PIP": [17, 18, 19],
        "DIP": [18, 19, 20]
    },
    "Thumb":{
        "CMC": [0, 1, 2],
        "MCP": [1, 2, 3],
        "IP": [2, 3, 4]
    }
}

while camera.isOpened():
    success, frame = camera.read()  #Read a frame from camera

    #If frame is not available, print this and break
    if not success:
        print("Camera Frame not available")
        break

    frame = cv2.flip(frame, 1) #Inverts camera frame
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  #Converts frame from BGR to RGB
    hands_detected = hands.process(rgb_frame)

    #If hands are deteched, draw landmarks and connections on frame
    if hands_detected.multi_hand_landmarks:
        for hand_landmarks in hands_detected.multi_hand_landmarks:
            landmarks = []
            for landmark_id, landmark in enumerate(hand_landmarks.landmark):
                landmarks.append([landmark.x, landmark.y, landmark.z])

            if hands_detected.multi_hand_world_landmarks:
                world_landmarks = hands_detected.multi_hand_world_landmarks[0]
                
                world_points = []
                for landmark in world_landmarks.landmark:
                    world_points.append([landmark.x, landmark.y, landmark.z])

                finger_angles = {}
                for finger, joints in finger_joints.items():
                    finger_angles[finger] = {}
                    for joint, (a,b,c) in joints.items():
                        finger_angles[finger][joint] = calculate_angle(
                            world_points[a],
                            world_points[b],
                            world_points[c]
                        )

                finger_flexion = {}
                thumb_joints = {
                    "MCP": finger_angles["Thumb"]["MCP"],
                    "IP": finger_angles["Thumb"]["IP"]
                }
                for finger, joints in finger_angles.items():
                    if finger != "Thumb":
                        finger_flexion[finger] = calculate_finger_curl(joints)
                thumb_flexion = calculate_finger_curl(thumb_joints)
                print(finger_flexion)
                print("Thumb Flexion:", thumb_flexion)

                thumb_to_pinky = np.linalg.norm(np.array(world_points[4]) -np.array(world_points[17]))
                print("Thumb Distance:", round(thumb_to_pinky * 100, 1))
            
            drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                drawing_styles.get_default_hand_landmarks_style(),
                drawing_styles.get_default_hand_connections_style(),
            )

    #Display frame with annotations
    cv2.imshow("Robotic Hand Camera", frame)

    #Exit loop if 'q' key is pressed
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()