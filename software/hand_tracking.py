import cv2
import mediapipe as mp
import mediapipe.python.solutions.hands as mp_hands

#Initialize Hands model
hands = mp_hands.Hands(
    static_image_mode=False,    #Set to False for processing video frames 
    max_num_hands=1,    #Max number of hands to detect
    min_detection_confidence=0.5,   #Minimum confidence threshold for hand detection 
    min_tracking_confidence=0.5    #Minimum confidence threshold for hand tracking
)

#Open camera
camera = cv2.VideoCapture(0)

while camera.isOpened():
    success, frame = camera.read()  #Read a frame from camera

    #If frame is not available, print this and break
    if not success:
        print("Camera Frame not available")
        break

    frame = cv2.flip(frame, 1) #Inverts camera frame
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  #Converts frame from BGR to RGB
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        print("Hand Detected!")

    cv2.imshow("Robotic Hand Camera", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()