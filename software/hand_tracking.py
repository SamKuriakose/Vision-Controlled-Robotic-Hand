import cv2
import mediapipe as mp
import mediapipe.python.solutions.hands as mp_hands
import mediapipe.python.solutions.drawing_utils as drawing
import mediapipe.python.solutions.drawing_styles as drawing_styles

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
    hands_detected = hands.process(rgb_frame)

    #If hands are deteched, draw landmarks and connections on frame
    if hands_detected.multi_hand_landmarks:
        for hand_landmarks in hands_detected.multi_hand_landmarks:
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