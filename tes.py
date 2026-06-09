import cv2

cap = cv2.VideoCapture("contoh_video3.mp4")
print("Is Opened:", cap.isOpened())

frame_count = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame_count += 1
print("Total frames:", frame_count)
cap.release()
