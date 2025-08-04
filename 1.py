from ultralytics import YOLO
import cv2
import tkinter as tk
from threading import Thread

root = tk.Tk()
root.title("Live Object Counts")
root.geometry("300x400")

labels = {}

def update_labels(class_names):
    for name, count in class_names.items():
        if name not in labels:
            lbl = tk.Label(root, text=f"{name}: {count}", font=("Helvetica", 14))
            lbl.pack(pady=2)
            labels[name] = lbl
        else:
            labels[name].config(text=f"{name}: {count}")

def video_loop():
    #model = YOLO('yolov8n.pt')
    model = YOLO('yolo11m.pt')  
    cap = cv2.VideoCapture(1)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)
        annotated_frame = results[0].plot()

        class_ids = results[0].boxes.cls.cpu().numpy().astype(int)
        class_names = {}
        for cid in class_ids:
            name = model.names[cid]
            class_names[name] = class_names.get(name, 0) + 1

        root.after(0, update_labels, class_names)

        cv2.imshow("Detection", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    root.quit()

thread = Thread(target=video_loop, daemon=True)
thread.start()

root.mainloop()
