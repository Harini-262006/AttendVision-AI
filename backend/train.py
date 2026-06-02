import cv2
import numpy as np
import os

recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
ids = []

names = {}
current_id = 0

for file in os.listdir("dataset"):

    path = f"dataset/{file}"

    img = cv2.imread(path, 0)

    name = file.split('.')[0]

    if name not in names:
        names[name] = current_id
        current_id += 1

    faces.append(img)
ids.append(names[name])

recognizer.train(faces, np.array(ids))

os.makedirs("trainer", exist_ok=True)

recognizer.save("trainer/trainer.yml")

np.save("trainer/names.npy", names)

print("Training Completed")