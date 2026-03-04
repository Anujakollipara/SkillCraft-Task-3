import os
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score
from sklearn.utils import shuffle

# ==============================
# SETTINGS
# ==============================

DATA_PATH = r"C:\Users\HP\OneDrive\Desktop\PetImages"
IMG_SIZE = 64
IMAGES_PER_CLASS = 1000

data = []
labels = []

print("Folders:", os.listdir(DATA_PATH))

for category in ["Cat", "Dog"]:
    
    folder_path = os.path.join(DATA_PATH, category)
    count = 0
    
    for img_name in os.listdir(folder_path):
        
        if count >= IMAGES_PER_CLASS:
            break
        
        img_path = os.path.join(folder_path, img_name)
        img = cv2.imread(img_path)
        
        if img is None:
            continue
        
        try:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            features = hog(
                gray,
                orientations=9,
                pixels_per_cell=(8,8),
                cells_per_block=(2,2)
            )

            data.append(features)

            if category == "Cat":
                labels.append(0)
            else:
                labels.append(1)

            count += 1
        
        except:
            continue

X = np.array(data)
y = np.array(labels)

print("Total samples:", len(y))
print("Label distribution:", np.unique(y, return_counts=True))

# 🔥 IMPORTANT: SHUFFLE BEFORE SPLIT
X, y = shuffle(X, y, random_state=42)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train distribution:", np.unique(y_train, return_counts=True))
print("Test distribution:", np.unique(y_test, return_counts=True))

# ==============================
# TRAIN SVM
# ==============================

model = make_pipeline(
    StandardScaler(),
    SVC(kernel='rbf')
)

print("Training SVM...")
model.fit(X_train, y_train)
print("Training Done!")

# ==============================
# EVALUATE
# ==============================

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# ==============================
# 6️⃣ PREDICT NEW IMAGE
# ==============================

def predict_image(image_path):
    
    img = cv2.imread(image_path)
    
    if img is None:
        print("Invalid image path")
        return
    
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8,8),
        cells_per_block=(2,2),
        block_norm='L2-Hys'
    )
    
    features = features.reshape(1, -1)
    
    prediction = model.predict(features)
    
    if prediction[0] == 0:
        print("Prediction: CAT 🐱")
    else:
        print("Prediction: DOG 🐶")

# Example usage:
# predict_image(r"C:\Users\HP\Desktop\test.jpg")
