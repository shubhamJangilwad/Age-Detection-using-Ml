import os
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
import matplotlib.pyplot as plt

# Example plot 
plt.plot([1, 2, 3], [4, 5, 6])
plt.savefig('plot.png') 


# Machine Learning and Deep Learning Libraries
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

#  Dataset path
DATASET_DIR = r"C:\Users\GAURI IKHAR\OneDrive\Desktop\final\dataset\UTKface\UTKFace"
IMG_SIZE = 64
LIMIT = None 

#  Extract age from filename
def extract_age_from_filename(filename):
    try:
        age = int(filename.split('_')[0])
        if 0 <= age <= 100:
            return age
    except:
        return None
    return None

#  Load and preprocess data
def load_images_and_labels():
    X, y = [], []
    img_files = [f for f in os.listdir(DATASET_DIR) if f.endswith(".jpg")]
    np.random.shuffle(img_files)
    print(f"Total image files found: {len(img_files)}")

    if LIMIT:
        img_files = img_files[:LIMIT]

    for i, img_file in enumerate(img_files):
        age = extract_age_from_filename(img_file)
        if age is None:
            continue

        img_path = os.path.join(DATASET_DIR, img_file)
        try:
            img = cv2.imread(img_path)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = img.astype(np.float32) / 255.0  # Normalize pixels
            X.append(img)
            y.append(age / 100.0)  # Normalize age

            if i % 500 == 0:
                print(f"Processed {i} images...")

        except Exception as e:
            print(f"Error loading image {img_file}: {e}")
            continue

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

#  Load images
print("Loading images...")
X, y = load_images_and_labels()
print(f"Total images loaded: {len(X)}")

#  Data augmentation (horizontal flip)
if X.ndim == 4 and X.shape[3] == 3:
    X_flipped = np.flip(X, axis=2)
    y_flipped = y.copy()
    X = np.concatenate([X, X_flipped], axis=0)
    y = np.concatenate([y, y_flipped], axis=0)
    print(f"Augmented data: {X.shape[0]} samples")
else:
    print("Skipping augmentation due to image shape mismatch")

#  Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#  Build CNN model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Dropout(0.25),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.25),
    Dense(1)  # Output: normalized age
])

model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error', metrics=['mae'])
model.summary()

#  Early stopping
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

#  Train the model
print("Training model...")
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=50,
    batch_size=64,
    callbacks=[early_stop]
)

#  Save model
model.save("age_model_regression.h5")
print(" Model saved as age_model_regression.h5")

#  Plot training loss & MAE
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title("Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['mae'], label='Train MAE')
plt.plot(history.history['val_mae'], label='Val MAE')
plt.title("Mean Absolute Error")
plt.xlabel("Epoch")
plt.ylabel("MAE")
plt.legend()

plt.tight_layout()
plt.savefig("training_plot.png")
print("Training plot saved as training_plot.png")
plt.show()
