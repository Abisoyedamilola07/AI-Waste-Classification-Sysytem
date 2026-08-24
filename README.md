<img width="954" height="2560" alt="WhatsApp Image 2026-08-19 at 10 33 57 AM" src="https://github.com/user-attachments/assets/c7e5d6bc-9870-4f91-a2ed-2160dca067db" />
<img width="720" height="1640" alt="homepage" src="https://github.com/user-attachments/assets/822037c7-c144-4a03-b5a2-09c51a31e5a6" />
## AI-Driven Waste Classification System ♻️

An intelligent image classification system built using Deep Learning and Transfer Learning to automatically categorize waste materials into specific recycling classes (Cardboard, Glass, and Plastic). This project serves as a foundational prototype for automated waste-sorting infrastructure and sustainable technology solutions.

🚀 What It Is Meant To Do
Efficient waste management is a global challenge. Manual sorting is labor-intensive, costly, and prone to error. This project provides an automated computer vision solution designed to:

Accurately identify waste categories from images.

Generalize well to unseen, real-world data to prevent misclassification.

Be lightweight and portable, allowing it to be converted into a TensorFlow Lite (.tflite) model for deployment on edge devices like mobile smartphones or Raspberry Pi-powered smart bins.

🛠️ Tech Stack
The project leverages industry-standard Python libraries and frameworks for deep learning and data processing:

Programming Language: Python

Deep Learning Framework: TensorFlow & Keras

Data Processing & Augmentation: NumPy, Split-Folders, Keras ImageDataGenerator

Visualization: Matplotlib

Model Deployment Format: TensorFlow Lite (.tflite)

📐 Methodology
The development followed a rigorous machine learning pipeline:

Data Acquisition & Filtering: A filtered subset derived from standard waste datasets was curated, isolating three specific target classes: cardboard, glass, and plastic.

Data Splitting: Using a reproducible directory partition script, the dataset was split into:

Training Set (70%): Used for learning the features.

Validation Set (15%): Used for tuning and monitoring model performance during training.

Test Set (15%): Reserved exclusively for final, unbiased evaluation.

Data Augmentation: To improve model robustness and prevent overfitting, real-time data augmentation (rotations, zooms, width/height shifts, and horizontal flips) was applied exclusively to the training set. The validation and test sets were only rescaled (1./255) for fair evaluation.

Model Architecture (Transfer Learning): Leveraged a pre-trained convolutional base (MobileNetV2) trained on ImageNet for efficient feature extraction, combined with a custom classification head (GlobalAveragePooling2D and a Dense softmax layer for 3 classes).

Model Optimization: Trained using the Adam optimizer and categorical_crossentropy loss function over multiple epochs, tracking accuracy and loss metrics to halt training upon plateauing.

Deployment Preparation: The final .h5 model was converted into an optimized .tflite format for edge device deployment.

📊 Results and Evaluation
The model underwent extensive evaluation on unseen testing data to measure its real-world viability.

Training & Validation Performance: The model exhibited steady convergence, with training loss sharply decreasing and accuracy scaling up.

Final Test Accuracy: 88.57%

Final Test Loss: 0.2868

Key Takeaway: The test accuracy perfectly mirrors the validation performance, proving that the model successfully avoided overfitting and generalizes exceptionally well to brand-new, unseen waste images.

📂 Project Structure
Plaintext
├── filtered_trash_data/      # Preprocessed source images grouped by class
├── waste_data/               # Split dataset (train, val, test)
│   ├── train/
│   ├── val/
│   └── test/
├── my_final_waste_classifier.h5 # Fully trained Keras model
├── waste_classifier_model.tflite # Lightweight model for mobile/edge
└── README.md
💻 How to Run Inference Locally
If you want to test the saved model on a local image file on your computer, use the following code snippet:

Python
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import matplotlib.pyplot as plt

# 1. Load the saved model
model_path = 'my_final_waste_classifier.h5'
loaded_model = tf.keras.models.load_model(model_path)
print("Model loaded successfully!")

# 2. Configuration
IMG_SIZE = (224, 224)
class_names = ['cardboard', 'glass', 'plastic'] 

# 3. Prediction Function
def predict_local_image(image_path, model, class_names):
    img = image.load_img(image_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    
    predictions = model.predict(img_array)
    predicted_class_index = np.argmax(predictions, axis=1)[0]
    confidence = np.max(predictions)
    predicted_class = class_names[predicted_class_index]
    
    return predicted_class, confidence, img

# 4. Execute Test (Replace with your image path)
local_image_path = 'path/to/your/image.jpg' 
predicted_class, confidence, original_image = predict_local_image(local_image_path, loaded_model, class_names)

# Display Result
plt.imshow(original_image)
plt.axis('off')
plt.title(f"Prediction: {predicted_class} (Confidence: {confidence:.2f})")
plt.show()

print(f"Prediction: {predicted_class} | Confidence: {confidence * 100:.2f}%")
🔮 Future Enhancements
Expanding the classification classes to include metal, paper, and organic waste.

Building a full-fledged Android application UI wrapping the .tflite model.

Integrating the model with a Raspberry Pi camera module and servo motors for a physical sorting prototype.
