import os
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.models import load_model

test_dir='chest_xray/test'
model_dir='pneumonia_model.keras'

test_dataset = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    label_mode='binary',
    image_size=(224, 224),
    batch_size=32,
    color_mode='grayscale',
    shuffle=False
)


loaded_model = tf.keras.models.load_model(model_dir)
test_loss, test_accuracy = loaded_model.evaluate(test_dataset)
print(f"\nTest Accuracy: {test_accuracy:.4f}")
print(f"Test Loss: {test_loss:.4f}")
