import os
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping

train_directory_path = 'chest_xray/train'
val_dir = 'chest_xray/val'

train_dataset = tf.keras.utils.image_dataset_from_directory(
    train_directory_path,
    label_mode='binary',
    image_size=(224, 224),
    batch_size=32,
    color_mode='grayscale',
    shuffle=True
)

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    val_dir,
    label_mode='binary',
    image_size=(224, 224),
    batch_size=32,
    color_mode='grayscale',
    shuffle=False 
)

data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

model = models.Sequential([
    
    layers.Rescaling(1./255, input_shape=(224, 224, 1)),
    data_augmentation,
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.3),
    layers.Flatten(),
    layers.Dense(512, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid') 
])

optimizer = tf.keras.optimizers.Adam(learning_rate=0.0001)
model.compile(
    optimizer=optimizer,
    loss='binary_crossentropy', 
    metrics=['accuracy']
)

early_stopping_callback = EarlyStopping(
    monitor='val_loss',      # The metric to monitor
    patience=3,              # Number of epochs with no improvement after which training will be stopped
    verbose=1,               # To print messages when training is stopped
    restore_best_weights=True # Restores model weights from the epoch with the best value of the monitored metric.
)


EPOCHS = 10

history = model.fit(
    train_dataset,                  
    epochs=EPOCHS,
    validation_data=validation_dataset,
    callbacks=[early_stopping_callback] 
)

training_accuracy = history.history['accuracy']
validation_accuracy = history.history['val_accuracy']
training_loss = history.history['loss']
validation_loss = history.history['val_loss']


print("\n--- Final Results ---")
print(f"Final Training Accuracy: {training_accuracy[-1]:.4f}")
print(f"Final Validation Accuracy: {validation_accuracy[-1]:.4f}")
print(f"Final Training Loss: {training_loss[-1]:.4f}")
print(f"Final Validation Loss: {validation_loss[-1]:.4f}")


model_save_path = 'pneumonia_model.keras' 
model.save(model_save_path)