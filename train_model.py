import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import json

DATASET = "archive/Medicinal plant dataset"

datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train = datagen.flow_from_directory(
    DATASET,
    target_size=(224,224),
    batch_size=16,
    class_mode='categorical',
    subset='training'
)

val = datagen.flow_from_directory(
    DATASET,
    target_size=(224,224),
    batch_size=16,
    class_mode='categorical',
    subset='validation'
)

model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32,(3,3),activation='relu',input_shape=(224,224,3)),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64,(3,3),activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128,activation='relu'),
    tf.keras.layers.Dense(train.num_classes,activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(train, validation_data=val, epochs=5)

model.save("models/plant_model.h5")

# 🔥 SAVE REAL CLASS NAMES
with open("models/class_names.json", "w") as f:
    json.dump(train.class_indices, f)
