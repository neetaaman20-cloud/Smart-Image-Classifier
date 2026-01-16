import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model("image_classifier_model.h5")

(_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_test = x_test / 255.0

prediction = model.predict(x_test[:1])
print("Predicted Digit:", prediction.argmax())