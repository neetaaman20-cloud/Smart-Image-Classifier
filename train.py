
import tensorflow as tf
from model import create_model

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

x_train = x_train / 255.0
x_test = x_test / 255.0

model = create_model()
model.fit(x_train, y_train, epochs=5)


model.save("image_classifier_model.h5")