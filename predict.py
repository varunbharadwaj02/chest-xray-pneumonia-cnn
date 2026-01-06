import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt

model = tf.keras.models.load_model("model/pneumonia_vgg16.h5")

img_path = "data/test/PNEUMONIA/person100_bacteria_475.jpeg"  # change image

img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)[0][0]

label = "PNEUMONIA" if prediction > 0.5 else "NORMAL"

plt.imshow(img)
plt.title(f"Prediction: {label}")
plt.axis("off")
plt.show()
