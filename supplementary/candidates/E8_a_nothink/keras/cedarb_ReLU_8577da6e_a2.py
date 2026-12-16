import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ReLU/8577da6e4348321975a02be92cccee7c84e6e9e0.p', 'rb'))

for key, value in list(data.items()):
    if isinstance(value, np.ndarray):
        if value.size == 1:
            data[key] = value.item()
        else:
            data[key] = value.ravel().tolist()

tensorflow.keras.layers.ReLU(**data)