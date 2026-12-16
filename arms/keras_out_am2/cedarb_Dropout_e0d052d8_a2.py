import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/e0d052d8185fa2aad0655154c7c81ac9f6c6cab2.p', 'rb'))
for key in data:
    if isinstance(data[key], np.ndarray):
        if data[key].size == 1:
            data[key] = data[key].item()
        else:
            data[key] = data[key].tolist()
tensorflow.keras.layers.Dropout(**data)