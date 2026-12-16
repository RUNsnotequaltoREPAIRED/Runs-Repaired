import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/79a3f69c1b073df0a16bdb47eb1b07c4e24cffaf.p', 'rb'))
for key in data:
    if isinstance(data[key], np.ndarray):
        data[key] = data[key].item()
tensorflow.keras.layers.Dropout(**data)