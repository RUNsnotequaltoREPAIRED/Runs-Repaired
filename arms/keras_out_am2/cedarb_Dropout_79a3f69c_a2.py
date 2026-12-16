import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/79a3f69c1b073df0a16bdb47eb1b07c4e24cffaf.p', 'rb'))
for key in list(data.keys()):
    if isinstance(data[key], np.ndarray):
        if data[key].size == 1:
            data[key] = data[key].item()
        else:
            data[key] = data[key].tolist()
tensorflow.keras.layers.Dropout(**data)