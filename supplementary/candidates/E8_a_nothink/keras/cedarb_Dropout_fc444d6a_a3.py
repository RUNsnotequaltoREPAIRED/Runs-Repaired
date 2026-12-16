import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/fc444d6a68eacb25890327f43ad81f61334d3e23.p', 'rb'))
data = {k: (v.item() if isinstance(v, np.ndarray) and v.ndim == 0 and v.dtype == object is False else v) for k, v in data.items()}
tensorflow.keras.layers.Dropout(**data)