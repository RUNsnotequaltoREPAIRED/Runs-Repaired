import pickle
import numpy as np
import tensorflow

with open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/51b2d752a783cea41ec7fe9be92fe33f76d3d972.p', 'rb') as f:
    data = pickle.load(f)

if isinstance(data, dict):
    data = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in data.items()}
elif isinstance(data, (list, tuple)):
    data = [v.item() if isinstance(v, np.generic) else v for v in data]

if isinstance(data, dict):
    tensorflow.keras.backend.manual_variable_initialization(**data)
else:
    tensorflow.keras.backend.manual_variable_initialization(*data)