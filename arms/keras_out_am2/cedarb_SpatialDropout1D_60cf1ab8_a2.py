import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/60cf1ab8664b7da32a66f9853a6a558dbd20fe6f.p', 'rb'))
for key in data:
    if isinstance(data[key], np.ndarray):
        data[key] = float(data[key].flat[0])
    elif hasattr(data[key], 'item'):
        data[key] = float(data[key].item())
tensorflow.keras.layers.SpatialDropout1D(**data)