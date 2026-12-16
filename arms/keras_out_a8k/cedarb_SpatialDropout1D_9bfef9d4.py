import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/9bfef9d4e8cfd8580e712aaf71f54bc5b6f57c3c.p', 'rb'))
for key in list(data.keys()):
    val = data[key]
    if isinstance(val, np.ndarray):
        flat = np.ravel(val)
        if flat.size > 0:
            data[key] = flat[0].item()
tensorflow.keras.layers.SpatialDropout1D(**data)