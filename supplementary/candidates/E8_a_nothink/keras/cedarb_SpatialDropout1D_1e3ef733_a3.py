import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/1e3ef7338dba8022cc828c18c2cf042ba3b94ddd.p', 'rb'))
for key, value in list(data.items()):
    if isinstance(value, np.ndarray):
        if value.size == 1:
            data[key] = value.item()
        else:
            data[key] = value.item() if value.ndim == 0 else value.reshape(-1)[0]
tensorflow.keras.layers.SpatialDropout1D(**data)