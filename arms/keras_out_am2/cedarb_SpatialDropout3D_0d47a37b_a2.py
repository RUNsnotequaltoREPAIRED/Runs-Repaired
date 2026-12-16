import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/0d47a37b2cd950ab3d99c790ec9ef7fbcdf37ec7.p', 'rb'))
for key in data:
    if isinstance(data[key], np.ndarray):
        data[key] = float(data[key].flat[0])
    elif hasattr(data[key], 'item'):
        try:
            data[key] = data[key].item()
        except ValueError:
            data[key] = float(np.asarray(data[key]).flat[0])
tensorflow.keras.layers.SpatialDropout3D(**data)