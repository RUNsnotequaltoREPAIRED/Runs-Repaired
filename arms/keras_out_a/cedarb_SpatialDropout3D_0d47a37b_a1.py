import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/0d47a37b2cd950ab3d99c790ec9ef7fbcdf37ec7.p', 'rb'))
for k in list(data.keys()):
    v = data[k]
    if isinstance(v, np.ndarray):
        data[k] = np.ravel(v)[0].item()
tensorflow.keras.layers.SpatialDropout3D(**data)