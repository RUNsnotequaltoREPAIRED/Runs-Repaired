import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/f9f39328d027e57ac44b0ffb37e1d87945c00d2e.p', 'rb'))
data = {k: (v.item() if isinstance(v, np.ndarray) and v.ndim == 0 else float(v) if isinstance(v, (np.ndarray, list)) and np.size(v) == 1 else v) for k, v in data.items()}
tensorflow.keras.layers.SpatialDropout3D(**data)