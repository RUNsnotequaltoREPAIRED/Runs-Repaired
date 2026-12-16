import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a727588b70557da699d3d7f1c333ee32c82e75db.p', 'rb'))
data = {k: (np.asarray(v).item() if isinstance(v, (list, tuple, np.ndarray)) and np.asarray(v).size == 1 else v) for k, v in data.items()}
tensorflow.keras.layers.SpatialDropout1D(**data)