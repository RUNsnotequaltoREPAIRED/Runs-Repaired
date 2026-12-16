import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/0aeebc6229a3f93438439f8d5219fe2611174d70.p', 'rb'))
data = {k: (v.item() if isinstance(v, np.ndarray) else v) for k, v in data.items()}
tensorflow.keras.layers.SpatialDropout1D(**data)