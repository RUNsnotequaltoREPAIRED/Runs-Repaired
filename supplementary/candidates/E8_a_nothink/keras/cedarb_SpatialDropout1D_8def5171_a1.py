import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/8def51717971e4f9db84fd64c936ce79ccbf9967.p', 'rb'))
data = {k: (float(v) if isinstance(v, np.ndarray) and v.size == 1 else v) for k, v in data.items()}
tensorflow.keras.layers.SpatialDropout1D(**data)