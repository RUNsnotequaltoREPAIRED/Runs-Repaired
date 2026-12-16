import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/9bfef9d4e8cfd8580e712aaf71f54bc5b6f57c3c.p', 'rb'))
if 'rate' in data and isinstance(data['rate'], np.ndarray):
    data['rate'] = float(data['rate'].item())
tensorflow.keras.layers.SpatialDropout1D(**data)