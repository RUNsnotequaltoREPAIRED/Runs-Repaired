import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/7fb5985f23a2f3a665040c7ec888e4b418169c9c.p', 'rb'))
if 'rate' in data and isinstance(data['rate'], (np.ndarray, list)):
    data['rate'] = float(np.array(data['rate']).flat[0])
tensorflow.keras.layers.SpatialDropout1D(**data)