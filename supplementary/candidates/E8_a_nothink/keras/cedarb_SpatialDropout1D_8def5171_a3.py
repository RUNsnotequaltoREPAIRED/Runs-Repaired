import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/8def51717971e4f9db84fd64c936ce79ccbf9967.p', 'rb'))
if 'rate' in data:
    data['rate'] = float(np.clip(float(data['rate']), 0.0, 1.0))
tensorflow.keras.layers.SpatialDropout1D(**data)