import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/60cf1ab8664b7da32a66f9853a6a558dbd20fe6f.p', 'rb'))
data = {k: (float(v) if k == 'rate' else v) for k, v in data.items()}
if 'rate' in data:
    data['rate'] = min(max(float(data['rate']), 0.0), 1.0)
tensorflow.keras.layers.SpatialDropout1D(**data)