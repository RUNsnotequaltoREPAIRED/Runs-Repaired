import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/fe5976253360d6aa4cf642f1efa9136ac0b551f7.p', 'rb'))
if 'rate' in data:
    rate = float(data['rate'])
    rate = float(np.clip(rate, 0.0, 1.0))
    data['rate'] = rate
tensorflow.keras.layers.SpatialDropout1D(**data)