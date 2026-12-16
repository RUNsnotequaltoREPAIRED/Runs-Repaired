import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/7c6c56e4060cecfb16e234f2a9b40fa2b43b48c7.p', 'rb'))
rate = data.get('rate', 0.5)
if rate is None or not np.isfinite(rate) or not (0 <= rate < 1):
    rate = 0.5
data['rate'] = float(rate)
tensorflow.keras.layers.Dropout(**data)