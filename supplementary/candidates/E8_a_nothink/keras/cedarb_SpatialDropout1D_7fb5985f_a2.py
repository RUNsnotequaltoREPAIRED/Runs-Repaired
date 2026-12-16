import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/7fb5985f23a2f3a665040c7ec888e4b418169c9c.p', 'rb'))
rate = data.get('rate', None)
if rate is not None and (rate < 0 or rate > 1):
    data['rate'] = float(np.clip(rate, 0.0, 1.0))
tensorflow.keras.layers.SpatialDropout1D(**data)