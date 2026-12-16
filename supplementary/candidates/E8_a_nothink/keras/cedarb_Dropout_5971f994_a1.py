import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/5971f994c51a09fe4ed4ab4af4df81e011a251ca.p', 'rb'))
if 'rate' in data:
    rate = float(data['rate'])
    if not np.isfinite(rate) or rate < 0.0:
        rate = 0.0
    elif rate > 1.0:
        rate = 1.0
    data['rate'] = rate
tensorflow.keras.layers.Dropout(**data)