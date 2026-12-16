import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/9591e3e0044a371988f4d2664250a48c3f4ae20a.p', 'rb'))
for k in ('l1', 'l2'):
    if k in data and data[k] is not None:
        v = float(data[k])
        if not np.isfinite(v) or v < 0:
            v = 0.0
        data[k] = v
tensorflow.keras.layers.ActivityRegularization(**data)