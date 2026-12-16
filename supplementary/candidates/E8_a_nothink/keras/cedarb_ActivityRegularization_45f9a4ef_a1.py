import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/45f9a4efd4ab13a3dd119dd929c4f99540619d59.p', 'rb'))
for k in ('l1', 'l2'):
    if k in data and data[k] is not None:
        v = float(data[k])
        if v < 0:
            v = abs(v)
        data[k] = v
tensorflow.keras.layers.ActivityRegularization(**data)