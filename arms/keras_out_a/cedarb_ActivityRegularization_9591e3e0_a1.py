import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/9591e3e0044a371988f4d2664250a48c3f4ae20a.p', 'rb'))
if isinstance(data, dict):
    for key in ('l1', 'l2'):
        if key in data:
            try:
                value = float(data[key])
                if value < 0:
                    data[key] = 0.0
            except (TypeError, ValueError):
                pass
tensorflow.keras.layers.ActivityRegularization(**data)