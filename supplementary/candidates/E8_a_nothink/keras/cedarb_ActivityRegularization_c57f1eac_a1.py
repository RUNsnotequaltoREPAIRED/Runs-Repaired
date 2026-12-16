import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/c57f1eac3e4ea4c65696d5ce1085b20cd355c147.p', 'rb'))
for key in ('l1', 'l2'):
    if key in data:
        v = data[key]
        if isinstance(v, (int, float)):
            v = float(v)
            if not np.isfinite(v) or v < 0.0:
                v = 0.0
            data[key] = v
tensorflow.keras.layers.ActivityRegularization(**data)