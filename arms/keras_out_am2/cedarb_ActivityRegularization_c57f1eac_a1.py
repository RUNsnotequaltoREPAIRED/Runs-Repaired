import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/c57f1eac3e4ea4c65696d5ce1085b20cd355c147.p', 'rb'))
for key in ['l1', 'l2']:
    if key in data:
        val = data[key]
        if isinstance(val, (int, float, np.floating, np.integer)):
            if np.isnan(val) or np.isinf(val) or val < 0:
                data[key] = 0.0
tensorflow.keras.layers.ActivityRegularization(**data)