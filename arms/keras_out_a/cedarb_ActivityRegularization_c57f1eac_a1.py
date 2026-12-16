import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/c57f1eac3e4ea4c65696d5ce1085b20cd355c147.p', 'rb'))
for key in ('l1', 'l2'):
    if key in data and isinstance(data[key], (int, float, np.floating)) and data[key] < 0:
        data[key] = abs(float(data[key]))
tensorflow.keras.layers.ActivityRegularization(**data)