import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/468280457dda3a716cf99a912d7fbe2c08448a6f.p', 'rb'))
for key in ('l1', 'l2'):
    if key in data and data[key] is not None:
        value = float(data[key])
        if value < 0:
            value = abs(value)
        data[key] = value
tensorflow.keras.layers.ActivityRegularization(**data)