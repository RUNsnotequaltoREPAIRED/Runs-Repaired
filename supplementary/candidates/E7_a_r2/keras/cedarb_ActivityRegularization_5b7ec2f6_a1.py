import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/5b7ec2f6bc0d02950f46aa4ea50fcfa228578b3c.p', 'rb'))
for key in ('l1', 'l2'):
    if key in data:
        value = data[key]
        if isinstance(value, (int, float, np.integer, np.floating)):
            value = float(value)
            if value < 0:
                value = 0.0
            data[key] = value
tensorflow.keras.layers.ActivityRegularization(**data)