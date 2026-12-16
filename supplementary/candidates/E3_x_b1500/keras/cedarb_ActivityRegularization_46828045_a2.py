import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/468280457dda3a716cf99a912d7fbe2c08448a6f.p', 'rb'))
if isinstance(data, dict):
    for key in ('l1', 'l2'):
        if key in data and data[key] is not None:
            try:
                value = float(data[key])
            except (TypeError, ValueError):
                continue
            data[key] = max(value, 0.0)
tensorflow.keras.layers.ActivityRegularization(**data)