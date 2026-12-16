import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/468280457dda3a716cf99a912d7fbe2c08448a6f.p', 'rb'))
if 'l2' in data and data['l2'] is not None and data['l2'] < 0:
    data['l2'] = 0.0
tensorflow.keras.layers.ActivityRegularization(**data)