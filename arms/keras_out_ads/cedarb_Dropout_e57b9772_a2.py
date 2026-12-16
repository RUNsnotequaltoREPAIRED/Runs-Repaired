import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/e57b97729b45490a72886f4000637dbef0e936b9.p', 'rb'))

if 'rate' in data and data['rate'] is not None:
    data['rate'] = float(np.clip(float(data['rate']), 0.0, 1.0))

tensorflow.keras.layers.Dropout(**data)