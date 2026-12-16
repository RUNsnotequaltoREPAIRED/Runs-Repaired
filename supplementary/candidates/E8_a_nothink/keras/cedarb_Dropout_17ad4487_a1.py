import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/17ad44875d7698de26b874c3526d174e48067a35.p', 'rb'))

if 'rate' in data and isinstance(data['rate'], np.ndarray):
    data['rate'] = float(np.ravel(data['rate'])[0])

tensorflow.keras.layers.Dropout(**data)