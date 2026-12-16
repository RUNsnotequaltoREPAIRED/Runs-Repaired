import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/bcf5ecab33a28035f399a7e03ff27bf916c37c52.p-1.0/tf.keras.layers.Dropout/bcf5ecab33a28035f399a7e03ff27bf916c37c52.p', 'rb'))
if 'rate' in data:
    data['rate'] = float(np.ravel(data['rate'])[0])
tensorflow.keras.layers.Dropout(**data)