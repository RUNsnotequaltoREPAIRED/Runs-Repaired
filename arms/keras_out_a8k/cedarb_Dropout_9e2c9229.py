import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/9e2c92295028b2b404fd5c2779d723a7a409284f.p', 'rb'))

if isinstance(data.get('rate'), np.ndarray):
    data['rate'] = float(np.ravel(data['rate'])[0])

tensorflow.keras.layers.Dropout(**data)