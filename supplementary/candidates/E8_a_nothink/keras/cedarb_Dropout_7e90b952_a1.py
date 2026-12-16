import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/7e90b952f1488b2abe7abb539d8d4538345d9118.p', 'rb'))
if isinstance(data.get('rate'), (np.ndarray, list, tuple)):
    data['rate'] = float(np.asarray(data['rate']).ravel()[0])
tensorflow.keras.layers.Dropout(**data)