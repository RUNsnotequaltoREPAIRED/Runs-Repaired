import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/64fafcc11842d1c7571f1f8824c0c41546ce98f4.p', 'rb'))
if 'seed' in data and not isinstance(data['seed'], (int, type(None))):
    try:
        data['seed'] = int(np.prod(np.asarray(data['seed']).flatten()))
    except Exception:
        data.pop('seed', None)
tensorflow.keras.layers.Dropout(**data)