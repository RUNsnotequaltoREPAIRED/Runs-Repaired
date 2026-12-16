import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/e0d052d8185fa2aad0655154c7c81ac9f6c6cab2.p', 'rb'))
if 'rate' in data:
    data['rate'] = float(np.clip(data['rate'], 0.0, 1.0))
else:
    data['rate'] = 0.5
tensorflow.keras.layers.Dropout(**data)