import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/8dcb7c5fc41866a9c03706706090d8e72a36f900.p', 'rb'))

rate = data.get('rate', 0.5)
if isinstance(rate, (list, tuple, np.ndarray)):
    rate = rate[0] if len(rate) > 0 else 0.5
if isinstance(rate, bool) or not isinstance(rate, (int, float)) or rate < 0 or rate > 1:
    rate = 0.5
data['rate'] = float(rate)

tensorflow.keras.layers.Dropout(**data)