import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/8dcb7c5fc41866a9c03706706090d8e72a36f900.p', 'rb'))

rate = data.get('rate', 0.0)
if isinstance(rate, (list, tuple, np.ndarray)):
    flat = np.asarray(rate).ravel()
    rate = float(flat[0]) if flat.size > 0 else 0.0
else:
    try:
        rate = float(rate)
    except (TypeError, ValueError):
        rate = 0.0
rate = min(max(rate, 0.0), 1.0)
data['rate'] = rate

tensorflow.keras.layers.Dropout(**data)