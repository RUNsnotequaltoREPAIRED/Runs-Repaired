import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/8dcb7c5fc41866a9c03706706090d8e72a36f900.p', 'rb'))

# Sanitize the 'rate' argument: Dropout requires a float between 0 and 1.
if 'rate' in data:
    rate = data['rate']
    if isinstance(rate, (list, tuple, np.ndarray)):
        arr = np.asarray(rate).ravel()
        rate = float(arr[0]) if arr.size > 0 else 0.5
    elif isinstance(rate, (int, float, np.integer, np.floating)):
        rate = float(rate)
    else:
        rate = 0.5
    if not (0.0 <= rate <= 1.0):
        rate = 0.5
    data['rate'] = rate

# 'seed', when provided, must be an int or None.
if data.get('seed') is not None:
    try:
        data['seed'] = int(data['seed'])
    except (TypeError, ValueError):
        data['seed'] = None

tensorflow.keras.layers.Dropout(**data)