import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/bcf5ecab33a28035f399a7e03ff27bf916c37c52.p', 'rb'))

if isinstance(data, dict) and 'rate' in data:
    rate = data['rate']
    if isinstance(rate, np.ndarray):
        if rate.size == 1:
            rate = rate.item()
        else:
            rate = float(rate.flatten()[0])
    elif isinstance(rate, (list, tuple)):
        flat = np.asarray(rate).flatten()
        rate = flat.item() if flat.size == 1 else float(flat[0])
    data['rate'] = float(rate)

tensorflow.keras.layers.Dropout(**data)