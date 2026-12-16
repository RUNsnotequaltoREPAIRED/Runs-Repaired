import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/bcf5ecab33a28035f399a7e03ff27bf916c37c52.p', 'rb'))

if isinstance(data, dict):
    rate = data.get('rate', 0.0)
    try:
        rate = float(rate)
    except (TypeError, ValueError):
        rate = 0.5
    if not np.isfinite(rate):
        rate = 0.5
    elif rate < 0.0:
        rate = 0.0
    elif rate > 1.0:
        rate = 1.0
    data['rate'] = rate
else:
    data = {'rate': 0.5}

tensorflow.keras.layers.Dropout(**data)